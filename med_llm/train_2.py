import os
import json
import torch
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from torch.utils.data import Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from qwen_vl_utils import process_vision_info

# --- 配置参数 ---
MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"
MAX_LENGTH = 1024
# Stage 1: 使用基础医学知识数据; Stage 2: 使用内窥镜报告数据
DATA_PATH = "/data2/zhangxy/med_llm/data/train_stage1.json"
OUTPUT_DIR = "output/stage1_lora_2"


PRETRAINED_ADAPTER = "/data2/zhangxy/med_llm/output/stage1_lora/checkpoint-36" #(使用阶段一的权重地址)

# --- 1. 自定义数据集类 ---
class QwenVLDataset(Dataset):
    def __init__(self, data_path, processor):
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # 格式化对话
        conversations = item['conversations']
        # 处理图片路径 (假设是本地路径)
        if '<image>' in conversations[0]['value']:
            image_path = item['image']
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": conversations[0]['value'].replace('<image>', '')}
                    ]
                },
                {"role": "assistant", "content": [{"type": "text", "text": conversations[1]['value']}]}
            ]
        else:
            # 纯文本数据兼容
            messages = [
                {"role": "user", "content": [{"type": "text", "text": conversations[0]['value']}]},
                {"role": "assistant", "content": [{"type": "text", "text": conversations[1]['value']}]}
            ]

        # 预处理文本
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(messages)

        # 使用 processor 处理
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=False,
            return_tensors="pt",
        )

        # 移除 batch 维度 (因为后面 collator 会加回来)
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        inputs["labels"] = inputs["input_ids"].clone()

        return inputs


# --- 2. Data Collator (处理 Batch) ---
@dataclass
class QwenDataCollator:
    processor: AutoProcessor

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        # 单独处理 images/videos，因为它们是 tensor 列表或特定格式
        # 提取 input_ids 和 labels 进行 padding
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]

        # Padding
        batch = self.processor.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            {"input_ids": labels},
            padding=True,
            return_tensors="pt"
        )
        # 将 padding 的部分 label 设为 -100 (忽略计算 loss)
        labels_batch["input_ids"][labels_batch["input_ids"] == self.processor.tokenizer.pad_token_id] = -100
        batch["labels"] = labels_batch["input_ids"]

        # 处理图像特征 (如果有)
        if "pixel_values" in features[0]:
            batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
            batch["image_grid_thw"] = torch.cat([f["image_grid_thw"] for f in features], dim=0)

        return batch


# --- 3. 训练主流程 ---
def train():
    # 加载 Processor
    processor = AutoProcessor.from_pretrained(MODEL_PATH, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)

    # 加载模型
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # --- 关键点：如果是 Stage 2，先加载 Stage 1 的 LoRA ---
    if PRETRAINED_ADAPTER:
        print(f"Loading Stage 1 Adapter from {PRETRAINED_ADAPTER}...")
        model = PeftModel.from_pretrained(model, PRETRAINED_ADAPTER, is_trainable=True)


    if not isinstance(model, PeftModel):
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=16,  # Rank
            lora_alpha=32,  # Alpha
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # Qwen 全参覆盖
        )
        model = get_peft_model(model, peft_config)

    model.print_trainable_parameters()

    # 准备数据
    train_dataset = QwenVLDataset(DATA_PATH, processor)
    data_collator = QwenDataCollator(processor=processor)

    # 训练参数
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,  # 显存小的改 1
        gradient_accumulation_steps=8,
        num_train_epochs=3, #可以适当调整
        learning_rate=1e-4 if not PRETRAINED_ADAPTER else 5e-5,  # Stage 2 学习率要小
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=True,  # 强烈建议使用 bf16
        dataloader_num_workers=4,
        remove_unused_columns=False,  # 必须设为 False，否则 pixel_values 会被过滤
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    train()