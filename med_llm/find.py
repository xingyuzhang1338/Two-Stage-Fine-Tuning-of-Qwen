import os
import json

# 配置路径
image_folder = "/data2/zhangxy/med_llm/data/sage2images_80"
json_path = "/data2/zhangxy/med_llm/data/test-gpt-en.json"
output_path = "/data2/zhangxy/med_llm/data/train_stage1.json"


def transform_data():
    # 1. 获取文件夹中所有的图片文件名（不含路径）
    image_files = set(os.listdir(image_folder))

    # 2. 读取原始 JSON 数据
    with open(json_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)

    transformed_data = []
    count = 1

    # 3. 遍历并匹配
    for item in original_data:
        # 提取 JSON 中图片的原始文件名
        orig_image_path = item.get("image", "")
        filename = os.path.basename(orig_image_path)

        # 如果该图片存在于我们的目标文件夹中
        if filename in image_files:
            # 构建新的文件全路径
            new_image_full_path = os.path.join(image_folder, filename)

            # 提取问答对
            human_val = ""
            gpt_val = ""
            for conv in item.get("conversations", []):
                if conv["from"] == "human":
                    # 移除旧的 <image> 标签并按新格式组合
                    text_content = conv["value"].replace("<image>", "").strip()
                    human_val = f"{text_content} <|vision_start|>{new_image_full_path}<|vision_end|>"
                elif conv["from"] == "gpt":
                    gpt_val = conv["value"]

            # 构建新的字典格式
            new_item = {
                "id": f"identity_{count}",
                "conversations": [
                    {
                        "from": "user",
                        "value": human_val
                    },
                    {
                        "from": "assistant",
                        "value": gpt_val
                    }
                ]
            }
            transformed_data.append(new_item)
            count += 1

    # 4. 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(transformed_data, f, ensure_ascii=False, indent=2)

    print(f"处理完成！共匹配到 {len(transformed_data)} 条数据，已保存至: {output_path}")


if __name__ == "__main__":
    transform_data()