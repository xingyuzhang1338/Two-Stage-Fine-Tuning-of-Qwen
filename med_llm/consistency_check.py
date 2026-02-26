import json
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

# 加载轻量级语义匹配模型
model = SentenceTransformer('all-MiniLM-L6-v2')

original_file = "raw_data.json"
optimized_file = "optimized_data.json"
final_file = "train_ready_data.json"

with open(original_file, 'r') as f1, open(optimized_file, 'r') as f2:
    data_orig = json.load(f1)
    data_opt = json.load(f2)

filtered_data = []
threshold = 0.6  # 相似度阈值，根据实际情况调整

print("开始语义一致性检查...")
for item_orig, item_opt in tqdm(zip(data_orig, data_opt), total=len(data_orig)):
    # 提取描述文本
    text_orig = item_orig['conversations'][1]['value']
    text_opt = item_opt['conversations'][1]['value']

    # 计算嵌入
    emb1 = model.encode(text_orig, convert_to_tensor=True)
    emb2 = model.encode(text_opt, convert_to_tensor=True)

    # 计算余弦相似度
    similarity = util.cos_sim(emb1, emb2).item()

    if similarity >= threshold:
        # 记录相似度以备查
        item_opt['similarity_score'] = similarity
        filtered_data.append(item_opt)
    else:
        print(f"ID {item_opt['id']} 被过滤, 相似度: {similarity:.4f}")

print(f"筛选完成。保留数据: {len(filtered_data)}/{len(data_orig)}")

with open(final_file, 'w', encoding='utf-8') as f:
    json.dump(filtered_data, f, indent=2)