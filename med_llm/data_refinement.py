import json
import openai
from tqdm import tqdm

# 配置 API
client = openai.OpenAI(api_key="YOUR_API_KEY", base_url="YOUR_BASE_URL")


def optimize_report(original_desc):
    prompt = f"""
    你是一名资深的消化内科医生。请将以下非专业的内窥镜图像描述重写为一份标准的、结构化的医学内窥镜检查报告。

    原始描述: "{original_desc}"

    要求:
    1. 使用专业的医学术语。
    2. 保持客观，描述粘膜颜色、形态、血管纹理、是否有溃疡或肿物。
    3. 输出格式:"This image shows (body part). Describes features (color, texture, lesion, etc.)."。
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error: {e}")
        return original_desc


# 读取原始 JSON
input_file = "raw_data.json"
output_file = "optimized_data.json"

with open(input_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 批量处理
new_data = []
for item in tqdm(data):
    # 假设我们要优化的是 GPT 回复的部分 (conversations[1])
    gpt_response_idx = 1
    original_text = item['conversations'][gpt_response_idx]['value']

    # 调用 GPT-4 优化
    optimized_text = optimize_report(original_text)

    # 更新数据
    item['conversations'][gpt_response_idx]['value'] = optimized_text
    new_data.append(item)

# 保存
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(new_data, f, ensure_ascii=False, indent=2)

print("数据优化完成。")