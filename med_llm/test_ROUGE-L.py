from rouge_score import rouge_scorer

candidate = "This endoscopic view reveals a large, irregular, dark-colored lesion within the patient’s stomach. The lesion is primarily located in the gastric antrum, the region where the gastric mucosa connects with the esophagus. A reddish discoloration surrounding the mass may suggest inflammation or hemorrhage. Given the appearance of a large, dark gastric mass, further diagnostic assessment and therapeutic intervention are warranted."

reference = "This endoscopic image shows a patient with a large, irregularly shaped, dark-colored mass in the stomach. The mass appears to be located in the antrum, which is the area of the stomach where the stomach lining meets the esophagus. The mass is surrounded by a reddish hue, which could indicate inflammation or bleeding. The presence of a large, dark mass in the stomach is concerning and may require further evaluation and treatment."

# 初始化 ROUGE 计算器
scorer = rouge_scorer.RougeScorer(
    ['rougeL'],  # 只算 ROUGE-L
    use_stemmer=True
)

# 计算
scores = scorer.score(reference, candidate)

# 输出
rouge_l = scores['rougeL']
print("ROUGE-L Precision:", rouge_l.precision)
print("ROUGE-L Recall:", rouge_l.recall)
print("ROUGE-L F1:", rouge_l.fmeasure)