import json
import time
import re
from openai import OpenAI

# ================= 准备工作区 =================
MY_API_KEY = "sk-eedfzbhoejmrqfobyjhzficjznvcbzwxcvscomovvgvndwzq"
MY_BASE_URL = "https://api.siliconflow.cn/v1"
MY_MODEL_NAME = "deepseek-ai/DeepSeek-V3" 

client = OpenAI(api_key=MY_API_KEY, base_url=MY_BASE_URL)
# ===============================================

with open('multi_storm_data.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

print(f"🧪 正在启动 [消融实验] - 模式：仅检索，无注意力权重\n")

correct_count = 0 
total_tokens = 0   
total_time = 0.0   

for index, case in enumerate(data):
    topology, raw_logs, true_answer = case['topology'], case['logs'], case['true_root_cause']

    # --- 1. 同样的解耦检索 (保持变量一致) ---
    nodes = list(set(re.findall(r'ts-[a-zA-Z0-9\-]+', topology)))
    log_lines = raw_logs.split('\n')
    candidates = [l for l in log_lines if any(n in l for n in nodes) and any(k in l for k in ["ERROR", "WARN", "FATAL", "Exception", "limit", "refused"])]
    
    # 🚨 注意：这里我们不再计算 Score，直接把日志拼起来
    pure_logs = "\n".join(candidates)

    prompt = f"""你是一个资深网络运维专家。请根据以下信息进行根因分析。
    【拓扑结构】：{topology}
    【过滤后的报警日志】：
    {pure_logs}
    请给出故障源头节点名称。"""

    start_t = time.time()
    response = client.chat.completions.create(
        model=MY_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    cost = time.time() - start_t
    
    ai_answer = response.choices[0].message.content.strip()
    tokens = response.usage.total_tokens
    
    total_time += cost
    total_tokens += tokens
    
    if true_answer in ai_answer:
        correct_count += 1
        print(f"第 {index+1} 组：✅")
    else:
        print(f"第 {index+1} 组：❌")

avg_acc = (correct_count / len(data)) * 100
print("\n" + "="*20 + " 🧪 消融实验结果 (w/o Attention) " + "="*20)
print(f"平均准确率 (Accuracy): {avg_acc:.2f}%")
print(f"平均Token消耗: {total_tokens / len(data):.0f}")
print("="*60)