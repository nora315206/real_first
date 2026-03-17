import json
import time  
from openai import OpenAI

# ================= 准备工作区 =================
MY_API_KEY = "sk-eedfzbhoejmrqfobyjhzficjznvcbzwxcvscomovvgvndwzq"
MY_BASE_URL = "https://api.siliconflow.cn/v1"
MY_MODEL_NAME = "deepseek-ai/DeepSeek-V3" 

client = OpenAI(api_key=MY_API_KEY, base_url=MY_BASE_URL)
# ===============================================

# 🚨 注意：这里读的是拥有 2003 行日志的告警风暴数据集！
with open('storm_data.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

print("🚨 警告：Baseline 正在面临 2000+ 行日志的【告警风暴】...")
correct_count = 0 
total_tokens = 0   
total_time = 0.0   

for index, case in enumerate(data):
    topology = case['topology']
    logs = case['logs']
    true_answer = case['true_root_cause']

    prompt = f"""
    你是一个资深的网络运维专家。现在网络发生故障了，请你根据下面的信息找出故障源头。

    【网络拓扑结构】：
    {topology}

    【报警日志信息】：
    {logs}

    请告诉我，引发这一系列故障的根本原因节点是哪个？只需要输出节点名称。
    """

    start_time = time.time()

    response = client.chat.completions.create(
        model=MY_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )

    end_time = time.time()
    time_cost = end_time - start_time  
    total_time += time_cost

    ai_answer = response.choices[0].message.content.strip()
    tokens_used = response.usage.total_tokens
    total_tokens += tokens_used

    print(f"\n大模型给出的回答是：{ai_answer}")
    if true_answer in ai_answer:
        print(f"✅ 答对了！用时: {time_cost:.2f}秒, 消耗Token: {tokens_used}个\n")
        correct_count += 1
    else:
        print(f"❌ 答错了！用时: {time_cost:.2f}秒, 消耗Token: {tokens_used}个\n")

# ================= 计算最终指标 =================
accuracy = (correct_count / len(data)) * 100
avg_time = total_time / len(data)
avg_tokens = total_tokens / len(data)

print("================ 🐢 Baseline 灾难报告 🐢 ================")
print(f"标准答案应为: {data[0]['true_root_cause']}")
print(f"定位准确率 (Accuracy): {accuracy:.2f}%")
print(f"推理延迟 (Time): {avg_time:.2f} 秒")
print(f"Token消耗 (Tokens): {avg_tokens:.0f} 个")
print("=========================================================")