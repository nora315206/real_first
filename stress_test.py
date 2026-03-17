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

with open('stress_data.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

print(f"🔥 启动极端压力测试：挑战 [10,000 行] 日志定位！\n")

for case in data:
    level = case['noise_level']
    raw_logs = case['logs']
    topology = case['topology']
    true_answer = case['true_root_cause']

    print(f"【当前压力等级：{level} 行日志】")
    
    # --- 我们的解耦检索 + 打分 ---
    start_t = time.time()
    
    # 1. 检索降噪
    log_lines = raw_logs.split('\n')
    candidates = [l for l in log_lines if any(k in l for k in ["ERROR", "WARN", "FATAL", "OutOfMemory"])]
    
    # 2. 模拟打分 (V3.0 逻辑)
    weighted_logs = [f"[Score: 1.0] {l}" for l in candidates]
    final_input = "\n".join(weighted_logs)

    # 3. 调用 LLM
    response = client.chat.completions.create(
        model=MY_MODEL_NAME,
        messages=[{"role": "user", "content": f"分析故障根因：{final_input}"}],
        temperature=0.1
    )
    
    cost = time.time() - start_t
    tokens = response.usage.total_tokens

    print(f"📈 表现：耗时 {cost:.2f}s, 消耗 Token {tokens} 个")
    print(f"🤖 结论：{response.choices[0].message.content[:50]}...")
    print("-" * 40)

print("\n✨ 压力测试完成！宝宝，去看看无论日志怎么增加，咱们的 Token 是不是依然只有几百个？")