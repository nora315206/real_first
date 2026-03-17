import json
import re
from openai import OpenAI
from scorer import Scorer

# 初始化 DeepSeek 客户端，已为你填入专属 API KEY 和硅基流动地址
client = OpenAI(
    api_key="sk-eedfzbhoejmrqfobyjhzficjznvcbzwxcvscomovvgvndwzq", 
    base_url="https://api.siliconflow.cn/v1"
)

def call_deepseek(prompt):
    """调用硅基流动的 DeepSeek-V3 接口"""
    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V3",
            messages=[
                {"role": "system", "content": "You are a helpful IT operations assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0,
            max_tokens=50
        )
        answer = response.choices[0].message.content.strip()
        tokens = response.usage.prompt_tokens
        return answer, tokens
    except Exception as e:
        return f"Error: {e}", 0

def extract_error_nodes(logs):
    """简单的正则化提取，找出日志中真正报错的节点名称"""
    nodes = set(re.findall(r"\[ERROR\] (Node_[A-Z]):", logs))
    return list(nodes)

def run_experiment(file_path):
    print("🚀 正在加载【双重灾难】数据集...")
    with open(file_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    baseline_correct = 0
    ours_correct = 0
    baseline_total_tokens = 0
    ours_total_tokens = 0
    total_cases = len(dataset)

    print(f"✅ 数据加载完毕，共 {total_cases} 条测试用例。绝对严格判分模式，现在开始！\n" + "="*50)

    for i, case in enumerate(dataset):
        # ！！！刚才就是漏掉了这四行导致报错，现在补上了！！！
        logs = case["logs"]
        edges = case["topology_edges"]
        true_roots = case["true_root_cause"] # 双重灾难这里是一个列表：["Node_C", "Node_Z"]
        case_id = case["case_id"]

        # ---------------------------------------------------------
        # 【1. Baseline 组：全盲状态，只给日志】
        # ---------------------------------------------------------
        baseline_prompt = f"Find ALL the root cause nodes from the following logs.\nLogs:\n{logs}\nOutput the node names only."
        baseline_pred, b_tokens = call_deepseek(baseline_prompt)
        baseline_total_tokens += b_tokens
        
        # ⚠️ 真正的严格判分：提取出所有它预测的节点，必须和真凶集合一模一样！多一个少一个直接判错！
        b_pred_nodes = set(re.findall(r"Node_[A-Z]", baseline_pred))
        true_set = set(true_roots)
        b_is_correct = (b_pred_nodes == true_set)

        # ---------------------------------------------------------
        # 【2. Ours 组：降维打击，只给打分结果，不给废话】
        # ---------------------------------------------------------
        error_nodes = extract_error_nodes(logs)
        scores = Scorer.calculate_scores(edges, error_nodes)
        processed_scores = Scorer.format_scores_for_prompt(scores)
        
        ours_prompt = f"Find ALL the root cause nodes with Score 1.00:\n{processed_scores}\nOutput the node names only."
        ours_pred, o_tokens = call_deepseek(ours_prompt)
        ours_total_tokens += o_tokens
        
        # ⚠️ Ours 也用同样的严格标准
        o_pred_nodes = set(re.findall(r"Node_[A-Z]", ours_pred))
        o_is_correct = (o_pred_nodes == true_set)

        # ---------------------------------------------------------
        # 统计与打印过程
        # ---------------------------------------------------------
        if b_is_correct: baseline_correct += 1
        if o_is_correct: ours_correct += 1

        print(f"[{case_id}] 真实双元凶: {', '.join(true_roots)}")
        print(f"  -> Baseline 预测: {baseline_pred} | 答对: {b_is_correct}")
        print(f"  -> Ours     预测: {ours_pred} | 答对: {o_is_correct}")
        print("-" * 30)

    # 打印最终战报
    print("\n" + "="*15 + " 🏆 双重灾难 最终战报 🏆 " + "="*15)
    print(f"Baseline 准确率: {baseline_correct / total_cases * 100:.1f}% ({baseline_correct}/{total_cases})")
    print(f"Ours     准确率: {ours_correct / total_cases * 100:.1f}% ({ours_correct}/{total_cases})")
    print("\n💸 Token 消耗对比 (Input):")
    print(f"Baseline 总消耗: {baseline_total_tokens} tokens")
    print(f"Ours     总消耗: {ours_total_tokens} tokens")
    
if __name__ == "__main__":
    run_experiment("test_data.json")