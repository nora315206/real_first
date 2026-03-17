import json
# 导入你自己的模块，根据你的实际路径调整
from data_factory import DataFactory
from scorer import Scorer 

def run_experiment(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    for case in dataset:
        edges = case["topology_edges"]
        
        # 提取日志里真正报错的节点 (这里写死是为了演示，你实际可以用正则从 case["logs"] 里提取)
        error_nodes = ["Node_A", "Node_B", "Node_C", "Node_D", "Node_E", "Node_F", "Node_G"]
        
        # 算分
        scores = Scorer.calculate_scores(edges, error_nodes)
        processed_scores = Scorer.format_scores_for_prompt(scores)
        
        # === 核心修改：极简 Prompt ===
        ours_prompt = f"Find the root cause node with Score 1.00: \n{processed_scores}\nOutput the node name only."
        
        # 打印出来看看效果
        print(f"--- Case: {case['case_id']} ---")
        print("【Ours 组发给大模型的 Prompt】:")
        print(ours_prompt)
        print("="*40)
        
        # 这里接你调用大模型的代码
        # response = call_llm(ours_prompt) ...

if __name__ == "__main__":
    run_experiment("test_data.json")