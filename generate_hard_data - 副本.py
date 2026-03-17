import json
import random

random.seed(2026)

def generate_blind_tree_data_v6():
    # 标准的图算法输入格式：[调用方, 被调用方] 的边列表
    topology_edges = [
        ["ts-ui", "ts-order"], 
        ["ts-order", "ts-storage"], 
        ["ts-ui", "ts-user"], 
        ["ts-user", "ts-auth"]
    ]
    data = []
    
    for i in range(10):
        logs = [f"[INFO] 节点正常运行 {j}" for j in range(1000)]
        
        # 终极全盲压测：报错一模一样，封印大模型的语义常识
        logs.append("[ERROR] ts-storage: 内部处理超时，返回 500 错误。") 
        logs.append("[ERROR] ts-order: 内部处理超时，返回 500 错误。")   
        logs.append("[ERROR] ts-auth: 内部处理超时，返回 500 错误。")    
        
        random.shuffle(logs)
        
        data.append({
            "case_id": f"Blind_Tree_Test_V6_{i}",
            "topology_edges": topology_edges, # 存入标准的边列表
            "logs": "\n".join(logs),
            "true_root_cause": "ts-storage"
        })
    
    with open('eval_dataset_v4.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print("✅ V6.0 动态图全盲数据集生成！图结构已采用标准边列表！")

if __name__ == "__main__":
    generate_blind_tree_data_v6()