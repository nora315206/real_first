import json
import random

def generate_bulk_data(file_path, num_samples=1000):
    dataset = []
    nodes_pool = [f"Node_{chr(65+i)}" for i in range(26)] # Node_A 到 Node_Z
    
    for i in range(num_samples):
        # 随机拓扑深度 (3-8层)
        depth = random.randint(3, 8)
        chain = random.sample(nodes_pool, depth)
        edges = [[chain[j], chain[j+1]] for j in range(len(chain)-1)]
        
        # 随机噪音节点
        noise_nodes = random.sample([n for n in nodes_pool if n not in chain], 5)
        
        # 构造日志
        logs = []
        for n in chain + noise_nodes:
            logs.append(f"[ERROR] {n}: Critical failure")
            
        dataset.append({
            "case_id": f"Train_{i}",
            "topology_edges": edges,
            "logs": "\n".join(logs),
            "true_root_cause": [chain[-1]] # 链条最末端是真凶
        })
        
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)
    print(f"✅ 成功生成 {num_samples} 条训练数据！")

if __name__ == "__main__":
    generate_bulk_data("train_data.json")