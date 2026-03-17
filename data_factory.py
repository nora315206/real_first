import json
import random

class DataFactory:
    @staticmethod
    def create_dataset(file_path, num_cases=15):
        # 构造一条简单的链路，重点不在于拓扑复杂，而在于日志的“海量噪音”
        # A -> B -> C (真凶是 C)
        topology = [
            ["Node_A", "Node_B"], ["Node_B", "Node_C"]
        ]
        dataset = []
        random.seed(2026)
        
        # 准备一些迷惑性的废话日志模板
        noise_templates = [
            "[INFO] {node}: Connection check passed. Ping: 12ms",
            "[INFO] {node}: User login successful. Session ID: 9x8b",
            "[DEBUG] {node}: Garbage collection triggered. Freed 24MB.",
            "[WARNING] {node}: CPU usage spike detected (65%), but within normal limits.",
            "[INFO] {node}: Cache updated successfully."
        ]
        all_nodes = ["Node_A", "Node_B", "Node_C", "Node_D", "Node_E", "Node_F"]
        
        for i in range(num_cases):
            logs = []
            
            # 🌪️ 制造极其恐怖的噪音：塞入 1500 行完全没用的废话日志！
            for _ in range(1500):
                random_node = random.choice(all_nodes)
                random_noise = random.choice(noise_templates).format(node=random_node)
                logs.append(random_noise)
            
            # 🎯 真正的故障报错，只有可怜的 3 行，被淹没在 1500 行废话里
            msg = "Error 500: Fatal exception occurred during processing."
            logs.append(f"[ERROR] Node_A: {msg}")
            logs.append(f"[ERROR] Node_B: {msg}")
            logs.append(f"[ERROR] Node_C: {msg}")
            
            # 彻底打乱日志顺序，让大模型“大海捞针”
            random.shuffle(logs)
            
            dataset.append({
                "case_id": f"V10.0_NoiseBomb_{i+1}",
                "topology_edges": topology,
                "logs": "\n".join(logs),
                "true_root_cause": ["Node_C"] # 注意这里是个列表，适配咱们的严格判分代码
            })
            
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=4)
            
if __name__ == "__main__":
    DataFactory.create_dataset("test_data.json")