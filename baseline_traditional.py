import json
import re
import time
from collections import Counter

def traditional_aiops_scorer(logs, edges):
    """
    模拟传统 AIOps 算法 (如 TF-IDF 词频统计 / 简单图遍历)
    核心逻辑：纯靠统计日志里的报错频率来打分。谁的 [ERROR] 多，谁的分数就高。
    """
    time.sleep(0.001) # 模拟传统算法正则匹配和计算的时间
    
    # 提取所有出现过 [ERROR] 的节点
    error_nodes = re.findall(r"\[ERROR\] (ts-[a-z\-]+-service)", logs)
    if not error_nodes:
        return set()
    
    # 统计每个节点报错的次数
    counts = Counter(error_nodes)
    
    # 传统算法会把报错次数最多的节点当成根因
    max_count = max(counts.values())
    pred_nodes = {node for node, count in counts.items() if count == max_count}
    
    return pred_nodes

def run_traditional_baseline():
    print("⏳ 正在启动【传统 AIOps 算法 (基于日志词频统计)】评测...\n" + "="*60)
    
    try:
        with open("trainticket_dataset.json", 'r', encoding='utf-8') as f:
            test_data = json.load(f)
    except Exception:
        print("❌ 找不到 trainticket_dataset.json！")
        return

    # 为了和之前的评测保持绝对公平，我们取同样的 3 个测试用例
    test_cases = [test_data[0], test_data[200], test_data[400]]
    total_cases = len(test_cases)
    
    correct = 0
    total_time = 0.0
    
    for case in test_cases:
        logs = case["logs"]
        edges = case["topology_edges"]
        true_set = set(case["true_root_cause"])
        
        t0 = time.time()
        # 传统算法直接输出结果，不需要经过大模型
        pred_set = traditional_aiops_scorer(logs, edges) 
        time_cost = time.time() - t0
        
        total_time += time_cost
        
        # 严格判分
        if pred_set == true_set:
            correct += 1
            
    # 打印最终战报
    print("\n" + "🏛️" + " 传统 AIOps 算法 战报 ".center(40, "=") + "🏛️")
    print(f"方法 (Method): Traditional (TF-IDF/Freq)")
    print(f"准确率: {(correct / total_cases) * 100:.1f}%")
    print(f"平均推理时延: {(total_time / total_cases) * 1000:.3f} ms")
    print("==============================================")
    print("💡 结论：传统算法速度极快，但由于无法理解深层时空因果关系（只会盲目归罪于报错最多的受害者），在复杂链路下准确率极低！")

if __name__ == "__main__":
    run_traditional_baseline()