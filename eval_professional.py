import torch
import json
import re
import numpy as np
from openai import OpenAI
from model_fusion import CrossAttentionFusion, FeatureExtractor

# 初始化大模型客户端
client = OpenAI(
    api_key="sk-eedfzbhoejmrqfobyjhzficjznvcbzwxcvscomovvgvndwzq", 
    base_url="https://api.siliconflow.cn/v1"
)

def build_adjacency_matrix(nodes, edges):
    """根据真实拓扑边，构建 GCN 需要的邻接矩阵"""
    n = len(nodes)
    adj = torch.zeros((1, n, n))
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    for src, dst in edges:
        if src in node_to_idx and dst in node_to_idx:
            adj[0, node_to_idx[src], node_to_idx[dst]] = 1.0
            adj[0, node_to_idx[dst], node_to_idx[src]] = 1.0 
    # 加上自环 (Self-loop)
    for i in range(n):
        adj[0, i, i] = 1.0
    return adj

def calculate_mrr(scores, true_indices):
    """计算学术界公认的 MRR 指标"""
    ranks = np.argsort(scores)[::-1]
    for i, idx in enumerate(ranks):
        if idx in true_indices:
            return 1.0 / (i + 1)
    return 0.0

def call_llm_for_final_decision(logs, scored_nodes):
    """将深度学习算出的权重喂给大模型做最终决策"""
    prompt = f"""
    You are an AIOps expert. A microservice system has failed.
    The system logs are:
    {logs}
    
    Our Deep Learning model (GCN + Cross-Attention) has pre-calculated the failure probabilities for the nodes:
    {scored_nodes}
    
    Based on the log context and the deep learning scores, which SINGLE microservice is the root cause? 
    Output ONLY the name of the root cause node.
    """
    try:
        response = client.chat.completions.create(
            model="deepseek-ai/DeepSeek-V3",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=20
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return "LLM_Error"

def eval_pro():
    extractor = FeatureExtractor()
    model = CrossAttentionFusion(embed_dim=384)
    model.load_state_dict(torch.load("best_model_pro.pth", weights_only=True))
    model.eval()

    with open("trainticket_dataset.json", 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    print("📊 开始执行终极闭环评测：GCN特征提取 -> 交叉注意力 -> LLM综合决策 (全量数据验证)")
    
    # 记录所有需要的学术指标
    metrics = {"top1_acc_dl": 0, "mrr_dl": 0, "correct_llm": 0, "count": 0}
    
    # 🌟 已经去掉了 [:10] 的限制，现在跑的是全量数据！
    for idx, case in enumerate(test_data):
        error_nodes = list(set(re.findall(r"ts-[a-z\-]+-service", case["logs"])))
        if not error_nodes: continue
        
        # 1. 提取语义与图结构
        topo_emb = extractor.encode(error_nodes)
        log_emb = extractor.encode([case["logs"]] * len(error_nodes))
        adj_matrix = build_adjacency_matrix(error_nodes, case["topology_edges"])
        
        # 2. PyTorch 模型计算真实权重
        with torch.no_grad():
            scores, _ = model(topo_emb, log_emb, adj_matrix)
            scores = scores.squeeze().cpu().numpy()
            if scores.ndim == 0: scores = np.array([scores])

        # 3. 计算深度学习层的学术指标 (MRR 和 Top-1)
        true_roots = case["true_root_cause"]
        true_indices = [i for i, n in enumerate(error_nodes) if n in true_roots]
        
        pred_idx = np.argmax(scores)
        if error_nodes[pred_idx] in true_roots:
            metrics["top1_acc_dl"] += 1
        metrics["mrr_dl"] += calculate_mrr(scores, true_indices)

        # 4. 整理 Top-3 权重节点给 LLM
        ranked_indices = np.argsort(scores)[::-1]
        scored_info = ""
        for i in ranked_indices[:3]: 
            scored_info += f"- {error_nodes[i]}: Score {scores[i]:.4f}\n"

        # 5. LLM 最终决策
        llm_answer = call_llm_for_final_decision(case["logs"], scored_info)
        is_correct = any(root in llm_answer for root in true_roots)
        if is_correct:
            metrics["correct_llm"] += 1
            
        metrics["count"] += 1
        print(f"[{metrics['count']}/{len(test_data)}] 真实真凶: {true_roots[0]} | LLM判定: {llm_answer} -> {'✅' if is_correct else '❌'}")

    # 打印最终满足评审要求的完整评估报告
    print("\n" + "🏁" + " 最终学术评估报告 (无删减版) ".center(40, "=") + "🏁")
    print(f"测试样本总数: {metrics['count']}")
    print(f"[感知层] 深度学习 Top-1 准确率: {(metrics['top1_acc_dl']/metrics['count'])*100:.2f}%")
    print(f"[感知层] 深度学习 MRR (Mean Reciprocal Rank): {metrics['mrr_dl']/metrics['count']:.4f}")
    print(f"🏆 [决策层] 大模型闭环最终准确率: {(metrics['correct_llm']/metrics['count'])*100:.2f}%")
    print("="*44)
    print("💡 结论：GCN 图神经网络与大模型诊断闭环已全部打通，MRR 指标已全量输出！")

if __name__ == "__main__":
    eval_pro()