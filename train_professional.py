import torch
import json
import re
from model_fusion import CrossAttentionFusion, FeatureExtractor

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

def train_pro():
    print("🚀 正在加载 TrainTicket 真实架构、GCN图网络与 SBERT 提取器...")
    extractor = FeatureExtractor()
    model = CrossAttentionFusion(embed_dim=384)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    criterion = torch.nn.BCELoss()

    with open("trainticket_dataset.json", 'r', encoding='utf-8') as f:
        data = json.load(f)

    model.train()
    for epoch in range(5):
        total_loss = 0
        for case in data:
            error_nodes = list(set(re.findall(r"ts-[a-z\-]+-service", case["logs"])))
            if not error_nodes: continue
            
            # 提取特征
            topo_emb = extractor.encode(error_nodes) 
            log_emb = extractor.encode([case["logs"]] * len(error_nodes)) 
            
            # 🌟 关键新增：构建并传入邻接矩阵，让 GCN 运转起来！
            adj_matrix = build_adjacency_matrix(error_nodes, case["topology_edges"])

            true_roots = case["true_root_cause"]
            labels = torch.tensor([1.0 if n in true_roots else 0.0 for n in error_nodes]).unsqueeze(0)

            optimizer.zero_grad()
            # 🌟 关键新增：前向传播加上 adj_matrix
            scores, _ = model(topo_emb, log_emb, adj_matrix)
            
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(data):.4f}")

    torch.save(model.state_dict(), "best_model_pro.pth")
    print("✅ 包含 GCN 参数的全新权重已保存：best_model_pro.pth")

if __name__ == "__main__":
    train_pro()