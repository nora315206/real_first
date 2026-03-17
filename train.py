import torch
import torch.nn as nn
import torch.optim as optim
import json
import re
from model_fusion import CrossAttentionFusion

# --- 极简词向量映射 (真实论文会用 BERT，这里咱们先跑通流程) ---
def get_simple_emb(nodes_list, embed_dim=256):
    # 模拟为每个节点生成一个固定但随机的向量
    torch.manual_seed(42)
    lookup = nn.Embedding(100, embed_dim) 
    # 简单的节点名转索引映射
    indices = torch.tensor([ord(n[-1]) % 100 for n in nodes_list])
    return lookup(indices).unsqueeze(0) # (1, num_nodes, dim)

def train():
    # 1. 加载数据
    with open("train_data.json", 'r') as f:
        train_data = json.load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrossAttentionFusion(embed_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    print(f"🚀 开始在 {device} 上训练模型...")

    for epoch in range(10): # 跑10轮
        total_loss = 0
        for case in train_data:
            # 提取报错节点
            error_nodes = list(set(re.findall(r"Node_[A-Z]", case["logs"])))
            true_roots = case["true_root_cause"]
            
            # 构造标签 (真凶是1，其余是0)
            labels = torch.tensor([1.0 if n in true_roots else 0.0 for n in error_nodes]).unsqueeze(0).to(device)
            # 构造输入向量 (模拟检索)
            topo_emb = get_simple_emb(error_nodes).to(device)
            log_emb = get_simple_emb(error_nodes).to(device) # 这里简化处理，让日志特征也来自节点
            
            # 前向传播
            optimizer.zero_grad()
            scores, _ = model(topo_emb, log_emb)
            
            # 计算损失并回传
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/10 | Loss: {total_loss/len(train_data):.4f}")

    # 保存训练好的模型权重
    torch.save(model.state_dict(), "best_model.pth")
    print("🎯 训练完成！权重已保存为 best_model.pth")

if __name__ == "__main__":
    train()