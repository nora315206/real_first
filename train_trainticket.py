import torch
import torch.nn as nn
import torch.optim as optim
import json
import re
from model_fusion import CrossAttentionFusion

# 改进版的词向量提取（适配真实的微服务名称）
def get_simple_emb(nodes_list, embed_dim=256):
    torch.manual_seed(42)
    lookup = nn.Embedding(500, embed_dim) 
    # 用 hash 把 ts-order-service 转成数字索引
    indices = torch.tensor([abs(hash(n)) % 500 for n in nodes_list])
    return lookup(indices).unsqueeze(0)

def train():
    # 1. 加载真实的 TrainTicket 数据集
    print("📦 正在加载 TrainTicket 真实架构数据集...")
    with open("trainticket_dataset.json", 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    device = torch.device("cpu")
    model = CrossAttentionFusion(embed_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    print(f"🚀 开始训练工业级模型...")

    for epoch in range(5): # 演示用，跑 5 轮即可看到 Loss 下降
        total_loss = 0
        for case in train_data:
            # 【关键修改】用正则提取真实的微服务名称
            error_nodes = list(set(re.findall(r"ts-[a-z\-]+-service", case["logs"])))
            if not error_nodes: continue
            
            true_roots = case["true_root_cause"]
            labels = torch.tensor([1.0 if n in true_roots else 0.0 for n in error_nodes]).unsqueeze(0).to(device)
            
            topo_emb = get_simple_emb(error_nodes).to(device)
            log_emb = get_simple_emb(error_nodes).to(device)
            
            optimizer.zero_grad()
            scores, _ = model(topo_emb, log_emb)
            
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(train_data):.4f}")

    # 保存新的专属权重
    torch.save(model.state_dict(), "best_model_trainticket.pth")
    print("🎯 训练完成！TrainTicket 专属权重已保存为 best_model_trainticket.pth")

if __name__ == "__main__":
    train()