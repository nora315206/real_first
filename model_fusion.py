import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

# 1. 评审要求的：真正的图卷积网络 (GCN) 层
class SimpleGCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(SimpleGCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x: [batch, num_nodes, in_features]
        # adj: [batch, num_nodes, num_nodes] (微服务调用邻接矩阵)
        # GCN 核心数学公式：A * X * W
        support = self.linear(x)
        output = torch.bmm(adj, support)
        return F.relu(output)

class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim=384):
        super(CrossAttentionFusion, self).__init__()
        # 加入 GCN 提取拓扑结构
        self.gcn = SimpleGCNLayer(embed_dim, embed_dim)
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)
        self.fc = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, topo_emb, log_emb, adj_matrix):
        # 1. 拓扑语义先经过 GCN，融合真实的微服务调用图谱
        gcn_topo = self.gcn(topo_emb, adj_matrix)
        # 2. 交叉注意力：图谱特征(Query) 与 日志特征(Key/Value) 融合
        attn_output, attn_weights = self.multihead_attn(gcn_topo, log_emb, log_emb)
        scores = self.fc(attn_output) 
        return self.sigmoid(scores).squeeze(-1), attn_weights

class FeatureExtractor:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def encode(self, text_list):
        with torch.no_grad():
            embeddings = self.model.encode(text_list, convert_to_tensor=True)
        return embeddings.clone().detach().unsqueeze(0)