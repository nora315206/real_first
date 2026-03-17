from collections import defaultdict

class Scorer:
    @staticmethod
    def calculate_scores(topology_edges, error_nodes):
        # 1. 建图
        graph = defaultdict(list)
        in_degree = defaultdict(int)
        for u, v in topology_edges:
            graph[u].append(v)
            in_degree[v] += 1
            if u not in in_degree:
                in_degree[u] = 0

        # 2. 找到源头节点
        roots = [node for node in in_degree if in_degree[node] == 0]

        # 3. DFS 计算每个节点的拓扑深度
        node_depths = defaultdict(int)
        def dfs(node, current_depth):
            node_depths[node] = max(node_depths[node], current_depth)
            for neighbor in graph[node]:
                dfs(neighbor, current_depth + 1)
        
        for root in roots:
            dfs(root, 1)

        # 4. 只筛选出报错了的节点
        error_depths = {node: node_depths[node] for node in error_nodes if node in node_depths}
        
        if not error_depths:
            return {}

        # 5. 归一化打分 (最深的节点 Node_E 拿满分 1.0)
        max_depth = max(error_depths.values())
        scores = {}
        for node in error_nodes:
            if node in error_depths:
                # 保留两位小数，如 Node_E=1.0, Node_D=0.8, Node_A=0.2
                scores[node] = round(error_depths[node] / max_depth, 2)
            else:
                scores[node] = 0.1 # 没在图里的孤立报错点给极低分
                
        return scores

    @staticmethod
    def format_scores_for_prompt(scores):
        # 把字典转成大模型能看懂的纯文本，比如 "Node_E: 1.00\nNode_A: 0.20"
        return "\n".join([f"{node}: {score:.2f}" for node, score in scores.items()])