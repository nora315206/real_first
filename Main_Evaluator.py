import json
import time
import collections
from openai import OpenAI

# ================= 1. 配置区 =================
MY_API_KEY = "sk-eedfzbhoejmrqfobyjhzficjznvcbzwxcvscomovvgvndwzq"
MY_BASE_URL = "https://api.siliconflow.cn/v1"
MY_MODEL_NAME = "deepseek-ai/DeepSeek-V3" 
client = OpenAI(api_key=MY_API_KEY, base_url=MY_BASE_URL)

# ================= 2. 动态图自动打分器 (不写死任何节点) =================
class DynamicPerceptionScorer:
    def __init__(self, edges):
        self.callers = {}  
        self.graph = collections.defaultdict(list) 
        self.nodes = set()
        
        # 1. 动态建图 (解析传进来的边列表)
        for parent, child in edges:
            self.callers[child] = parent
            self.graph[parent].append(child)
            self.nodes.add(parent)
            self.nodes.add(child)
            
        # 2. BFS 算法自动计算深度权重
        self.depth_weights = {}
        # 找出根节点（没有上游的节点，比如 ts-ui）
        self.roots = [n for n in self.nodes if n not in self.callers]
        
        queue = [(r, 0.2) for r in self.roots] 
        while queue:
            curr_node, current_weight = queue.pop(0)
            self.depth_weights[curr_node] = current_weight
            
            for child in self.graph[curr_node]:
                # 每一层权重自动递增，最高 1.0
                next_weight = min(1.0, current_weight + 0.4)
                queue.append((child, next_weight))

    def calculate_scores(self, candidates):
        # 扫描此时哪些节点在报错
        error_nodes = set()
        for log in candidates:
            for node in self.nodes:
                if node in log: 
                    error_nodes.add(node)

        # 动态因果推断打分
        res = []
        for log in candidates:
            score = 0.1
            for node in self.nodes:
                if node in log:
                    weight = self.depth_weights.get(node, 0.5)
                    caller = self.callers.get(node)
                    
                    # 动态因果逻辑：我是底层，且我的上游也在报错 -> 真凶 (1.0)
                    if caller and caller in error_nodes:
                        score = weight * 1.0
                    # 动态因果逻辑：我不是根节点，但我上游没报错 -> 孤立假警报 (0.2)
                    elif node not in self.roots and caller not in error_nodes:
                        score = weight * 0.2
                    else:
                        score = weight * 0.5
            res.append(f"[Score: {score:.2f}] {log}")
        return "\n".join(res)

# ================= 3. 实验引擎 =================
def run_experiment(name, dataset, mode):
    print(f"\n🚩 正在突围: {name}...")
    results = {"correct": 0, "tokens": 0, "time": 0.0, "total": 0}
    
    for case in dataset:
        # 读取边列表拓扑
        topo_edges, logs, answer = case['topology_edges'], case['logs'], case['true_root_cause']
        topo_str = str(topo_edges) # 转成字符串展示给大模型
        
        if mode == "vanilla": 
            prompt_logs = logs 
        else:
            cands = [l for l in logs.split('\n') if "ERROR" in l]
            if mode == "ours": 
                prompt_logs = DynamicPerceptionScorer(topo_edges).calculate_scores(cands)
            else: 
                prompt_logs = "\n".join(cands)

        # 严格指令防跑偏
        if mode == "ours":
            prompt = f"系统拓扑调用关系(边列表)：{topo_str}\n日志：\n{prompt_logs}\n【严格指令】：直接找出 [Score] 最高的那行日志对应的节点名。只输出一个节点名（如 ts-ui），绝对不要解释！"
        else:
            prompt = f"系统拓扑调用关系(边列表)：{topo_str}\n日志：\n{prompt_logs}\n【严格指令】：根据以上报错推断唯一根因节点。只输出一个节点名（如 ts-ui），绝对不要解释！"
        
        time.sleep(2.5) # 防封号冷却
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=MY_MODEL_NAME, 
                messages=[{"role": "user", "content": prompt}], 
                temperature=0.1
            )
            results["time"] += (time.time() - start)
            results["tokens"] += resp.usage.total_tokens
            results["total"] += 1
            
            if answer.lower() in resp.choices[0].message.content.lower():
                results["correct"] += 1
        except Exception as e:
            print(f"⚠️ 请求异常: {e}")
            continue
            
    return results

# ================= 4. 主程序入口 =================
if __name__ == "__main__":
    try:
        with open('eval_dataset_v4.json', 'r', encoding='utf-8') as f: 
            dataset = json.load(f)
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        exit()

    res_a = run_experiment("Baseline", dataset, "vanilla")
    res_b = run_experiment("Ablation", dataset, "retrieval_only")
    res_c = run_experiment("Ours V6.0 (Dynamic Graph)", dataset, "ours")

    print("\n" + " V6.0 动态图算法终极战报 ".center(50, "="))
    print(f"{'组别':<22} | {'准确率':<8} | {'Token':<8} | {'耗时':<8}")
    print("-" * 56)
    for name, res in [("Baseline", res_a), ("Ablation", res_b), ("Ours V6.0", res_c)]:
        acc = (res['correct']/res['total']*100) if res['total']>0 else 0
        avg_t = (res['tokens']/res['total']) if res['total']>0 else 0
        print(f"{name:<22} | {acc:>7.1f}% | {avg_t:>6.0f} | {res['time']:>7.2f}s")
    print("=" * 56)