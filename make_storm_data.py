import json
import random

print("🌩️ 正在制造【批量告警风暴】数据集（共 10 组真实案例）...")

def generate_case(case_id):
    topology = """ts-ui -> ts-travel -> ts-route; ts-ui -> ts-order -> ts-station; ts-order -> ts-seat;"""
    # 备选故障源头
    potential_roots = ["ts-seat-service", "ts-order-service", "ts-station-service", "ts-travel-service"]
    true_root = random.choice(potential_roots)
    
    logs = []
    # 1. 顶部干扰 (800行)
    for _ in range(800):
        logs.append(f"[INFO] 心跳正常，流量负载 {random.randint(10,30)}%")
        
    # 2. 插入真实故障 (3-5行)
    logs.append(f"[ERROR] [{true_root}] 关键异常：连接超时或资源耗尽！")
    logs.append(f"[WARN] ts-ui 收到来自 {true_root} 的 500 错误码。")
    
    # 3. 底部干扰 (800行)
    for _ in range(800):
        logs.append(f"[DEBUG] 数据库查询成功，耗时 {random.randint(1,5)}ms")
        
    random.shuffle(logs) # 彻底打乱，增加搜索难度
    
    return {
        "id": case_id,
        "topology": topology,
        "logs": "\n".join(logs),
        "true_root_cause": true_root
    }

# 一次性生成 10 条
multi_data = [generate_case(f"Storm_{i}") for i in range(1, 11)]

with open('multi_storm_data.json', 'w', encoding='utf-8') as f:
    json.dump(multi_data, f, ensure_ascii=False, indent=4)

print("✅ 批量考卷 `multi_storm_data.json` 已备齐，准备开始大规模扫荡！")