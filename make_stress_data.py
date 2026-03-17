import json
import random

print("🏋️ 正在制造【极端压力测试】数据集（1k, 5k, 10k 行日志）...")

def generate_noise(count):
    services = ["ts-ui", "ts-order", "ts-seat", "ts-station", "ts-travel"]
    return [f"[INFO] [{random.choice(services)}] 正常心跳检查，负载平衡中..." for _ in range(count)]

def create_stress_case(noise_count):
    topology = "ts-ui -> ts-order -> ts-seat;"
    true_root = "ts-seat-service"
    
    # 插入 3 行关键故障日志
    error_logs = [
        "[ERROR] [ts-seat-service] java.lang.OutOfMemoryError: Java heap space",
        "[WARN] [ts-order-service] 向上游服务 ts-seat 发起连接失败",
        "[FATAL] [ts-seat-service] 进程已崩溃，尝试自动重启..."
    ]
    
    all_logs = generate_noise(noise_count) + error_logs
    random.shuffle(all_logs)
    
    return {
        "noise_level": noise_count,
        "topology": topology,
        "logs": "\n".join(all_logs),
        "true_root_cause": true_root
    }

# 生成三组压力测试数据
stress_data = [create_stress_case(1000), create_stress_case(5000), create_stress_case(10000)]

with open('stress_data.json', 'w', encoding='utf-8') as f:
    json.dump(stress_data, f, ensure_ascii=False, indent=4)

print("✅ 压力测试卷 `stress_data.json` 已生成！")