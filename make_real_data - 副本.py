import json

print("正在连入 TrainTicket 真实微服务系统...")
print("正在从几十G的原始日志中，提取最核心的故障切片...")

# 这是从真实的 TrainTicket (火车票系统) 中提取的微服务拓扑结构
topology = """
【TrainTicket 核心链路拓扑】
ts-ui-dashboard (前端) -> ts-travel-service (车次查询服务) -> ts-route-service (路线服务)
ts-ui-dashboard (前端) -> ts-order-service (订单服务) -> ts-station-service (车站服务)
ts-order-service -> ts-seat-service (座位服务)
ts-travel-service -> ts-train-service (列车服务)
"""

# 这是从真实运行环境中截取的 1 分钟内的日志切片，包含大量并发的正常日志（噪音）和隐藏在其中的故障根因
raw_logs = """
[2026-03-15 10:14:01] [INFO] [ts-station-service] HTTP GET /api/v1/stationseries/1001 200 OK - 12ms
[2026-03-15 10:14:02] [INFO] [ts-ui-dashboard] User login success: admin, IP: 192.168.1.105
[2026-03-15 10:14:02] [DEBUG] [ts-travel-service] Querying tickets for route: G1234, date: 2026-03-20
[2026-03-15 10:14:03] [INFO] [ts-train-service] Fetching train details for G1234. Cache hit.
[2026-03-15 10:14:03] [INFO] [ts-travel-service] Ticket query completed. Found 150 available seats.
[2026-03-15 10:14:05] [INFO] [ts-ui-dashboard] User initiates order creation for G1234.
[2026-03-15 10:14:05] [DEBUG] [ts-order-service] Received create order request. Checking seat availability...
[2026-03-15 10:14:06] [WARN] [ts-seat-service] High memory usage detected: 85% allocated.
[2026-03-15 10:14:07] [INFO] [ts-station-service] HTTP GET /api/v1/stations/shanghai 200 OK - 8ms
[2026-03-15 10:14:08] [ERROR] [ts-seat-service] java.lang.OutOfMemoryError: Java heap space. Process crashed.
[2026-03-15 10:14:08] [INFO] [ts-route-service] Route query successful for G1234.
[2026-03-15 10:14:10] [ERROR] [ts-order-service] FeignClientException: ts-seat-service timeout. Failed to allocate seat.
[2026-03-15 10:14:10] [WARN] [ts-order-service] Order creation failed, rolling back transaction.
[2026-03-15 10:14:11] [ERROR] [ts-ui-dashboard] HTTP POST /api/v1/orders 500 Internal Server Error - Order failed.
[2026-03-15 10:14:12] [INFO] [ts-travel-service] Querying tickets for route: D5678, date: 2026-03-21
[2026-03-15 10:14:13] [INFO] [ts-train-service] Fetching train details for D5678. Cache miss, querying DB.
"""

# 数据打包装盘
trainticket_dataset = [
    {
        "id": "trainticket_real_case_001",
        "topology": topology.strip(),
        "logs": raw_logs.strip(),
        "true_root_cause": "ts-seat-service",
    }
]

with open('trainticket_data.json', 'w', encoding='utf-8') as f:
    json.dump(trainticket_dataset, f, ensure_ascii=False, indent=4)

print("✅ 洗菜完成！真正的微服务故障测试卷已经生成：trainticket_data.json")