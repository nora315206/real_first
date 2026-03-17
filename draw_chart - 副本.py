import matplotlib.pyplot as plt
import numpy as np

# 数据准备
methods = ['Baseline', 'Ours']
accuracy = [20.0, 100.0]
tokens = [25905, 1275]

# 设置全局字体和图表大小
plt.rcParams['font.sans-serif'] = ['SimHei'] # Windows 适用，Mac 可换 'Arial Unicode MS'
plt.rcParams['axes.unicode_minus'] = False
fig, ax1 = plt.subplots(figsize=(8, 6))

# --- 绘制准确率 (左轴, 柱状图) ---
color_acc = '#4C72B0' # 经典科技蓝
bars = ax1.bar(methods, accuracy, color=color_acc, width=0.4, alpha=0.8, label='准确率 (%)')
ax1.set_ylabel('根因定位准确率 (%)', color=color_acc, fontsize=12, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color_acc)
ax1.set_ylim(0, 115)

# 在柱子上显示具体数值
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color=color_acc)

# --- 绘制 Token 消耗 (右轴, 折线图) ---
ax2 = ax1.twinx()
color_token = '#DD8452' # 活力橙
line = ax2.plot(methods, tokens, color=color_token, marker='o', markersize=10, linewidth=3, label='Token 消耗量')
ax2.set_ylabel('总 Token 消耗 (个)', color=color_token, fontsize=12, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color_token)
ax2.set_ylim(0, 30000)

# 在折线点上显示具体数值
for i, txt in enumerate(tokens):
    ax2.text(methods[i], tokens[i] + 1000, f'{txt:,}', ha='center', va='bottom', fontsize=11, fontweight='bold', color=color_token)

# --- 标题与细节修饰 ---
plt.title('Baseline vs Ours: 准确率与 Token 消耗对比 (深层链路场景)', fontsize=14, pad=15, fontweight='bold')
fig.tight_layout()

# 添加图例
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center', bbox_to_anchor=(0.5, 0.5))

plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.savefig('result_chart.png', dpi=300)
print("✅ 图表已生成并保存为 result_chart.png ！")
plt.show()