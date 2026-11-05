# -*- coding: utf-8 -*-
"""
读取 dynamic_gate_result(COM).csv，绘制每个渠池的入流流量、出流流量、下游闸前水位。
- 双轴：左轴流量(m³/s)，右轴水位(m)
- 每个渠池一个子图，整体包含12个子图(3行×4列)
- 输出到 ../plot/ 目录
"""

import csv
import os
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# ============ 中文字体设置 ============
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============ 路径配置(基于脚本所在目录的相对路径) ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, '..', 'dataofplot', 'dynamic_gate_result(COM).csv')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'plot')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ 12个闸门信息: (名称, Q列索引, Zup列索引, Zdown列索引) ============
# CSV列: col0=日期, col1=时间(s), col2=上边界Q, col3=上边界Z,
#        col4~6=JZZ49, col7~9=JZZ50, ..., col37~39=JZZ60, col40=下边界Q, col41=下边界Z
GATES = [
    ("滹沱河倒虹吸出口节制闸",   4,  5,  6),
    ("磁河倒虹吸出口节制闸",     7,  8,  9),
    ("沙河（北）倒虹吸出口节制闸", 10, 11, 12),
    ("漠道沟倒虹吸出口节制闸",   13, 14, 15),
    ("唐河倒虹吸出口节制闸",     16, 17, 18),
    ("放水河渡槽进口节制闸",     19, 20, 21),
    ("蒲阳河倒虹吸出口节制闸",   22, 23, 24),
    ("岗头隧洞进口节制闸",       25, 26, 27),
    ("西黑山节制闸",             28, 29, 30),
    ("瀑河倒虹吸出口节制闸",     31, 32, 33),
    ("北易水倒虹吸出口节制闸",   34, 35, 36),
    ("坟庄河倒虹吸出口节制闸",   37, 38, 39),
]
UP_BOUNDARY_Q_COL = 2   # 上边界流量列
TIME_COL = 1             # 时间(s)列

# ============ 读取CSV ============
print("读取CSV:", CSV_PATH)
with open(CSV_PATH, 'r', encoding='gbk') as f:
    reader = csv.reader(f)
    rows = list(reader)

# 前两行是表头, 第三行开始是数据
header_row0 = rows[0]
header_row1 = rows[1]
data_rows = rows[2:]
print(f"数据点数: {len(data_rows)}")

# 提取时间轴(秒)
time_sec = np.array([float(row[TIME_COL]) for row in data_rows])
# 转换为小时便于显示
time_hour = time_sec / 3600.0

# 提取上边界流量
up_boundary_q = np.array([float(row[UP_BOUNDARY_Q_COL]) for row in data_rows])

# 提取每个闸门的 Q, Zup, Zdown
gate_data = []
for name, q_col, zup_col, zdown_col in GATES:
    q = np.array([float(row[q_col]) for row in data_rows])
    zup = np.array([float(row[zup_col]) for row in data_rows])
    zdown = np.array([float(row[zdown_col]) for row in data_rows])
    gate_data.append({'name': name, 'Q': q, 'Zup': zup, 'Zdown': zdown})

# ============ 构建每个渠池的入流/出流/下游闸前水位 ============
# 渠池i: 入流 = 上游来流(首个为上边界Q, 其余为上一个闸门的Q)
#         出流 = 当前闸门的Q
#         下游闸前水位 = 当前闸门的Zup
pools = []
for i, gd in enumerate(gate_data):
    if i == 0:
        inflow = up_boundary_q
        pool_name = "古运河~" + gd['name']
    else:
        inflow = gate_data[i-1]['Q']
        pool_name = gate_data[i-1]['name'].replace("倒虹吸出口节制闸","").replace("渡槽进口节制闸","").replace("隧洞进口节制闸","").replace("节制闸","") + "~" + gd['name']
    outflow = gd['Q']
    downstream_zup = gd['Zup']
    pools.append({
        'name': pool_name,
        'gate_name': gd['name'],
        'inflow': inflow,
        'outflow': outflow,
        'zup': downstream_zup,
    })

# ============ y轴范围辅助函数: 每个子图独立缩放, 加边距避免贴边 ============
def calc_ylim(data_arrays, margin=0.12):
    """基于传入的若干个数组, 计算统一的y轴范围, 加margin比例的上下边距"""
    all_vals = []
    for arr in data_arrays:
        all_vals.extend(arr.tolist() if hasattr(arr, 'tolist') else list(arr))
    dmin, dmax = min(all_vals), max(all_vals)
    pad = (dmax - dmin) * margin
    return (dmin - pad, dmax + pad)

# ============ 绘图 ============
print("绘制子图...")
n_pools = len(pools)  # 12
n_cols = 4
n_rows = (n_pools + n_cols - 1) // n_cols  # 3

fig, axes = plt.subplots(n_rows, n_cols, figsize=(28, 14), sharex=True)
fig.suptitle('各渠池入流/出流流量与下游闸前水位过程线', fontsize=16, fontweight='bold')

# 颜色配置
color_inflow = '#1f77b4'    # 蓝色 - 入流
color_outflow = '#ff7f0e'   # 橙色 - 出流
color_zup = '#2ca02c'       # 绿色 - 水位

for idx, pool in enumerate(pools):
    row = idx // n_cols
    col = idx % n_cols
    ax = axes[row][col] if n_rows > 1 else axes[col]

    # 左轴: 流量(每个子图独立缩放, 加12%边距)
    line1, = ax.plot(time_hour, pool['inflow'], color=color_inflow, linewidth=1.2, label='入流流量')
    line2, = ax.plot(time_hour, pool['outflow'], color=color_outflow, linewidth=1.2, label='出流流量')
    ax.set_ylim(calc_ylim([pool['inflow'], pool['outflow']], margin=1.0))
    ax.set_ylabel('流量 (m³/s)', fontsize=9)
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(True, alpha=0.3)

    # 右轴: 水位(每个子图独立缩放, 加5%边距, 实线, 3位小数刻度)
    ax2 = ax.twinx()
    line3, = ax2.plot(time_hour, pool['zup'], color=color_zup, linewidth=1.3, linestyle='-', label='下游闸前水位')
    ax2.set_ylim(calc_ylim([pool['zup']], margin=1.0))
    ax2.set_ylabel('水位 (m)', fontsize=9)
    ax2.tick_params(axis='y', labelsize=8)
    ax2.yaxis.set_major_formatter(plt.FormatStrFormatter('%.3f'))

    # 子图标题(用闸门简称)
    short_name = pool['gate_name'].replace("倒虹吸出口节制闸","").replace("渡槽进口节制闸","").replace("隧洞进口节制闸","").replace("节制闸","")
    ax.set_title(short_name, fontsize=10, fontweight='bold')

    # 合并图例
    lines = [line1, line2, line3]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper right', fontsize=7, framealpha=0.8)

# 统一x轴标签
for col in range(n_cols):
    axes[n_rows-1][col].set_xlabel('时间 (h)', fontsize=9)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.96])

# 保存
output_path = os.path.join(OUTPUT_DIR, 'dynamic_gate_result.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print(f"图像已保存: {output_path}")

# 也保存一份PDF
output_pdf = os.path.join(OUTPUT_DIR, 'dynamic_gate_result.pdf')
plt.savefig(output_pdf, bbox_inches='tight')
print(f"PDF已保存: {output_pdf}")

plt.show()
