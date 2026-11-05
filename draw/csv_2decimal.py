# -*- coding: utf-8 -*-
"""
读取 dynamic_gate_result(COM).csv，将所有数值数据保留两位小数，
日期和时间列保持原样，表头保持原样。
输出到同目录下的新文件。
"""

import csv
import os

# ============ 路径配置(基于脚本所在目录的相对路径) ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(SCRIPT_DIR, '..', 'dataofplot', 'dynamic_gate_result(COM).csv')
OUTPUT_PATH = os.path.join(SCRIPT_DIR, '..', 'dataofplot', 'dynamic_gate_result(COM)_2decimal.csv')

# ============ 列配置 ============
# col0: 日期, col1: 时间(s) → 保持原样
# col2~col41: 数值数据 → 保留两位小数
KEEP_COLS = {0, 1}  # 保持原样的列索引
HEADER_ROWS = 2      # 前两行是表头，全部保持原样

# ============ 读取CSV ============
print("读取:", INPUT_PATH)
with open(INPUT_PATH, 'r', encoding='gbk') as f:
    reader = csv.reader(f)
    rows = list(reader)

print(f"总行数: {len(rows)}, 列数: {len(rows[0])}")

# ============ 处理数据 ============
output_rows = []
for i, row in enumerate(rows):
    if i < HEADER_ROWS:
        # 表头行全部保持原样
        output_rows.append(row)
    else:
        # 数据行: KEEP_COLS保持原样, 其余数值保留两位小数
        new_row = []
        for j, val in enumerate(row):
            if j in KEEP_COLS:
                new_row.append(val)
            else:
                try:
                    num = float(val)
                    new_row.append(f"{num:.2f}")
                except (ValueError, TypeError):
                    # 非数值(如空字符串)保持原样
                    new_row.append(val)
        output_rows.append(new_row)

# ============ 写出CSV ============
print("写出:", OUTPUT_PATH)
with open(OUTPUT_PATH, 'w', encoding='gbk', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(output_rows)

print(f"完成! 共处理 {len(output_rows) - HEADER_ROWS} 行数据")
print(f"输出文件: {OUTPUT_PATH}")

# ============ 校验: 打印前3行和最后1行对比 ============
print("\n=== 校验: 前3行(含表头) ===")
for i in range(min(3, len(output_rows))):
    print(f"row{i}: {output_rows[i][:8]}...")
print("\n=== 校验: 最后1行 ===")
print(f"row{len(output_rows)-1}: {output_rows[-1][:8]}...")
