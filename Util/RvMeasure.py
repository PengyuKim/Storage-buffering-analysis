"""
RV标定方法
2026-02-03
"""


import numpy as np
import pandas as pd

measured_water_level = []
# 替换为你的实测水位数据（至少50个点）
df = pd.read_excel('../data/Enkf/测试.xlsx', sheet_name='Sheet1')
data_d = df['h']
for i in range(0, len(df['h'])):
    measured_water_level.append(df.iloc[i][0])

# 计算观测噪声方差Rv
Rv = np.var(measured_water_level)
print(f"标定的Rv值：{Rv:.6f}")