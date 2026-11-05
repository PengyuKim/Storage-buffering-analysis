"""
多项式回归分析测试
"""
import pandas as pd
import numpy as np
from Util.PolynomialReMethod import polynomial_RegressionAnalysis



# 读取Excel
df = pd.read_excel('../data/模型训练数据集.xlsx',sheet_name='多项式')

# 转换为列表
data_list = df.values.tolist()
data_list_np = np.array(data_list)

# 循环调用拟合方法
for i in range(1,4):
    polynomial_RegressionAnalysis(data_list_np,i)


