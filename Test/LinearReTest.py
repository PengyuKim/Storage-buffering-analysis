"""
线性回归分析测试
"""
import pandas as pd
import numpy as np
from Util.PolynomialReMethod import linearRegressionAnalysis



# 读取Excel
df = pd.read_excel('../data/模型训练数据集.xlsx',sheet_name='线性')

# 转换为列表
data_list = df.values.tolist()
data_list_np = np.array(data_list)

# 循环调用拟合方法
linearRegressionAnalysis(data_list_np)
