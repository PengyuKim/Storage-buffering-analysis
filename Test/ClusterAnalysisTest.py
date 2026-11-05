'''
Cluster analysis Test
written by Jin peng yu
'''
import pandas as pd
import numpy as np
from Util.ClusterAnalysis import PCA_HCA

# 读取数据样本
df = pd.read_excel('../data/模型训练数据集.xlsx', sheet_name='cluster')

# 提取前五列数据
data_f = df.iloc[:, :5]
numpy_data = data_f.to_numpy()

# 提取最后一列标签
last_col = df.columns[:5].to_numpy()

# 调用方法计算
PCA_HCA(numpy_data,last_col)



