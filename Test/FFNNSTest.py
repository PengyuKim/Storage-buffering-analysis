'''
构建FFNNS测试
'''

from Util.FFNNS import conFFNNs
import pandas as pd
import numpy as np

# 读取数据
df = pd.read_excel('../data/模型训练数据集.xlsx',sheet_name='puyang_list')

#按照聚类结果整理数据
X = df.iloc[:, :6].values # 获取数据前六列
Y = df.iloc[:, -1].values # 获取数据倒数第一列

# # 根据聚类序号整理数据（以聚类1为例）
# target = [56,58,75,76,79,80,91,92,95,96,99,100,103,104,131,133,135,137,
#  139,141,143,145,147,149,151,153,155,157,159,161,163,165,167,169,171,173,
#  175,177]

# X_cluster = []
# Y_Cluster = []
# for i in range(0,len(X)):
#     if i in target:
#         X_cluster.append(X[i,:])
#         Y_Cluster.append(Y[i])

conFFNNs(np.array(X),np.array(Y),'../temp/model_puyangAs.keras')

