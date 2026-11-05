'''
copula函数测试
'''
import numpy as np
from decimal import Decimal
import pandas as pd
from Util.CorrelationAnalysisUtil import copulaFunctionFittingBypy

# 读取数据
dataseries = pd.read_excel('../data/模型训练数据集.xlsx',sheet_name='analysis')
data_array = dataseries.values
# data_array_round = np.around(data_array,decimals=2)

copulaFunctionFittingBypy(data_array)