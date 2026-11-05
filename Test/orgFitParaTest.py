"""
拟合积分时滞参数入参表测试
"""
import pandas as pd
from Util.HydrodynamicUtil import orgParaTable


df_Q = pd.read_excel('../data/参数拟合工作表new.xlsx',sheet_name='Qin_备查')
df_H = pd.read_excel('../data/参数拟合工作表new.xlsx', sheet_name='H_备查')

# 初始化一个空字典用于存储最终结果
result_Q = {}

# 遍历 DataFrame 的每一行
for index, row in df_Q.iterrows():
    channel = df_Q.iloc[index, 0]
    frequency = str(df_Q.iloc[index, 1])
    frequency = float(frequency)
    frequency = round(frequency, 2)
    frequency = str(frequency)
    values = df_Q.iloc[index, 2]

    # 如果渠道名称不在结果字典中，为该渠道创建一个新的空字典
    if channel not in result_Q:
        result_Q[channel] = {}

    # 将取值频率和对应的值添加到该渠道的字典中
    result_Q[channel][frequency] = values

# 初始化一个空字典用于存储最终结果
result_H = {}

# 遍历 DataFrame 的每一行
for index, row in df_H.iterrows():
    channel = df_H.iloc[index, 0]
    frequency = str(df_H.iloc[index, 1])
    frequency = float(frequency)
    frequency = round(frequency, 2)
    frequency = str(frequency)
    values = df_H.iloc[index, 2]

    # 如果渠道名称不在结果字典中，为该渠道创建一个新的空字典
    if channel not in result_H:
        result_H[channel] = {}

    # 将取值频率和对应的值添加到该渠道的字典中
    result_H[channel][frequency] = values

orgParaTable('../data/参数拟合工作表new.xlsx', result_H, result_Q)


