'''
二次函数求解测试
'''
import numpy as np
from Util.QuadraticFunctionSolve import genetic_algorithm
from Util.QuadraticFunctionSolve import quadraticSolve
import pandas as pd


# 读取外层数据
data = pd.read_excel('../data/参数辨识.xlsx',sheet_name='开度换算_二次函数')
colum_data = data['系数']
colum_data_flow = data['实测流量']
colum_data_deltaH = data['闸前、后水头差']
colum_data_B = data['闸室底宽']

# 数据转换
colum_data_np = np.array(colum_data)
colum_data_flow_np = np.array(colum_data_flow)
colum_data_deltaH_np = np.array(colum_data_deltaH)
colum_data_B_np = np.array(colum_data_B)
tpresult: list[str] = list()


# 获取数据进行测试计算
size: int = 0
for id in colum_data_np:
    para = id.split(',')
    best_solution_x,best_solution_f = genetic_algorithm(float(para[0]), float(para[1]), float(para[2])
                                      , float(colum_data_B_np[size]), float(colum_data_deltaH_np[size])
                                      , float(colum_data_flow_np[size]))
    tp: str = str(best_solution_x)+','+str(best_solution_f)
    tpresult.append(tp)
    size+= 1

# 循环输出结果
for tp in tpresult:
    print(tp,end="\n")







# # 获取外层数据
# data = pd.read_excel('../data/参数辨识.xlsx',sheet_name='开度换算_二次函数')
# # 获取对应数据
# colum_data = data['系数']
# colum_data_flow = data['实测流量']
# # 数据类型转换
# colum_data_np = np.array(colum_data)
# colum_data_flownp = np.array(colum_data_flow)
# #循环数据计算结果
# i: int = 0
# for tp in colum_data:
#     # 打断
#     tp_split = tp.split(',')
#     # 导入方法
#     roots = quadraticSolve(float(tp_split[0]),float(tp_split[1]),float(tp_split[2]),float(colum_data_flownp[i]))
#
#     # 输出root
#     for root in roots:
#         print(root,end=' ')
#         # print('\t')
#     # 换行
#     print()
#     i+= 1