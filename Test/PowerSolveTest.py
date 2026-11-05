'''
幂函数求解测试
'''
import pandas as pd
import numpy as np
from Util.QuadraticFunctionSolve import powerFunSolve, genetic_algorithm

# 读取外层数据
data = pd.read_excel('../data/参数辨识.xlsx',sheet_name='开度换算_幂指函数')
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
    best_solution_x,best_solution_f = genetic_algorithm(float(para[0]), float(para[1]), 0
                                      , float(colum_data_B_np[size]), float(colum_data_deltaH_np[size])
                                      , float(colum_data_flow_np[size]))
    tp: str = str(best_solution_x)+','+str(best_solution_f)
    tpresult.append(tp)
    size += 1

# 循环输出结果
for tp in tpresult:
    print(tp,end="\n")



