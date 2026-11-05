"""
数值模拟测试方法
"""
import pandas as pd

from RealtimeScheduling.IdStateEquCalculation import stateEquSolution, orgInputMatrix, storageStateEquResult, writeOutput
from RealtimeScheduling.IdSimulationModel import calSimulationResult
from Util.BoundaryType import BoundaryType
from Util.ProjectUtil import readParafile, readInputfile
import copy

# 读取时间
bgtm: str = '2024-12-24 00:00:00'
edtm: str = '2024-12-25 00:00:00'

# 构建基础方案类
project = readParafile(bgtm,edtm,5,60,30,'../data/模型参数表_模拟.xlsx')

# 赋值各工程实体边界条件
for name,value in vars(BoundaryType).items():
    readInputfile('../data/input_simulation0417.xlsx',value,project)

# 赋值状态空间方程bo类
(matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
 , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix) = orgInputMatrix(project)

# 读取控制动作序列
df = pd.read_excel('../data/input_simulation60.xlsx',sheet_name='stu')
# 获取除第一列外的每一列的列名
st_u = []
for i in range(len(df)):
    st_u.append([df.iloc[i][1],df.iloc[i][2],df.iloc[i][3],df.iloc[i][4],df.iloc[i][5]])

# 根据最优解计算中间状态值
flow_series, x_matrix, x_uplevel_timelen = calSimulationResult(st_u,tp_uplevel,ini_Flow,project
                                                               , matrix, x_matrix, d_offtake_matrix
                                                               , refer_traj, matrix_Q, matrix_R)

# 结果保存
storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)

# 输出结果
writeOutput(project)
