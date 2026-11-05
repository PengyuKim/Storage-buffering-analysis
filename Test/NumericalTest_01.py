'''
测试积分时滞算例
'''
import copy
import sys
from typing import Dict, List

import pandas as pd

from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation_01D import storageEndResult
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation_01D import stateEquSolution_01, orgInputMatrix, \
    storageStateEquResult, \
    writeOutput, calOptimalEquResult
from ZhongxianProject_Storage.Util.BoundaryType_ADMM import BoundaryType_ADMM
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile, readInputfile, series_read

sys.setrecursionlimit(10000)

# 读取时间
bgtm: str = '2024-12-24 00:00:00'
edtm: str = '2024-12-24 08:00:00'

# 构建基础方案类
project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ADMM_C1/模型参数表_1号控制器.xlsx')

# 赋值各工程实体边界条件
for name,value in vars(BoundaryType_ADMM).items():
    readInputfile('../data/ADMM_C1/input_01test.xlsx', value, project)

# 赋值状态空间方程bo类
(matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
 , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow,
 selection_matrix) = orgInputMatrix(project)

# 组织外部输入的闸门过流流量边界
df = pd.read_excel('../data/ADMM_C1/input_01test.xlsx','boundary_Flowseries')
dict_tp = series_read(df)

target_nu = 0
id_tar = project.gateEntitys[target_nu].id

# 处理dict，改为流量调控值形式
dict_res: Dict[str, List[float]] = dict() # 处理结果
for i in dict_tp.keys():
    re = list()
    for t in range(1,len(dict_tp[i])):
        re.append(dict_tp[i][t]-dict_tp[i][t-1])
    dict_res[i] = re
    if i != id_tar:
        project.seekEntityById(i,EntityType.GATE).flowseries = dict_tp[i]

lamada_1k_12 = [0 for _ in range (len(dict_res['JZZ56']))]
lamada_2k_12 = [0 for _ in range (len(dict_res['JZZ56']))]
lamada_2k_23 = [0 for _ in range (len(dict_res['JZZ56']))]
lamada_3k_23 = [0 for _ in range (len(dict_res['JZZ56']))]

V11K_plus = dict_res['JZZ56']
V22K = dict_res['JZZ57']
V12k_plus = dict_res['JZZ56']
V32k = dict_res['JZZ58']
v33k = dict_res['JZZ58']
v22k_plus = dict_res['JZZ57']
dict_res['V12k'] = dict_res['JZZ56']
dict_res['V22k'] = dict_res['JZZ57']
dict_res['V32k'] = dict_res['JZZ58']

# 调用二次规划求解器计算
st_u = stateEquSolution_01(copy.deepcopy(matrix), copy.deepcopy(x_matrix), copy.deepcopy(d_offtake_matrix)
                        , copy.deepcopy(refer_traj), copy.deepcopy(matrix_Q), copy.deepcopy(matrix_R)
                        , copy.deepcopy(matrix_con), copy.deepcopy(tp_uplevel), copy.deepcopy(boundaryLevel)
                        , copy.deepcopy(flowLimit_con), copy.deepcopy(ini_Flow), selection_matrix, target_nu
                        , dict_res, V11K_plus, V22K, lamada_1k_12, 0.000, 0.000, V12k_plus, V32k, lamada_2k_12
                        , lamada_2k_23, lamada_3k_23, v33k, v22k_plus, project)



# 根据最优解计算中间状态值
flow_series, x_matrix, x_uplevel_timelen = calOptimalEquResult(st_u,tp_uplevel,ini_Flow,project
                                                               , matrix, x_matrix, d_offtake_matrix
                                                               , dict_res, target_nu, refer_traj, matrix_Q, matrix_R)

# 结果保存
storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)

# 结果保存
if target_nu ==2:
    storageEndResult(project.seekEntityById('JZZ58', EntityType.GATE), st_u, project.seekEntityById('JZZ58', EntityType.GATE).flowseries[0], project)

# 输出结果
writeOutput(project)