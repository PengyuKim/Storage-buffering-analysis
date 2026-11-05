'''
@author Jin Pengyu
20260115
'''
import copy
from typing import Dict, List

import pandas as pd

from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation_00D import stateEquSolution_00, orgInputMatrix, \
    storageStateEquResult, \
    calOptimalEquResult
from ZhongxianProject_Storage.Util.BoundaryType_ADMM import BoundaryType_ADMM
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile, readInputfile, series_read


#*******************************************************0号控制器方案及输入bo类构建****************************************************************/


def Control_00D(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, V_Series00, tar, iteration):

    # 构建基础方案类
    project00 = readParafile(bgtm, edtm, 5, 60, 30, '../data/ADMM_C1/模型参数表_0号控制器.xlsx')

    # 赋值各工程实体边界条件
    for name,value in vars(BoundaryType_ADMM).items():
        readInputfile('../data/ADMM_C1/input_00D.xlsx', value, project00)

    # 赋值状态空间方程bo类
    (matrix00, x_matrix00, d_offtake_matrix00, refer_traj00, matrix_Q00, matrix_R00, matrix_con00
     , tp_uplevel00, boundaryLevel00, flowLimit_con00, ini_Flow00,
     selection_matrix00) = orgInputMatrix(project00)

    # 组织外部输入的闸门过流流量边界
    df = pd.read_excel('../data/ADMM_C1/input_00D.xlsx','boundary_Flowseries')
    dict_tp00 = series_read(df)

    target_nu00 = tar+1
    id_tar00 = project00.gateEntitys[target_nu00].id

    # 处理dict，改为流量调控值形式
    dict_res00: Dict[str, List[float]] = dict() # 处理结果
    for i in dict_tp00.keys():
        re = list()
        for t in range(1,len(dict_tp00[i])):
            re.append(dict_tp00[i][t]-dict_tp00[i][t-1])
        dict_res00[i] = re
        if i != id_tar00:
            project00.seekEntityById(i,EntityType.GATE).flowseries = dict_tp00[i]

    # 创建初始值，然后索引不同时刻的控制动作序列
    if target_nu00 == 1 and iteration == 0:
        V_Series00['JZZ55'] = dict_res00['JZZ55'] #上游流量边界
        V_Series00['V22k'] = dict_res00['JZZ57']
        V_Series00['V11k'] = dict_res00['JZZ56'] #V11kplus
        V_Series00['V21k'] = dict_res00['JZZ57']
        V_Series00['V12k'] = dict_res00['JZZ56']
        V22k = V_Series00['V22k']
        V11kplus = V_Series00['V11k']
        V21k = V_Series00['V21k']
        V12k = V_Series00['V12k']
    else:
        V22k = V_Series00['V22k']
        V11kplus = V_Series00['V11k'] #V11kplus
        V21k = V_Series00['V21k']
        V12k = V_Series00['V12k']

    if target_nu00 == 1 and iteration == 0: # 这里还得加一个时间标签，等着统一梳理完以后再加
        lamada_1k_12.extend([0 for _ in range(len(dict_res00['JZZ56']))])
        lamada_2k_12.extend([0 for _ in range(len(dict_res00['JZZ56']))])


    # 调用二次规划求解器计算
    st_u00 = stateEquSolution_00(copy.deepcopy(matrix00), copy.deepcopy(x_matrix00), copy.deepcopy(d_offtake_matrix00)
                            , copy.deepcopy(refer_traj00), copy.deepcopy(matrix_Q00), copy.deepcopy(matrix_R00)
                            , copy.deepcopy(matrix_con00), copy.deepcopy(tp_uplevel00), copy.deepcopy(boundaryLevel00)
                            , copy.deepcopy(flowLimit_con00), copy.deepcopy(ini_Flow00), selection_matrix00, target_nu00
                            , dict_res00, V21k, lamada_1k_12, beta, V12k, V22k, lamada_2k_12, V11kplus, project00)

    # 根据最优解计算中间状态值
    flow_series00, x_matrix_00, x_uplevel_timelen00 = calOptimalEquResult(st_u00,tp_uplevel00,ini_Flow00,project00
                                                                   , matrix00, x_matrix00, d_offtake_matrix00
                                                                   , dict_res00, target_nu00, refer_traj00, matrix_Q00, matrix_R00)

    # 结果保存
    storageStateEquResult(flow_series00, x_matrix_00, x_uplevel_timelen00, project00)


    # 更新V11k+1和V21k+1
    # 定义模拟时间步长
    timestep: int = project00.timestep

    # 定义控制时间步长
    contimestep: int = project00.contimestep
    if target_nu00 == 1:
        update_V11 = []
        for i in range(0, len(dict_res00['JZZ56'])):
            if i * timestep % contimestep == 0:
                update_V11.append(st_u00[i * timestep // contimestep][1])
            else:
                update_V11.append(0.0)
        V_Series00['V11k'] = update_V11 #V11kplus
    else:
        update_V21 = []
        for i in range(0, len(dict_res00['JZZ57'])):
            if i * timestep % contimestep == 0:
                update_V21.append(st_u00[i * timestep // contimestep][2])
            else:
                update_V21.append(0.0)
        V_Series00['V21k'] = update_V21 #V21kplus


    # # 结果保存
    # if target_nu00 ==2:
    #     storageEndResult(project00.seekEntityById('JZZ57', EntityType.GATE), st_u00, project00.seekEntityById('JZZ57', EntityType.GATE).flowseries[0], project00)
    #
    #
    # # 输出结果
    # writeOutput(project00)
