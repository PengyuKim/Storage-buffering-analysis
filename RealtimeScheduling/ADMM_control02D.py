"""
@author Jin Pengyu
20260115
"""
import copy
from typing import Dict, List

import pandas as pd

from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation_02D import stateEquSolution_02, orgInputMatrix, \
    calOptimalEquResult, storageStateEquResult, storageEndResult, writeOutput
from ZhongxianProject_Storage.Util.BoundaryType_ADMM import BoundaryType_ADMM
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile, readInputfile, series_read


def orgInputUpdates(path: str,boundaryType: int,project: Project
                    , starttime:str, endtime:str, res:Dict, intake:Dict, deltak: Dict):
    """
    组织输入更新_更新边界条件、更新初始状态
    """

    def limit_read(data, starttime, endtime):
        '''
        读取约束条件数据，并返回列表
        :param data: Excel读取数据框架
        :param starttime: str 开始时间
        :param endtime: str 截止时间
        :return: 闸前水位约束字典
        '''
        t_id = data.iloc[0][0]
        tp_list: List[List[float]] = list()
        tp_dict: Dict[str, List[List[float]]] = dict()
        start_time = pd.to_datetime(starttime)
        end_time = pd.to_datetime(endtime)
        for i in range(len(data.index)):  # 循环读取沿线各节制闸闸前水位约束
            current_time = pd.to_datetime(data.iloc[i][1])  # 将时间列转换为datetime类型
            if start_time <= current_time <= end_time:
                if data.iloc[i][0] == t_id:
                    # 存储节制闸当前时段的闸前水位约束
                    gate_lowerlel = data.iloc[i][2]
                    gate_upperlel = data.iloc[i][3]
                    tp_list.append([gate_lowerlel, gate_upperlel])
                    if current_time == end_time:  # 最后一组数据赋值
                        tp_dict[t_id] = tp_list.copy()
                else:
                    # 赋值节制闸的闸前水位约束
                    tp_dict[t_id] = tp_list.copy()
                    # 为下一个节制闸的闸前水位约束_准备工作
                    tp_list.clear()
                    t_id = data.iloc[i][0]
                    gate_lowerlel = data.iloc[i][2]
                    gate_upperlel = data.iloc[i][3]
                    tp_list.append([gate_lowerlel, gate_upperlel])
        return tp_dict

    def series_read(data, starttime, endtime):
        '''
        读取边界条件序列
        :param data:数据框架
        :return: 边界条件字典
        '''
        t_id = data.iloc[0][0]
        tp_list: List[float] = list()
        tp_dict: Dict[str, List[float]] = dict()
        start_time = pd.to_datetime(starttime)
        end_time = pd.to_datetime(endtime)
        for i in range(len(data.index)):  # 循环读取沿线各节制闸闸前水位约束
            current_time = pd.to_datetime(data.iloc[i][2])  # 将时间列转换为datetime类型
            if start_time <= current_time <= end_time:
                if data.iloc[i][0] == t_id:
                    # 存储节制闸当前时段的闸前水位约束
                    intake_flow = data.iloc[i][3]
                    tp_list.append(intake_flow)
                    if current_time == end_time:
                        tp_dict[t_id] = tp_list.copy()
                else:
                    # 赋值节制闸的闸前水位约束
                    tp_dict[t_id] = tp_list.copy()
                    # 为下一个节制闸的闸前水位约束_准备工作
                    tp_list.clear()
                    t_id = data.iloc[i][0]
                    intake_flow = data.iloc[i][3]
                    tp_list.append(intake_flow)
        return tp_dict
    # 读取Excel文件
    if boundaryType == BoundaryType_ADMM.gate_UpLevelLimit:  # 节制闸闸前水位约束
        df = pd.read_excel(path, sheet_name='gate_levellimit')
        level_dict = limit_read(df, starttime, endtime)
        for i in level_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.level_limit = level_dict[i]  # 闸前水位约束条件赋值

    elif boundaryType == BoundaryType_ADMM.gate_FlowLimit:  # 节制闸过流能力约束
        df = pd.read_excel(path, sheet_name='gate_flowlimit')
        flow_dict = limit_read(df, starttime, endtime)
        for i in flow_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.flow_limit = flow_dict[i]  # 节制闸过流流量约束赋值

    elif boundaryType == BoundaryType_ADMM.intake_flowSeries:  # 分水口取水流量序列赋值
        df = pd.read_excel(path, sheet_name='intake_flowSeries')
        intake_dict = series_read(df, starttime, endtime)
        for i in intake_dict.keys():
            entity = project.seekEntityById(i, EntityType.INTAKE)
            entity.intake_FlowSeries = intake_dict[i]  # 分水口取水流量序列赋值

    elif boundaryType == BoundaryType_ADMM.boundary_Level:  # 工程线路水位边界赋值
        df = pd.read_excel(path, sheet_name='boundary_Level')
        level_dict = series_read(df, starttime, endtime)
        for i in level_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.level_Upstream = level_dict[i]  # 上游水位线路边界赋值

    # elif boundaryType == BoundaryType_ADMM.boundary_DLevel: # 下游水位边界条件赋值
    #     df = pd.read_excel(path, sheet_name='bound_dLevel')
    #     level_dict = series_read(df, starttime, endtime)
    #     for i in level_dict.keys():
    #         entity = project.seekEntityById(i, EntityType.GATE)
    #         entity.level_Downstream= level_dict[i]  # 上游水位线路边界赋值

    elif boundaryType == BoundaryType_ADMM.boundary_IniFlow:  # 工程沿线各节制闸初始流量赋值
        df = pd.read_excel(path, sheet_name='boundary_IniFlow')
        for i in range(len(df.index)):
            id = df.iloc[i][0]
            if res is None:
                ini_flow = df.iloc[i][2]
            else:
                tp_re = res[id]
                ini_flow = tp_re['flow_series'][1]
            entity = project.seekEntityById(id, EntityType.GATE)
            entity.flowseries.append(ini_flow)  # 工程线路沿线各节制闸赋值

    elif boundaryType == BoundaryType_ADMM.boundary_IniLevel:  # 工程沿线各节制闸上、下游初始水位赋值
        df = pd.read_excel(path, sheet_name='boundary_IniLevel')
        for i in range(len(df.index)):
            id = df.iloc[i][0]
            if res is None:
                ini_uplevel = df.iloc[i][2]
                ini_downlevel = df.iloc[i][3]
            else:
                tp_re = res[id]
                ini_uplevel = tp_re['up_level'][1]
                ini_downlevel = tp_re['down_level'][1]
            entity = project.seekEntityById(id, EntityType.GATE)
            if entity.nodeType != 'head':
                entity.level_Upstream.append(ini_uplevel)
            if entity.nodeType != 'end':
                entity.level_Downstream.append(ini_downlevel)  # 工程线路沿线各节制闸上、下游初始水位赋值

    elif boundaryType == BoundaryType_ADMM.boundary_DelayFlow:
        df = pd.read_excel(path, sheet_name='boundary_DelayFlow')
        for i in range(len(df.index)):
            entity = project.seekEntityById(df.iloc[i][0], EntityType.GATE)
            entity.ini_FlowDelay = [float(item) for item in str(df.iloc[i][2]).split(',')]  # 输水延迟流量赋值

    elif boundaryType == BoundaryType_ADMM.boundary_DelayLevel:
        df = pd.read_excel(path, sheet_name='boundary_DelayLevel')
        for i in range(len(df.index)):
            id = df.iloc[i][0]
            if res is None:
                ini_uplevel = df.iloc[i][2]
            elif deltak is not None and id in deltak.keys() and deltak[id] != 0:
                tp_re = res[id]
                # tp_deltak = deltak[id]
                ini_uplevel = tp_re['up_level'][0]-deltak[id]
            else:
                tp_re = res[id]
                ini_uplevel = tp_re['up_level'][0]
            entity = project.seekEntityById(id, EntityType.GATE)
            entity.ini_LevelDelay = ini_uplevel  # 工程线路沿线各节制闸上、下游初始水位赋值
    elif boundaryType == BoundaryType_ADMM.boundary_DelayIntake:
        df = pd.read_excel(path, sheet_name='boundary_DelayIntake')
        for i in range(len(df.index)):
            if intake is None:
                ini_intakeflow = df.iloc[i][2]
            else:
                ini_intakeflow = intake[df.iloc[i][0]][0]
            entity = project.seekEntityById(df.iloc[i][0], EntityType.INTAKE)
            entity.ini_intakeDelay = ini_intakeflow






def Control_02D_MPC(bgtm, edtm, Vseries00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, tar, res, intake, deltak, R):

    # 构建基础方案类
    project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ControlGroup/模型参数表_2号控制器.xlsx')

    # 赋值各工程实体边界条件
    for name, value in vars(BoundaryType_ADMM).items():
        orgInputUpdates('../data/ControlGroup/input_02.xlsx', value, project, bgtm, edtm, res, intake, deltak)

    # 赋值状态空间方程bo类
    (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
     , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow,
     selection_matrix) = orgInputMatrix(project)

    # 更新matrixR
    matrix_R[0, 0] = R


    target_nu = tar
    V34k = Vseries00['V34k']
    V44k = Vseries00['V44k']
    V22K_plus = Vseries00['V22k']
    V32k_plus = Vseries00['V32k']
    v33k = Vseries00['V33k']
    v23k_plus = Vseries00['V23k']

    # 调用二次规划求解器计算
    st_u = stateEquSolution_02(copy.deepcopy(matrix), copy.deepcopy(x_matrix), copy.deepcopy(d_offtake_matrix)
                               , copy.deepcopy(refer_traj), copy.deepcopy(matrix_Q), copy.deepcopy(matrix_R)
                               , copy.deepcopy(matrix_con), copy.deepcopy(tp_uplevel), copy.deepcopy(boundaryLevel)
                               , copy.deepcopy(flowLimit_con), copy.deepcopy(ini_Flow), selection_matrix, target_nu
                               , Vseries00, V22K_plus, V32k_plus, beta, rou, v23k_plus, V34k, V44k, lamada_2k_23
                               , lamada_3k_23, lamada_4k_34, lamada_3k_34, v33k, project)


    # 存储优化结果并更新
    # 定义模拟时间步长
    timestep: int = project.timestep
    # 定义控制时间步长
    contimestep: int = project.contimestep
    if target_nu == 0:
        update_V12 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V12.append(st_u[i * timestep // contimestep][0])
            else:
                update_V12.append(0.0)
        Vseries00['V23k'] = update_V12  # V23kplus

    elif target_nu == 1:
        update_V22 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V22.append(st_u[i * timestep // contimestep][1])
            else:
                update_V22.append(0.0)
        Vseries00['V33k'] = update_V22  # V33kplus

    else:
        update_V43 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V43.append(st_u[i * timestep // contimestep][2])
            else:
                update_V43.append(0.0)
        Vseries00['V43k'] = update_V43  # V43kplus













def Control_02D(bgtm, edtm, Vseries00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, tar, iteration):

    # 构建基础方案类
    project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ADMM_C1/模型参数表_2号控制器.xlsx')

    # 赋值各工程实体边界条件
    for name, value in vars(BoundaryType_ADMM).items():
        readInputfile('../data/ADMM_C1/input_02.xlsx', value, project)

    # 赋值状态空间方程bo类
    (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
     , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow,
     selection_matrix) = orgInputMatrix(project)

    # 组织外部输入的闸门过流流量边界
    df = pd.read_excel('../data/ADMM_C1/input_02.xlsx', 'boundary_Flowseries')
    dict_tp = series_read(df)

    target_nu = tar
    id_tar = project.gateEntitys[target_nu].id

    # 处理dict，改为流量调控值形式
    dict_res: Dict[str, List[float]] = dict()  # 处理结果
    for i in dict_tp.keys():
        re = list()
        for t in range(1, len(dict_tp[i])):
            re.append(dict_tp[i][t] - dict_tp[i][t - 1])
        dict_res[i] = re
        if i != id_tar:
            project.seekEntityById(i, EntityType.GATE).flowseries = dict_tp[i]

    # if tar == 0 and iteration == 0:
    #
    #     lamada_2k_23.extend([0 for _ in range(len(dict_res['JZZ57']))])
    #     lamada_3k_23.extend([0 for _ in range(len(dict_res['JZZ57']))])
    #     lamada_3k_34.extend([0 for _ in range(len(dict_res['JZZ57']))])
    #     lamada_4k_34.extend([0 for _ in range(len(dict_res['JZZ57']))])
    #     Vseries00['JZZ59'] = dict_res['JZZ59']  # 下游流量边界
    #     Vseries00['V43k'] = dict_res['JZZ59']
    #     Vseries00['V34k'] = dict_res['JZZ58']
    #     Vseries00['V44k'] = dict_res['JZZ59']
    #     V34k = Vseries00['V34k']
    #     V44k = Vseries00['JZZ59']
    #     V22K_plus = Vseries00['V22k']
    #     V32k_plus = Vseries00['V32k']
    #     v33k = Vseries00['V33k']
    #     v23k_plus = Vseries00['V23k']
    # else:
    V34k = Vseries00['V34k']
    V44k = Vseries00['V44k']
    V22K_plus = Vseries00['V22k']
    V32k_plus = Vseries00['V32k']
    v33k = Vseries00['V33k']
    v23k_plus = Vseries00['V23k']

    # 调用二次规划求解器计算
    st_u = stateEquSolution_02(copy.deepcopy(matrix), copy.deepcopy(x_matrix), copy.deepcopy(d_offtake_matrix)
                               , copy.deepcopy(refer_traj), copy.deepcopy(matrix_Q), copy.deepcopy(matrix_R)
                               , copy.deepcopy(matrix_con), copy.deepcopy(tp_uplevel), copy.deepcopy(boundaryLevel)
                               , copy.deepcopy(flowLimit_con), copy.deepcopy(ini_Flow), selection_matrix, target_nu
                               , Vseries00, V22K_plus, V32k_plus, beta, rou, v23k_plus, V34k, V44k, lamada_2k_23
                               , lamada_3k_23, lamada_4k_34, lamada_3k_34, v33k, project)

    # 根据最优解计算中间状态值
    # flow_series, x_matrix, x_uplevel_timelen = calOptimalEquResult(st_u, tp_uplevel, ini_Flow, project
    #                                                                , matrix, x_matrix, d_offtake_matrix
    #                                                                , Vseries00, target_nu, refer_traj, matrix_Q,
    #                                                                matrix_R)
    #
    # # 结果保存
    # storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)
    #
    # # 结果保存
    # if target_nu == 2:
    #     storageEndResult(project.seekEntityById('JZZ59', EntityType.GATE), st_u,
    #                      project.seekEntityById('JZZ59', EntityType.GATE).flowseries[0], project)
    #
    # # 输出结果
    # writeOutput(project)


    # 存储优化结果并更新
    # 定义模拟时间步长
    timestep: int = project.timestep
    # 定义控制时间步长
    contimestep: int = project.contimestep
    if target_nu == 0:
        update_V12 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V12.append(st_u[i * timestep // contimestep][0])
            else:
                update_V12.append(0.0)
        Vseries00['V23k'] = update_V12  # V23kplus

    elif target_nu == 1:
        update_V22 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V22.append(st_u[i * timestep // contimestep][1])
            else:
                update_V22.append(0.0)
        Vseries00['V33k'] = update_V22  # V33kplus

    else:
        update_V43 = []
        for i in range(0, len(V34k)):
            if i * timestep % contimestep == 0:
                update_V43.append(st_u[i * timestep // contimestep][2])
            else:
                update_V43.append(0.0)
        Vseries00['V43k'] = update_V43  # V43kplus



