"""
模型预测控制工具
"""
import os
import sys
import time
from multiprocessing import Pool, Manager
from typing import Dict, List

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pandas import DataFrame

from ZhongxianProject_Storage.Util.BoundaryType_ADMM import BoundaryType_ADMM
from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control00 import Control_00_MPC
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control01D import Control_01D_MPC
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control02D import Control_02D_MPC
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control03D import Control_03D_MPC
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import orgInputMatrix, storageStateEquResult, \
    writeOutput, calOptimalEquResult, storageEndResult
from ZhongxianProject_Storage.Util.BoundaryType import BoundaryType
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile, readInputfile

sys.setrecursionlimit(10000)


def saveOutput(project: Project):
    '''
    将模型输出打印到控制台上
    :param project: 模型控制方案类
    :return: 返回存储结果
    '''
    # 存储第0时刻和第1时刻的状态变量值
    dic_gate = {}
    dic_intake = {}
    # 遍历分水口取水流量
    for intake in project.intakeEntitys:
        if not intake.intake_FlowSeries: continue
        intakeflow = intake.intake_FlowSeries
        re_intake = [intakeflow[0], intakeflow[1]]
        dic_intake[intake.id] = re_intake

    # 输出节制闸的水位流量过程
    for i,gate in enumerate(project.gateEntitys):
        tp_dict = {}
        up_level = gate.level_Upstream
        re_ulel = [up_level[1],up_level[1]]
        down_level = gate.level_Downstream
        re_dlel = [down_level[1],down_level[1]]
        flow_series = gate.flowseries
        if isinstance(flow_series[1], np.ndarray):
            tp_add_flow = flow_series[1][0,0]
        else:
            tp_add_flow = flow_series[1]
        re_fser = [flow_series[0], tp_add_flow]
        tp_dict['up_level'] = re_ulel
        tp_dict['down_level'] = re_dlel
        tp_dict['flow_series'] = re_fser
        dic_gate[gate.id] = tp_dict

    return dic_gate, dic_intake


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
    if boundaryType == BoundaryType.gate_UpLevelLimit:  # 节制闸闸前水位约束
        df = pd.read_excel(path, sheet_name='gate_levellimit')
        level_dict = limit_read(df, starttime, endtime)
        for i in level_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.level_limit = level_dict[i]  # 闸前水位约束条件赋值

    elif boundaryType == BoundaryType.gate_FlowLimit:  # 节制闸过流能力约束
        df = pd.read_excel(path, sheet_name='gate_flowlimit')
        flow_dict = limit_read(df, starttime, endtime)
        for i in flow_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.flow_limit = flow_dict[i]  # 节制闸过流流量约束赋值

    elif boundaryType == BoundaryType.intake_flowSeries:  # 分水口取水流量序列赋值
        df = pd.read_excel(path, sheet_name='intake_flowSeries')
        intake_dict = series_read(df, starttime, endtime)
        for i in intake_dict.keys():
            entity = project.seekEntityById(i, EntityType.INTAKE)
            entity.intake_FlowSeries = intake_dict[i]  # 分水口取水流量序列赋值

    elif boundaryType == BoundaryType.boundary_Level:  # 工程线路水位边界赋值
        df = pd.read_excel(path, sheet_name='boundary_Level')
        level_dict = series_read(df, starttime, endtime)
        for i in level_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.level_Upstream = level_dict[i]  # 上游水位线路边界赋值

    elif boundaryType == BoundaryType.boundary_DLevel: # 下游水位边界条件赋值
        df = pd.read_excel(path, sheet_name='bound_dLevel')
        level_dict = series_read(df, starttime, endtime)
        for i in level_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.level_Downstream= level_dict[i]  # 上游水位线路边界赋值

    elif boundaryType == BoundaryType.boundary_IniFlow:  # 工程沿线各节制闸初始流量赋值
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

    elif boundaryType == BoundaryType.boundary_IniLevel:  # 工程沿线各节制闸上、下游初始水位赋值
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

    elif boundaryType == BoundaryType.boundary_DelayFlow:
        df = pd.read_excel(path, sheet_name='boundary_DelayFlow')
        for i in range(len(df.index)):
            entity = project.seekEntityById(df.iloc[i][0], EntityType.GATE)
            entity.ini_FlowDelay = [float(item) for item in str(df.iloc[i][2]).split(',')]  # 输水延迟流量赋值

    elif boundaryType == BoundaryType.boundary_DelayLevel:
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
    elif boundaryType == BoundaryType.boundary_DelayIntake:
        df = pd.read_excel(path, sheet_name='boundary_DelayIntake')
        for i in range(len(df.index)):
            if intake is None:
                ini_intakeflow = df.iloc[i][2]
            else:
                ini_intakeflow = intake[df.iloc[i][0]][0]
            entity = project.seekEntityById(df.iloc[i][0], EntityType.INTAKE)
            entity.ini_intakeDelay = ini_intakeflow

    elif boundaryType == BoundaryType.boundary_Flow:  # 工程线路下游边界流量
        df = pd.read_excel(path, sheet_name='boundary_Flow')
        flow_dict = series_read(df, starttime, endtime)
        for i in flow_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.flowseries = flow_dict[i]  # 下游流量边界赋值


def write_Excel(df_w: DataFrame, excel_path, sheet_name):
    # 加载 Excel 文件
    wb = load_workbook(excel_path)

    # 若工作表存在则删除
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]

    # 创建新的工作表
    new_sheet = wb.create_sheet(sheet_name)

    # 写入表头
    new_sheet.append(df_w.columns.tolist())

    # 逐行写入数据
    for row in df_w.values.tolist():
        new_sheet.append(row)

    # 保存工作簿
    wb.save(excel_path)


def org_As(excel_file_path, target_sheet_name, As_dict: Dict):

    # 加载工作簿
    wb = load_workbook(excel_file_path)

    # 选择目标sheet
    ws = wb[target_sheet_name]

    # 遍历每一行并修改第五列的值
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
        # 确保行索引有效（避免空行）
        if len(row) >= 5:  # 确保第五列存在
            # 获取第五列的单元格
            fifth_cell = row[4]  # 索引从0开始
            target_id = row[0].value
            # 修改第五列的值
            # 这里以一个简单的示例修改：将值加1，你可以根据需求修改逻辑
            fifth_cell.value = As_dict[str(target_id)] if fifth_cell.value is not None else 0

    # 保存工作簿
    wb.save(excel_file_path)


# ====================== 封装并行执行的控制器函数 ======================
def run_control_00(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, k, res, intake, deltak, R):
    """封装0号控制器的调用逻辑"""
    try:
        for i in range(0, 2):
            Control_00_MPC(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, i, res, intake, deltak, R)
        return f"Control_00 执行完成 (k={k})"
    except Exception as e:
        return f"Control_00 执行出错 (k={k}): {str(e)}"


def run_control_01D(bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, k, res, intake, deltak, R):
    """封装1号控制器的调用逻辑"""
    try:
        for i in range(0, 3):
            Control_01D_MPC(bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, i, res, intake, deltak, R)
        return f"Control_01D 执行完成 (k={k})"
    except Exception as e:
        return f"Control_01D 执行出错 (k={k}): {str(e)}"


def run_control_02D(bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, k, res, intake, deltak, R):
    """封装2号控制器的调用逻辑"""
    try:
        for i in range(0, 3):
            Control_02D_MPC(bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, i, res, intake, deltak, R)
        return f"Control_02D 执行完成 (k={k})"
    except Exception as e:
        return f"Control_02D 执行出错 (k={k}): {str(e)}"


def run_control_03D(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, k, res, intake, deltak, R):
    """封装3号控制器的调用逻辑"""
    try:
        for i in range(0, 1):
            Control_03D_MPC(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, i, res, intake, deltak, R)
        return f"Control_03D 执行完成 (k={k})"
    except Exception as e:
        return f"Control_03D 执行出错 (k={k}): {str(e)}"
#
def series_read(data):
    '''
    读取边界条件序列
    :param data:数据框架
    :return: 边界条件字典
    '''
    t_id = data.iloc[0][0]
    tp_list: List[float] = list()
    tp_dict: Dict[str, List[float]] = dict()
    for i in range(len(data.index)):  # 循环读取沿线各节制闸闸前水位约束
        if data.iloc[i][0] == t_id:
            # 存储节制闸当前时段的闸前水位约束
            intake_flow = data.iloc[i][3]
            tp_list.append(intake_flow)
            if i == len(data.index)-1:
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



def singleCalCalculation(bgtm: str, edtm: str, res_T, intake_T, inistart, ini_restart
                         , deltak, target_Type, R, target_flow):
    """
    单一调用优化计算方法
    :param bgtm: str 模拟计算开始时间
    :param edtm: str 模拟计算结束时间
    """
    # 模型单次优化计算
    iterations: int = 5
    # 参数初始化
    lamada_1k_12 = []
    lamada_2k_12 = []
    lamada_2k_23 = []
    lamada_3k_23 = []
    lamada_3k_34 = []
    lamada_4k_34 = []
    beta = 0.0000001
    rou = 0.0000001


    # 使用Manager创建进程间共享的字典（关键！普通字典无法跨进程共享）
    manager = Manager()
    V_Series00 = manager.dict()

    # 新共享
    # 组织外部输入的闸门过流流量边界
    df = pd.read_excel('../data/ControlGroup/input_完整.xlsx', 'boundary_Flowseries')
    dict_tp00 = series_read(df)

    # 处理dict，改为流量调控值形式
    dict_res: Dict[str, List[float]] = dict()  # 处理结果
    for i in dict_tp00.keys():
        re = list()
        for t in range(1, len(dict_tp00[i])):
            re.append(dict_tp00[i][t] - dict_tp00[i][t - 1])
        dict_res[i] = re
    # 00
    lamada_1k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
    lamada_2k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
    V_Series00['V22k'] = dict_res['JZZ57']
    V_Series00['V11k'] = dict_res['JZZ56']  # V11kplus
    V_Series00['V21k'] = dict_res['JZZ57']
    V_Series00['V12k'] = dict_res['JZZ56']
    # 01
    lamada_2k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
    lamada_3k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
    V_Series00['V23k'] = dict_res['JZZ57']  # v23K
    V_Series00['V33k'] = dict_res['JZZ58']
    V_Series00['V32k'] = dict_res['JZZ58']
    # 02
    lamada_4k_34.extend([0 for _ in range(len(dict_res['JZZ57']))])
    V_Series00['JZZ59'] = dict_res['JZZ59']  # 下游流量边界
    V_Series00['V43k'] = dict_res['JZZ59']
    V_Series00['V34k'] = dict_res['JZZ58']
    V_Series00['V44k'] = dict_res['JZZ59']
    # 03
    lamada_3k_34.extend([0 for _ in range(len(dict_res['JZZ58']))])
    for k in range(0, iterations):
        start_time = time.time()

        # ====================== 并行执行控制器（核心改造部分） ======================
        # 创建进程池（建议进程数=CPU核心数，避免过度调度）
        pool = Pool(processes=4)  # 4个控制器对应4个进程

        # 提交并行任务
        task_00 = pool.apply_async(run_control_00,
                                   args=(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, k, res_T, intake_T, deltak, R))
        task_01D = pool.apply_async(run_control_01D, args=(
            bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, k, res_T, intake_T, deltak, R))
        task_02D = pool.apply_async(run_control_02D, args=(
            bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, k, res_T, intake_T, deltak, R))
        task_03D = pool.apply_async(run_control_03D, args=(
            bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, k, res_T, intake_T, deltak, R))

        # 等待所有任务完成并获取结果（可选，用于调试）
        results = [
            task_00.get(),
            task_01D.get(),
            task_02D.get(),
            task_03D.get()
        ]

        # 关闭进程池
        pool.close()
        pool.join()

        # 打印并行执行结果（调试用）
        for res in results:
            print(f"迭代{k} - {res}")

        # 参数更新
        for s in range(0, len(lamada_1k_12)):
            lamada_1k_12[s] = lamada_1k_12[s] + beta * (V_Series00['V11k'][s] - V_Series00['V12k'][s])
            lamada_2k_12[s] = lamada_2k_12[s] + beta * (V_Series00['V21k'][s] - V_Series00['V22k'][s])
            lamada_2k_23[s] = lamada_2k_23[s] + beta * (V_Series00['V22k'][s] - V_Series00['V23k'][s])
            lamada_3k_23[s] = lamada_3k_23[s] + beta * (V_Series00['V32k'][s] - V_Series00['V33k'][s])
            lamada_4k_34[s] = lamada_4k_34[s] + beta * (V_Series00['V43k'][s] - V_Series00['V44k'][s])
            lamada_3k_34[s] = lamada_3k_34[s] + beta * (V_Series00['V33k'][s] - V_Series00['V34k'][s])

        # 反向初值引导
        if k != iterations - 1 and R ==0:
            V_Series00['V43k'] = V_Series00['V44k']
            V_Series00['V33k'] = V_Series00['V34k']
            V_Series00['V22k'] = V_Series00['V23k']
            V_Series00['V32k'] = V_Series00['V33k']
            V_Series00['V21k'] = V_Series00['V22k']
            V_Series00['V11k'] = V_Series00['V12k']
        elif R !=0:
            V_Series00['V43k'] = V_Series00['V44k']
            V_Series00['V33k'] = V_Series00['V34k']
            V_Series00['V22k'] = V_Series00['V23k']
            V_Series00['V32k'] = V_Series00['V33k']
            V_Series00['V21k'] = V_Series00['V22k']
            V_Series00['V11k'] = V_Series00['V12k']

        print(f'\n第{k}代计算完成，耗时: {time.time() - start_time:.2f}秒')

    # ====================== 结果输出与保存（原有逻辑） ======================
    # 根据最优解计算中间状态值
    project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ControlGroup/模型参数表_完整.xlsx')

    # 定义模拟时间步长
    timestep: int = project.timestep
    # 定义控制时间步长
    contimestep: int = project.contimestep
    st_u = []  # 构建输出控制动作
    for i in range(0, len(V_Series00['V11k'])):
        if i * timestep % contimestep == 0:
            tp = [V_Series00['V11k'][i], V_Series00['V22k'][i], V_Series00['V33k'][i], V_Series00['JZZ59'][i]]
            st_u.append(tp)

    # 赋值各工程实体边界条件
    for name,value in vars(BoundaryType).items():
        orgInputUpdates('../data/ControlGroup/input_完整.xlsx', value, project, bgtm, edtm, res_T, intake_T, deltak)

    # 赋值状态空间方程bo类
    (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
     , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix) = orgInputMatrix(project)

    # 根据最优解计算中间状态值
    flow_series, x_matrix, x_uplevel_timelen = calOptimalEquResult(st_u, tp_uplevel, ini_Flow, project
                                                                   , matrix, x_matrix, d_offtake_matrix
                                                                   , refer_traj, matrix_Q, matrix_R)

    # 结果保存
    storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)

    # 末节点结果保存
    storageEndResult(project.seekEntityById('JZZ59', EntityType.GATE), st_u,
                     project.seekEntityById('JZZ59', EntityType.GATE).flowseries[0], project)

    # 输出结果
    writeOutput(project)

    # 获取当前步长下的delta(k)
    deltaK = {}
    for i in range(len(project.calSequence)):  # 循环渠池序列
        canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
        d_gate = canal.downEntity
        # x = x_matrix[i][1]
        deltaK[canal.downEntity.id] = d_gate.level_Upstream[1]-d_gate.level_Upstream[0]
        # if isinstance(x[1,0],np.ndarray):
        #     deltaK[canal.downEntity.id] = x[1, 0][0,0]
        # else:
        #     deltaK[canal.downEntity.id] = x[1,0]

    # 保存当前步长的计算结果
    res,intake = saveOutput(project)

    # 判断res中结果的合理性
    div_reid = []
    target_flow_tp = target_flow.copy()
    # 初期判定
    # for canal in project.canalEntitys:
    #     gate_tp_d = canal.downEntity
    #     gate_tp_u = canal.upEntity
    #     if gate_tp_u.id in target_flow_tp.keys():
    #
    #         if abs(round(gate_tp_u.flowseries[0], 2)- target_flow[gate_tp_u.id]) <= 1 and abs(gate_tp_d.level_Upstream[0]-gate_tp_d.level_Target)<=0.001: #稳态约束
    #             # if gate_tp_u.id not in div_reid:
    #             div_reid.append(gate_tp_u.id)
    #
    #         elif abs(res[gate_tp_u.id]['flow_series'][1] - project.seekEntityById(gate_tp_u.id, EntityType.GATE).flowseries[0])<0.5 and abs(gate_tp_d.level_Upstream[0]-gate_tp_d.level_Target)<=0.001: #控制死区
    #             # value_tp = res[gate_tp_u.id]['flow_series'][1] - project.seekEntityById(gate_tp_u.id, EntityType.GATE).flowseries[0]
    #             target_flow_tp[gate_tp_u.id] = project.seekEntityById(gate_tp_u.id, EntityType.GATE).flowseries[0] #不执行控制动作
    #             div_reid.append(gate_tp_u.id)
    #
    #         elif abs(gate_tp_d.level_Upstream[0]-gate_tp_d.level_Target)<=0.001: # 稳态约束
    #             div_reid.append(gate_tp_u.id)
    # 第二判定
    # for key in target_flow.keys():
    #     gate_tp_re = project.seekEntityById(key, EntityType.GATE)
    #     if abs(res[key]['flow_series'][1] - target_flow[key]) <= 1 and abs(gate_tp_re.level_Upstream[0]-gate_tp_re.level_Target)<=0.01 and key not in div_reid:
    #         # res[key]['flow_series'][1] = target_flow[key]
    #         div_reid.append(key)
        # elif res[key]['flow_series'][1] > target_flow[key] and key not in div_reid:
        #     value_tp = res[key]['flow_series'][1] - project.seekEntityById(key, EntityType.GATE).flowseries[0]
        #     target_flow_tp[key] = project.seekEntityById(key, EntityType.GATE).flowseries[0] + value_tp / 4
        #     # res[key]['flow_series'][1] = target_flow[key]
        #     div_reid.append(key)
        # elif res[key]['flow_series'][1] - project.seekEntityById(key, EntityType.GATE).flowseries[0] < 0 and key not in div_reid:
        #     value_tp = res[key]['flow_series'][1] - project.seekEntityById(key, EntityType.GATE).flowseries[0]
        #     target_flow_tp[key] = project.seekEntityById(key, EntityType.GATE).flowseries[0] + value_tp / 4
        #     div_reid.append(key)


    if len(div_reid) !=0:
        # 重新计算
        resnew, intakenew, deltaKnew, projectnew = recal(bgtm, edtm, V_Series00, res_T, intake_T, deltak, div_reid, target_flow_tp)
        res = resnew
        intake = intakenew
        deltaK = deltaKnew
        project = projectnew

    # 获取下一时刻的目标水位和初始水位的差值
    tar_gate_0 = project.seekEntityById('JZZ57', EntityType.GATE)
    delta_lel_JZZ57 = tar_gate_0.level_Upstream[1] - tar_gate_0.level_Upstream[0]
    tar_gate_1 = project.seekEntityById('JZZ58', EntityType.GATE)
    delta_lel_JZZ58 = tar_gate_1.level_Upstream[1] - tar_gate_1.level_Upstream[0]
    tar_gate_2 = project.seekEntityById('JZZ59', EntityType.GATE)
    delta_lel_JZZ59 = tar_gate_2.level_Upstream[1] - tar_gate_2.level_Upstream[0]

    return res,intake,project,deltaK,target_Type,delta_lel_JZZ57,delta_lel_JZZ58, delta_lel_JZZ59









def recal(bgtm, edtm, V_Series00, res_T, intake_T, deltak, div_reid, target_flow):


    # 根据最优解计算中间状态值
    project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ControlGroup/模型参数表_完整.xlsx')

    # 定义模拟时间步长
    timestep: int = project.timestep
    # 定义控制时间步长
    contimestep: int = project.contimestep
    st_u = []  # 构建输出控制动作
    for i in range(0, len(V_Series00['V11k'])):
        if i * timestep % contimestep == 0:
            tp = [V_Series00['V11k'][i], V_Series00['V22k'][i], V_Series00['V33k'][i], V_Series00['JZZ59'][i]]
            st_u.append(tp)


    # 赋值各工程实体边界条件
    for name, value in vars(BoundaryType).items():
        orgInputUpdates('../data/ControlGroup/input_完整.xlsx', value, project, bgtm, edtm, res_T, intake_T, deltak)

    # 赋值状态空间方程bo类
    (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
     , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix) = orgInputMatrix(project)

    # 更新deltak
    for i in range(0, len(project.gateEntitys)):
        id_re = project.gateEntitys[i].id
        if id_re in div_reid:
            st_u[0][i] = target_flow[id_re] - ini_Flow[i]


    # 根据最优解计算中间状态值
    flow_series_new, x_matrix_new, x_uplevel_timelen_new = calOptimalEquResult(st_u, tp_uplevel, ini_Flow, project
                                                                               , matrix, x_matrix, d_offtake_matrix
                                                                               , refer_traj, matrix_Q, matrix_R)

    # 结果保存
    storageStateEquResult(flow_series_new, x_matrix_new, x_uplevel_timelen_new, project)

    # 末节点结果保存
    storageEndResult(project.seekEntityById('JZZ59', EntityType.GATE), st_u,
                     project.seekEntityById('JZZ59', EntityType.GATE).flowseries[0], project)

    # 输出结果
    writeOutput(project)

    # if project.gateEntitys[0].flowseries[len(project.gateEntitys[0].flowseries)-1]>75:
    #     print('daodaweizhi')

    # 获取当前步长下的delta(k)
    deltaK = {}
    for i in range(len(project.calSequence)):  # 循环渠池序列
        canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
        d_gate = canal.downEntity
        # x = x_matrix[i][1]
        deltaK[canal.downEntity.id] = d_gate.level_Upstream[1] - d_gate.level_Upstream[0]

    # 保存当前步长的计算结果
    res, intake = saveOutput(project)

    return res, intake, deltaK, project

















def CalCalculation_deltak(project: Project, intake, deltaK):
    """
    单一调用替换deltak的方法
    :param bgtm: str 模拟计算开始时间
    :param edtm: str 模拟计算结束时间
    """

    # ====================== 结果输出与保存（原有逻辑） ======================

    # 获取当前步长下的delta(k)
    for i in range(len(project.calSequence)):  # 循环渠池序列
        canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
        del_intake = 0
        for inta in canal.intakeEntitys:
            del_intake+= intake[inta.id][1]-intake[inta.id][0]
        deltaK[canal.downEntity.id] = deltaK[canal.downEntity.id] - canal.T_d/canal.As*del_intake












