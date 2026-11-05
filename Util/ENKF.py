"""
@author Jin Pengyu
2026-02-03
"""
from datetime import datetime, timedelta
from typing import List, Dict

import numpy as np
import pandas as pd
from openpyxl.reader.excel import load_workbook
from pandas import DataFrame

from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import orgInputMatrix, storageStateEquResult, \
    calOptimalEquResult, storageEndResult
from ZhongxianProject_Storage.Util.BoundaryType import BoundaryType
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile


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



def rewrite_list(re_listpre, tar_ids: List[str], res, project, filepath):
    """
    覆写delay_flow
    Returns
    -------

    """
    re_list = []
    # if not trigger:
    #     for key in res.keys():
    #         res[key]['flow_series'][0] = res[key]['flow_series'][1]

    for id in tar_ids:
        entity = project.seekEntityById(id,EntityType.GATE)
        if entity.id in re_listpre:
            tp_delay = re_listpre[entity.id].copy()
        else:
            tp_delay = entity.ini_FlowDelay.copy()
        tp_delay = tp_delay[:-1]
        # 将列表的每个值转换为字符串并使用逗号连接
        result = ','.join(str(x) for x in tp_delay)
        result = str(res[entity.id]['flow_series'][0]) + ',' + result
        tp_list = [entity.id, entity.name, result]
        re_list.append(tp_list)
        # 生成返回值
        if len(tar_ids) == 4:
            tp_delay.insert(0, res[entity.id]['flow_series'][0])
            re_listpre[entity.id] = tp_delay.copy()
    # 把列表写入到固定的路径
    headers = ['节制闸编号', '节制闸名称', '过流流量/(m³/s)']
    # 写入结果
    df_w = pd.DataFrame(re_list, columns=headers)
    # 写入Excel
    write_Excel(df_w, filepath, 'boundary_DelayFlow')


def writeOutput(project: Project, up_level_id, down_level_id, flowseries_id):
    '''
    将模型输出打印到控制台上
    :param project: 模型控制方案类
    '''
    # 输出时间序列
    print('名称', end='\t')
    for step in project.time_range:
        print(step, end='\t') # 输出时间序列
    print(end='\n') # 换行
    # 输出节制闸的水位流量过程
    for gate in project.gateEntitys:
        up_level = up_level_id[gate.id]
        down_level = down_level_id[gate.id]
        print(gate.name, end='\n')
        # 输出上游水位
        print('上游水位', end='\t')
        for lel in up_level:
            print(lel, end='\t')
        print(end='\n') # 换行
        # 输出下游水位
        print('下游水位', end='\t')
        for lel in down_level:
            print(lel, end='\t')
        print(end='\n')  # 换行
        # 输出过闸流量
        print('过闸流量', end='\t')
        for flow in flowseries_id[gate.id]:
            if isinstance(flow, np.ndarray):
                print(flow[0][0], end='\t')
            else:
                print(flow, end='\t')
        print(end='\n')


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



# -------------------------- 1. EnKF初始化函数（MPC启动时执行1次） --------------------------
def enkf_init(initial_y):
    """
    初始化EnKF分析集合（无约束，纯随机扰动）
    :param initial_y: 第一个实测水位值（y(0)）
    :return: 初始化分析集合Xa（N维数组）、初始滤波水位x_hat
    """
    # 初始集合：在实测值附近加微小高斯扰动（保证样本多样性）
    epsilon = np.random.normal(0, 1e-7, N)  # 扰动远小于水波噪声，不影响精度
    Xa = initial_y + epsilon
    x_hat = np.mean(Xa)  # 初始滤波水位（集合均值）
    return Xa, x_hat

# -------------------------- 2. 你的串联明渠积分时滞模型（替换为你的代码） --------------------------
def integral_delay_model(bgtm, edtm, V_Series00, res_T, intake_T, deltak, target_id_re):
    """
    你的积分时滞模型（输入闸门开度，输出水位预测值）
    【务必替换为你已开发的模型逻辑】
    :return: 模型预测的水位值（标量）
    """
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
    # for i in range(0, len(project.gateEntitys)):
    #     id_re = project.gateEntitys[i].id
    #     if id_re in div_reid:
    #         st_u[0][i] = target_flow[id_re] - ini_Flow[i]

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
    # writeOutput(project)
    # 获取当前步长下的delta(k)
    deltaK = {}
    for i in range(len(project.calSequence)):  # 循环渠池序列
        canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
        d_gate = canal.downEntity
        # x = x_matrix[i][1]
        deltaK[canal.downEntity.id] = d_gate.level_Upstream[1] - d_gate.level_Upstream[0]

    # 保存当前步长的计算结果
    res, intake = saveOutput(project)

    #获取下一时刻的目标水位和初始水位的差值
    tar_gate = project.seekEntityById(target_id_re, EntityType.GATE)
    delta_lel = tar_gate.level_Upstream[1]-tar_gate.level_Upstream[0]

    return delta_lel, res, intake, deltaK, project




def traditional_enkf_filter(Xa_prev, yk, model_h, N, Qw, Rv, is_stable_flag, history_hat):
    """
    纯传统EnKF单步滤波（MPC每一步调用，无守恒度约束）
    :param Xa_prev: 上一时刻分析集合（N维数组，EnKF内部维护）
    :param yk: 当前带水波的实测水位（标量）
    :return: 当前滤波后真实水位x_hat、当前分析集合Xa（供下一步使用）
    """
    # ========== 步骤1：集合预测（纯模型驱动，无约束） ==========
    # 1.1 生成过程噪声（N维，零均值高斯分布）
    w = np.random.normal(0, Qw, N)
    # 1.2 你的积分时滞模型输出（单值，所有样本共用）
    # model_h = integral_delay_model(uk)
    # 1.3 对每个样本执行预测（纯模型+过程噪声）
    Xf = np.zeros(N)  # 预测集合初始化
    for i in range(N):
        # 经典预测公式：历史样本 + 模型输出 + 过程噪声
        Xf[i] = Xa_prev[i] + model_h + w[i]

    # ========== 步骤2：计算经典卡尔曼增益（无自适应，纯集合离散度驱动） ==========
    # 2.1 计算预测集合的均值和距平矩阵（替代协方差）
    xf_mean = np.mean(Xf)  # 预测集合均值
    Xf_prime = Xf - xf_mean  # 距平矩阵（N维，表征集合离散度）
    # 2.2 计算经典EnKF增益（一维场景简化为标量，无矩阵运算）
    # 增益公式：集合离散度 / (集合离散度 + 观测噪声方差)
    # K = (Xf_prime @ Xf_prime.T) / (N - 1 + Rv)
    # 改3：修正集合协方差计算（无偏估计）
    Pf = (Xf_prime @ Xf_prime.T) / (N - 1)
    # 改4：经典EnKF增益公式（一维核心）
    K = Pf / (Pf + Rv)
    # ================== 关键：平稳时强制减小增益 ==================
    if is_stable_flag:
        K = K * 0.005  # 减小20倍！实测几乎不影响滤波 → 自动拉平

    # ========== 步骤3：集合更新（纯实测同化，无约束） ==========
    residual = yk - xf_mean  # 观测残差（实测值 - 预测均值）
    Xa = Xf + K * residual  # 所有样本统一修正（经典更新公式）

    # ========== 步骤4：输出滤波后水位（分析集合均值） ==========
    x_hat = np.mean(Xa)

    # 轻微平滑
    history_hat.append(x_hat)
    if len(history_hat) > 2:
        history_hat.pop(0)
    x_hat_smooth = np.mean(history_hat)

    return x_hat_smooth, Xa

def is_stable(history, stable_thresh=0.005):
    """
    判断最近水位是否平稳（波动很小）
    history: 最近10步实测水位
    stable_thresh: 平稳判断阈值（越小越严格）
    """
    if len(history) < 10:
        return False
    recent = history[-10:]
    return max(recent) - min(recent) < stable_thresh



# -------------------------- 传统EnKF基础配置（全程复用） --------------------------
N = 30  # 集合样本数（固定）
Qw = 0.0000013 # 过程噪声方差（固定小值）
Rv = 0.00000000012  # 观测噪声方差（替换为你实测标定的值）


if __name__ == '__main__':
    """
    MPC控制循环+传统EnKF滤波（模拟你的控制验证流程）
    可直接替换为你的MPC实际代码，仅需调用traditional_enkf_filter函数
    """
    # -------------------------- 1. 初始化（MPC启动时执行） --------------------------
    # 模拟第一个实测水位（替换为你的工程实测值）
    initial_y = 65.64  # 初始实测水位（带微小噪声）
    # EnKF初始化
    Xa_prev, x_hat_prev = enkf_init(initial_y)

    target_id_re = 'JZZ57'

    # 定义初始时间
    start_time = datetime(2024, 9, 21, 0, 0, 0)
    # 定义结束时间
    end_time = datetime(2024, 9, 21, 8, 0, 0)
    # 定义结束时间计数
    end_time_count = datetime(2024, 9, 21, 8, 0, 0)
    # 定义每次循环增加的时间间隔，这里设置为 1 小时
    time_increment = timedelta(minutes=5)
    # 计数器
    counter = 0
    d_counter = 0
    res_b = None
    intake_b = None
    deltak_b = None
    # 存储结果
    project_b = None
    uplevel = {}
    downlevel = {}
    flowseries = {}
    V_Series:Dict[str, List[float]] = {}
    # id
    Controal_id = ['JZZ56', 'JZZ57', 'JZZ58', 'JZZ59']
    # 暂存
    delay_re = dict()  # 存储的是延迟流量，初始为空
    # 在主循环之前初始化实测历史
    yk_history = []
    history_hat = []

    # 组织外部输入的闸门过流流量边界
    df = pd.read_excel('../data/Enkf/测试.xlsx', '控制动作')
    dict_tp00 = series_read(df)
    # 处理dict，改为流量调控值形式
    dict_res: Dict[str, List[float]] = dict()  # 处理结果
    for i in dict_tp00.keys():
        re = list()
        for t in range(1, len(dict_tp00[i])):
            re.append(dict_tp00[i][t] - dict_tp00[i][t - 1])
        dict_res[i] = re
    # 获取真实水位
    df_h = pd.read_excel('../data/Enkf/测试.xlsx', sheet_name='水位')
    level_real = []
    for i in range(0, len(df_h)):
        level_real.append(df_h.iloc[i][1])

    # -------------------------- 2. MPC+EnKF实时循环 --------------------------
    current_time = start_time
    while current_time < end_time:
        # 在这里可以进行你需要的操作，例如打印当前时间
        formatted_time_start = current_time.strftime('%Y-%m-%d %H:%M:%S')
        formatted_time_end = end_time_count.strftime('%Y-%m-%d %H:%M:%S')
        print(formatted_time_start)
        # 赋值Vseries
        V_Series['JZZ59'] = dict_res['JZZ59']
        V_Series['V33k'] = dict_res['JZZ58']
        V_Series['V22k'] = dict_res['JZZ57']
        V_Series['V11k'] = dict_res['JZZ56']
        # 只替换第一个控制动作
        V_Series['JZZ59'][0] = dict_res['JZZ59'][counter]
        V_Series['V33k'][0] = dict_res['JZZ58'][counter]
        V_Series['V22k'][0] = dict_res['JZZ57'][counter]
        V_Series['V11k'][0] = dict_res['JZZ56'][counter]
        # 2.1 模拟工程实测数据（替换为你的实际实测值）
        # 模拟下时刻的渠池下游水位变化值（控制断面-积分时滞）
        model_h, res, intake, deltak, project = integral_delay_model(formatted_time_start, formatted_time_end, V_Series, res_b, intake_b, deltak_b, target_id_re)

        # 带水波噪声的实测水位：真实值+高斯噪声（模拟水波）获取下一时刻的真实水位
        yk = level_real[counter+1]
        yk_history.append(yk)

        # 判断是否平稳
        stable_flag = is_stable(yk_history, stable_thresh=0.008)

        # 2.2 调用传统EnKF滤波（核心：获取去噪后的真实水位）
        # x_hat, Xa = traditional_enkf_filter(Xa_prev, yk, model_h, N, Qw, Rv) # 滤波后的水位+水位集合
        x_hat, Xa = traditional_enkf_filter(Xa_prev, yk, model_h, N, Qw, Rv,stable_flag, history_hat)  # 滤波后的水位+水位集合

        # 2.3 MPC控制计算（替换为你的MPC代码）
        # 覆写各个控制器的boundary_DelayFlow
        rewrite_list(delay_re, Controal_id, res, project, '../data/ControlGroup/input_完整.xlsx')


        # 更新初始水位
        gate = project.seekEntityById(target_id_re, EntityType.GATE)
        res[gate.id]['up_level'][1] = x_hat # 保证两个值一样
        res[gate.id]['up_level'][0] = x_hat  # 理论上来讲应该不一样才对

        # 2.4 存储结果
        for key in res.keys():
            if counter == 0:
                uplevel[key] = [res[key]['up_level'][0], res[key]['up_level'][1]]
                downlevel[key] = [res[key]['down_level'][0], res[key]['down_level'][1]]
                flowseries[key] = [res[key]['flow_series'][0], res[key]['flow_series'][1]]
            else:
                uplevel[key].append(res[key]['up_level'][1])
                downlevel[key].append(res[key]['down_level'][1])
                flowseries[key].append(res[key]['flow_series'][1])

        # 2.5 迭代更新（供下一步使用）
        Xa_prev = Xa
        res_b = res
        intake_b = intake
        deltak_b = deltak
        project_b = project

        # 增加时间间隔
        current_time += time_increment
        end_time_count += time_increment
        counter+= 1

    # 输出结果
    writeOutput(project_b, uplevel, downlevel, flowseries)

