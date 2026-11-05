'''
调度/控制方案构建工具模块
'''
from datetime import datetime, timedelta
from typing import List, Dict

import numpy as np
import pandas as pd

from ZhongxianProject_Storage.Bean.CanalEntity import CanalEntity
from ZhongxianProject_Storage.Bean.GateEntity import GateEntity
from ZhongxianProject_Storage.Bean.IntakeEntity import IntakeEntity
from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.Bo.StateEquBo import StateEquBo
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import constructionOfIdStateEqu
from ZhongxianProject_Storage.Util.BoundaryType import BoundaryType
from ZhongxianProject_Storage.Util.EntityType import EntityType


def readParafile(bgtm: str, edtm: str, tmstep: int, constep:int, tarstep:int, path:str):
    '''
    读取模型的固定参数，构建基础方案类并返回
    :param tmstep: 时间步长（分钟）
    :param edtm: 方案结束时间
    :param bgtm: 方案开始时间
    :param constep 控制时间步长
    :param path:     模型参数表路径
    :return:
    '''
    # 实例化基础方案类
    project = Project(
        begtm = bgtm,# 赋值方案开始时间
        edtm = edtm,# 赋值方案结束时间
        timestep = tmstep,# 赋值方案时间不长
        contimestep = constep,
        tartimestep = tarstep,
        time_range = divide_time_range(bgtm, edtm, tmstep),# 赋值方案的时间序列
        timestepsize = int(len(divide_time_range(bgtm, edtm, tmstep))-1),# 赋值方案的时段数（有多少个时段）
        canalEntitys = [],
        gateEntitys = [],
        intakeEntitys = [],
        canalMap = {},
        calSequence = []
    )
    # 读取Excel构建工程实体并赋值基础参数
    # 节制闸参数
    df = pd.read_excel(path,sheet_name='gate_para')
    for i in range(len(df.index)):
        gate = GateEntity(
            id = str(df.iloc[i][0]),
            name = str(df.iloc[i][1]),
            entityType = EntityType.GATE,
            designflow = float(df.iloc[i][2]),
            level_Target = float(df.iloc[i][7]),
            enlargeflow = float(df.iloc[i][3]),
            enlargeopenness = float(df.iloc[i][4].split(',')[0]),
            m = [float(item) for item in df.iloc[i][5].split(',')],
            flowseries=[],
            openingsequence=[],
            formula_coefficients=[],
            level_limit=[],
            level_Upstream=[],
            level_Downstream=[],
            flow_limit=[],
            ini_FlowDelay=[],
            ini_LevelDelay = 0,
            nodeType=str(df.iloc[i][6])
        )
        project.gateEntitys.append(gate) # 添加节制闸实体
    # 分水口参数
    df = pd.read_excel(path,sheet_name='intake_para')
    for i in range(len(df.index)):
        intake = IntakeEntity(
            id = str(df.iloc[i][0]),
            name=str(df.iloc[i][1]),
            entityType=EntityType.INTAKE,
            flow_design=float(df.iloc[i][2]),
            intake_FlowSeries=[],
            ini_intakeDelay = 0
        )
        project.intakeEntitys.append(intake) # 添加分水口实体
    # 渠段参数
    df = pd.read_excel(path,sheet_name='canal_para')
    for i in range(len(df.index)):
        canal = CanalEntity(
            id = str(df.iloc[i][0]),
            name = str(df.iloc[i][1])+'-'+str(df.iloc[i][2]),
            entityType = EntityType.CANAL,
            As=float(df.iloc[i][4]),
            T_d=float(df.iloc[i][5]),
            upEntity=project.seekEntityByName(df.iloc[i][1],EntityType.GATE),
            downEntity=project.seekEntityByName(df.iloc[i][2],EntityType.GATE),
            formula_level=[],
            intakeEntitys=[],
            releaseEntitys=[],
            storageseries=[],
            updisbur_def=float(df.iloc[i][6]),
            dndisbur_def=float(df.iloc[i][7])
        )
        if pd.notna(df.iloc[i][3]):
            for st in df.iloc[i][3].split(','):
                intake: IntakeEntity = project.seekEntityByName(st,EntityType.INTAKE)
                canal.intakeEntitys.append(intake)
        project.canalEntitys.append(canal)
        project.calSequence.append(canal.id)
        project.canalMap[canal.id] = canal
    # 返回基础方案类
    return project







def divide_time_range(starttime: str, endtime: str, timestep: int):
    '''
    根据开始、截止时间划分时段
    :param starttime: 方案开始时间
    :param endtime:   方案结束时间
    :param timestep:  时间不长（分钟）
    :return: times_时间列表
    '''

    # 将时间转换为datetime
    start_datetime = datetime.strptime(starttime, '%Y-%m-%d %H:%M:%S')
    end_datetime = datetime.strptime(endtime, '%Y-%m-%d %H:%M:%S')

    # 将时间步长转换为timedelta对象
    delta_time = timedelta(minutes=timestep)

    # 创建时间范围分割点列表
    times = []
    current = start_datetime
    while current < end_datetime:
        times.append(current.strftime('%Y-%m-%d %H:%M:%S'))
        current+= delta_time
    times.append(end_datetime.strftime('%Y-%m-%d %H:%M:%S'))

    # 返回时间列表
    return times






def readInputfile(path: str,boundaryType: int,project: Project):
    '''
    读取模型的计算边界参数
    :param boundaryType: 边界类型_选择需要读取的边界类型
    :param project: 方案类型_提前用readpara方案组织好方案类
    :param path: 文件路径 文件所在路径
    :return:
    '''
    # 读取Excel文件
    if boundaryType == BoundaryType.gate_UpLevelLimit: # 节制闸闸前水位约束
        df = pd.read_excel(path,sheet_name='gate_levellimit')
        level_dict = limit_read(df)
        for i in level_dict.keys():
            entity = project.seekEntityById(i,EntityType.GATE)
            entity.level_limit = level_dict[i] # 闸前水位约束条件赋值

    elif boundaryType == BoundaryType.gate_FlowLimit: # 节制闸过流能力约束
        df = pd.read_excel(path,sheet_name='gate_flowlimit')
        flow_dict = limit_read(df)
        for i in flow_dict.keys():
            entity = project.seekEntityById(i,EntityType.GATE)
            entity.flow_limit = flow_dict[i] # 节制闸过流流量约束赋值

    elif boundaryType == BoundaryType.intake_flowSeries: # 分水口取水流量序列赋值
        df = pd.read_excel(path,sheet_name='intake_flowSeries')
        intake_dict = series_read(df)
        for i in intake_dict.keys():
            entity = project.seekEntityById(i,EntityType.INTAKE)
            entity.intake_FlowSeries = intake_dict[i] # 分水口取水流量序列赋值

    elif boundaryType == BoundaryType.boundary_Level: # 工程线路水位边界赋值
        df = pd.read_excel(path,sheet_name='boundary_Level')
        level_dict = series_read(df)
        for i in level_dict.keys():
            entity = project.seekEntityById(i,EntityType.GATE)
            entity.level_Upstream = level_dict[i] # 上游水位线路边界赋值

    elif boundaryType == BoundaryType.boundary_IniFlow: # 工程沿线各节制闸初始流量赋值
        df = pd.read_excel(path,sheet_name='boundary_IniFlow')
        for i in range(len(df.index)):
            id = df.iloc[i][0]
            ini_flow = df.iloc[i][2]
            entity = project.seekEntityById(id,EntityType.GATE)
            entity.flowseries.append(ini_flow) # 工程线路沿线各节制闸赋值

    elif boundaryType == BoundaryType.boundary_IniLevel: # 工程沿线各节制闸上、下游初始水位赋值
        df = pd.read_excel(path,sheet_name='boundary_IniLevel')
        for i in range(len(df.index)):
            id = df.iloc[i][0]
            ini_uplevel = df.iloc[i][2]
            ini_downlevel = df.iloc[i][3]
            entity = project.seekEntityById(id,EntityType.GATE)
            if entity.nodeType != 'head':
                entity.level_Upstream.append(ini_uplevel)
            entity.level_Downstream.append(ini_downlevel) # 工程线路沿线各节制闸上、下游初始水位赋值

    elif boundaryType == BoundaryType.boundary_DelayFlow:
        df = pd.read_excel(path,sheet_name='boundary_DelayFlow')
        for i in range(len(df.index)):
            entity = project.seekEntityById(df.iloc[i][0],EntityType.GATE)
            entity.ini_FlowDelay = [float(item) for item in str(df.iloc[i][2]).split(',')] # 输水延迟流量赋值

    elif boundaryType == BoundaryType.boundary_DelayLevel:
        df = pd.read_excel(path,sheet_name='boundary_DelayLevel')
        for i in range(len(df.index)):
            ini_uplevel = df.iloc[i][2]
            entity = project.seekEntityById(df.iloc[i][0],EntityType.GATE)
            entity.ini_LevelDelay = ini_uplevel # 工程线路沿线各节制闸上、下游初始水位赋值
    elif boundaryType == BoundaryType.boundary_DelayIntake:
        df = pd.read_excel(path, sheet_name='boundary_DelayIntake')
        for i in range(len(df.index)):
            ini_intakeflow = df.iloc[i][2]
            entity = project.seekEntityById(df.iloc[i][0],EntityType.INTAKE)
            entity.ini_intakeDelay = ini_intakeflow

    elif boundaryType == BoundaryType.boundary_Flow: # 工程线路下游边界流量
        df = pd.read_excel(path, sheet_name='boundary_Flow')
        flow_dict = series_read(df)
        for i in flow_dict.keys():
            entity = project.seekEntityById(i, EntityType.GATE)
            entity.flowseries = flow_dict[i]  # 下游流量边界赋值




def limit_read(data):
    '''
    读取约束条件数据，并返回列表
    :param project:
    :param entityType:
    :param data: Excel读取数据框架
    :return: 闸前水位约束字典
    '''
    t_id = data.iloc[0][0]
    tp_list: List[List[float]] = list()
    tp_dict: Dict[str,List[List[float]]] = dict()
    for i in range(len(data.index)):  # 循环读取沿线各节制闸闸前水位约束
        if data.iloc[i][0] == t_id:
            # 存储节制闸当前时段的闸前水位约束
            gate_lowerlel = data.iloc[i][2]
            gate_upperlel = data.iloc[i][3]
            tp_list.append([gate_lowerlel, gate_upperlel])
            if i == len(data.index)-1: # 最后一组数据赋值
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



def matrixPara_Org(project: Project):
    '''
    组织矩阵入参
    :param project: 基础方案类
    :return:
    '''
    # 实例化bo类
    equBo: StateEquBo = StateEquBo()

    # 状态空间方程系数矩阵元组构建
    matrix: tuple = constructionOfIdStateEqu(project.calSequence, project.canalMap, project)
    equBo.matrix = matrix

    # 初始状态矩阵构建
    x_matrix = np.zeros((len(project.calSequence), 1))
    # 循环赋值
    for i in range(x_matrix.shape[0]):
        canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
        tpx_matrix = np.zeros((3+int(canal.T_d), 1)) # 构建某一行的初始状态矩阵
        tpx_matrix[0,0] = canal.downEntity.level_Upstream[0] # 初始时刻水位赋值
        tpx_matrix[1,0] = canal.downEntity.level_Upstream[0]-canal.downEntity.ini_LevelDelay #初始时刻水位变化量
        for t in range(int(canal.T_d)+1):
            if t == 0:
                tpx_matrix[t + 2, 0] = canal.upEntity.flowseries[0]-canal.upEntity.ini_FlowDelay[0]
            else:
                tpx_matrix[t + 2, 0] = canal.upEntity.ini_FlowDelay[t]-canal.ini_FlowDelay[t-1]
        x_matrix[i,0] = tpx_matrix # 该行初始状态矩阵赋值

    equBo.x_matrix = x_matrix

    # 分水扰动矩阵构建
    d_offtake_matrix = np.zeros((project.timestepsize, 1))
    for i in range(d_offtake_matrix.shape[0]):
        tpd_matrix = np.zeros((len(project.calSequence),1))
        for j in range(tpd_matrix.shape[0]):
            sum: float = 0
            canal = project.seekEntityById(project.calSequence[j],EntityType.CANAL)
            for k in canal.intakeEntitys:
                sum+= k.intake_FlowSeries[i+1]-k.intake_FlowSeries[i] # 分水口配需水流量要在初始时刻多配上上一时段的需水流量
            tpd_matrix[j,0] = sum #赋值当前渠段的分水扰动值
        d_offtake_matrix[i,0] = tpd_matrix # 赋值当前时间段的分水扰动矩阵
    equBo.d_offtake_matrix = d_offtake_matrix

    # 渠池出流扰动矩阵构建
    d_out_matrix = np.zeros((project.timestepsize, 1))
    tpd_out_matrix = np.zeros((len(project.calSequence), 1))
    for i in range(tpd_out_matrix.shape[0]):
        canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
        tpd_out_matrix[i,0] = canal.downEntity.flowseries[0]-canal.downEntity.ini_FlowDelay[0]
    d_out_matrix[0,0] = tpd_out_matrix # 赋值初始状态的出流扰动
    equBo.d_out_matrix = d_out_matrix

    # 闸前目标水位参考轨迹矩阵构建
    refer_traj = np.zeros((project.timestepsize, 1))
    for i in range(refer_traj.shape[0]):
        tp_refer_traj = np.zeros((len(project.calSequence),1))
        for j in range(refer_traj.shape[0]):
            canal = project.seekEntityById(project.calSequence[j],EntityType.CANAL)
            tp_refer_traj[j,0] = canal.downEntity.level_Target
        refer_traj[i,0] = tp_refer_traj # 赋值第i时段的各渠池目标水位
    equBo.refer_traj = refer_traj

    # 系统状态权重矩阵
    matrix_Q = np.zeros((len(project.calSequence),len(project.calSequence)))
    for i in range(matrix_Q.shape[0]):
        for j in range(matrix_Q.shape[1]):
            if i == j:
                matrix_Q[i,j] = 1 # 正定矩阵
    equBo.matrix_Q = matrix_Q

    # 控制动作权重矩阵
    matrix_R = np.zeros((len(project.calSequence),len(project.calSequence)))
    for i in range(matrix_R.shape[0]):
        for j in range(matrix_R.shape[1]):
            if i == j:
                matrix_R[i,j] = 1
    equBo.matrix_R = matrix_R

    # 水位约束列表
    matrix_con: list[list[list[float]]]= list()
    for t in range(len(project.time_range)):
        tp_con = list() # 当前时刻所有渠段下游水位约束
        for i in range(len(project.calSequence)):
            canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
            tp_con.append(canal.downEntity.level_limit[t])
        matrix_con.append(tp_con) # 将当前时段所有渠段下游水位约束添加至水位约束列表
    equBo.matrix_con = matrix_con

    # 渠池初始时刻上游水位列表
    ini_Level: list[float] = list()
    for i in range((len(project.calSequence))):
        canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
        ini_Level.append(canal.upEntity.level_Downstream[0])
    equBo.uplevel_Ini = ini_Level

    # 工程线路最上游水位列表
    boundaryLevel = project.seekEntityById(project.calSequence[0],EntityType.CANAL).upEntity.level_Upstream
    equBo.boundarylevel = boundaryLevel

    # 沿线各渠池上游节制闸初始流量列表
    ini_Flow: list[float] = list()
    for i in range((len(project.calSequence))):
        canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
        ini_Flow.append(canal.upEntity.flowseries[0])
    equBo.ini_flow = ini_Flow

    return equBo



def modelCalResultOutput(project: Project):
    '''
    输出调控方案的计算结果
    :param project: 基础方案类
    :return:
    '''
    # 输出节制闸计算结果
    # 节制闸过流流量序列
    print('输出节制闸过流流量序列：',end='\n')
    print('时间',end='\t')
    for entity in project.gateEntitys: # 输出节制闸名称
        print(entity.name,end='\t')
    print('\n')
    for time in range(len(project.time_range)-1): # 输出节制闸流量
        print(project.time_range[time],end='\t')
        for entity in project.gateEntitys:
            print(entity.flowseries[time],end='\t')
        print('\n')
    # 节制闸闸前闸后水位
    print('输出节制闸闸前、后水位序列',end='\n')
    print('时间',end='\t')
    for entity in project.gateEntitys: # 输出节制闸名称
        print('{name}闸前水位'.format(name = entity.name) ,end='\t')
        print('{name}闸前水位'.format(name = entity.name) ,end='\t')
    print('\n')
    for time in range(len(project.time_range)):
        print(project.time_range[time], end='\t')
        for entity in project.gateEntitys:
            print(entity.level_Upstream[time], end='\t')
            print(entity.level_Downstream[time], end='\t')
        print('\n')




































