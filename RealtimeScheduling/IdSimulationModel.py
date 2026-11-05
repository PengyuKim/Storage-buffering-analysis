"""
积分时滞模拟模型
"""
from typing import List

import numpy as np

from Bean import Project
from ZhongxianProject_Storage.Util.EntityType import EntityType


def calSimulationResult(st_u: List[List[np.ndarray]], uplevel_Ini: List[float], ini_flow: List[float],
                        project: Project, matrix: List[List[float]],
                        x_matrix: List[List[np.ndarray]], d_offtake_matrix: List[List[np.ndarray]],
                        refer_traj: List[np.ndarray], matrix_Q: np.ndarray, matrix_R: np.ndarray, u_series: List[float]):
    '''
    模拟模型，从外部输入控制动作，返回模拟结果
    :param st_u: 控制动作序列
    :param uplevel_Ini: 工程沿线各渠池上游初始水位状态
    :param ini_flow: 初始流量状态_沿线各渠池上游节制闸
    :param project: 模型计算方案类_用于存储方案基础信息
    :param matrix: 状态空间方程系数矩阵
    :param x_matrix: 初始状态的状态矩阵
    :param d_offtake_matrix: 渠池分水变化量扰动矩阵
    :param refer_traj: 各渠池下游闸前的目标水位
    :param matrix_Q: 状态权重矩阵
    :param matrix_R: 控制输入权重矩阵
    :return: 节制闸过流流量序列，状态矩阵，渠池上游水位状态序列
    '''

    # 定义模拟时间长度
    timelen: int = project.timestepsize

    # 定义模拟时间步长
    timestep: int = project.timestep

    # 定义控制时间步长
    contimestep: int = project.contimestep

    # 定义控制动作维度
    m = len(project.calSequence)  # 控制动作维度

    # 定义目标函数值和不同时段渠池上游水位存储列表
    x_uplevel_timelen = list()
    x_uplevel_timelen.append(uplevel_Ini)  # 添加初始时刻各渠池的上游水位 先t后i
    flow_series = list()  # 节制闸过流流量序列
    flow_series.append(ini_flow)  # 添加初始时刻流量（先t索引后i索引）




    # # 循环时间步长
    for t in range(0, timelen):  # 这个地方可能要改

        # 初始化临时存储渠池上游水位及过流流量的列表
        x_uplevel = [None] * m
        u_flow = [None] * m
        st_flow = [None] * m

        # 开始模拟计算
        for i in range(m - 1, -1, -1):  # 从下游向上游索引
            canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
            # 初始化状态序列
            x = x_matrix[i][t]
            # 重定义控制动作序列
            # 添加类型检查和转换
            if i == 0:
                u = np.array([[u_series[t]]])
            elif not isinstance(u, np.ndarray):
                u = st_u[t][i]
                u = np.array([[u]])
            else:
                u = u.reshape(1, 1)
            # 获取渠池出流变化量
            d_out_tp_matrix = np.zeros((1, 1))
            if i == m - 1:
                d_gate_flow = canal.downEntity.flowseries
                d_out_tp_matrix[0, 0] = d_gate_flow[t + 1] - d_gate_flow[t]  # 注意: 没有最后一个渠池的出流变化量_这部分为边界存在d_offtake里边
            elif i == 0:
                u = np.array([[u_series[t]]])

            else:
                d_out_tp_matrix = st_flow[i + 1]  # 获取下游渠池的入流调节量（决策变量）
            # 实例化扰动矩阵
            a_matrix, b_matrix, d_matrix = matrix[i]
            # 更新扰动矩阵
            d = d_offtake_matrix[i][t + 1] + d_out_tp_matrix[0, 0]  # 将渠池的出流变化量和分水变化量求和
            d = np.array(d).reshape(1, 1)

            x_plus = a_matrix @ x + b_matrix @ u + d_matrix @ d
            # 赋值
            x_matrix[i].append(x_plus.copy())
            # 更新渠池出流扰动矩阵和控制动作矩阵
            # 根据t+1时段的渠池的下游水位推求其上游水位状态
            # 根据t+1时段的渠池上游流量调整至推求其过流流量
            u_tp_flow = u + flow_series[t][i]
            u_flow[i] = u_tp_flow  # 用值
            x_uplevel[i] = canal.get_UpLevel(u_tp_flow, x_plus[0, 0])  # 赋值t+1时刻的渠池上游水位（用值）
            st_flow[i] = u  # 赋值控制动作

        # 添加渠池上游水位状态
        x_uplevel_timelen.append(x_uplevel.copy())
        flow_series.append(u_flow.copy())

    # 返回模拟结果
    return flow_series, x_matrix, x_uplevel_timelen

