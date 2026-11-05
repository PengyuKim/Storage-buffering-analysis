"""
2026-01-09
Jin Pengyu
"""
import sys
from typing import List, Dict

import numpy as np
import pandas as pd
from multiprocessing import Pool, Manager, Process
import time

from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control00 import Control_00
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control01D import Control_01D
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control02D import Control_02D
from ZhongxianProject_Storage.RealtimeScheduling.ADMM_control03D import Control_03D
from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import orgInputMatrix, storageStateEquResult, \
    writeOutput, calOptimalEquResult, storageEndResult
from ZhongxianProject_Storage.Util.BoundaryType import BoundaryType
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.ProjectUtil import readParafile, readInputfile

sys.setrecursionlimit(10000)


# ====================== 封装并行执行的控制器函数 ======================
def run_control_00(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, k):
    """封装0号控制器的调用逻辑"""
    try:
        for i in range(0, 2):
            Control_00(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, i, k)
        return f"Control_00 执行完成 (k={k})"
    except Exception as e:
        return f"Control_00 执行出错 (k={k}): {str(e)}"


def run_control_01D(bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, k):
    """封装1号控制器的调用逻辑"""
    try:
        for i in range(0, 3):
            Control_01D(bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, i, k)
        return f"Control_01D 执行完成 (k={k})"
    except Exception as e:
        return f"Control_01D 执行出错 (k={k}): {str(e)}"


def run_control_02D(bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, k):
    """封装2号控制器的调用逻辑"""
    try:
        for i in range(0, 3):
            Control_02D(bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, i, k)
        return f"Control_02D 执行完成 (k={k})"
    except Exception as e:
        return f"Control_02D 执行出错 (k={k}): {str(e)}"


def run_control_03D(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, k):
    """封装3号控制器的调用逻辑"""
    try:
        for i in range(0, 1):
            Control_03D(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, i, k)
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


# ====================== 主执行逻辑 ======================
if __name__ == '__main__':  # 多进程必须加这个保护
    # 读取时间
    bgtm: str = '2024-12-24 00:00:00'
    edtm: str = '2024-12-24 08:00:00'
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
    # rou = 0.000005
    # V22k = []
    # V11kplus = []
    # V21k = []
    # V12k = []

    # 使用Manager创建进程间共享的字典（关键！普通字典无法跨进程共享）
    manager = Manager()
    V_Series00 = manager.dict()

    # 新共享
    # 组织外部输入的闸门过流流量边界
    df = pd.read_excel('../data/ADMM_C1/input_完整.xlsx', 'boundary_Flowseries')
    dict_tp00 = series_read(df)

    # 处理dict，改为流量调控值形式
    dict_res: Dict[str, List[float]] = dict()  # 处理结果
    for i in dict_tp00.keys():
        re = list()
        for t in range(1, len(dict_tp00[i])):
            re.append(dict_tp00[i][t] - dict_tp00[i][t - 1])
        dict_res[i] = re
    #00
    lamada_1k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
    lamada_2k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
    V_Series00['V22k'] = dict_res['JZZ57']
    V_Series00['V11k'] = dict_res['JZZ56']  # V11kplus
    V_Series00['V21k'] = dict_res['JZZ57']
    V_Series00['V12k'] = dict_res['JZZ56']
    #01
    lamada_2k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
    lamada_3k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
    V_Series00['V23k'] = dict_res['JZZ57']  # v23K
    V_Series00['V33k'] = dict_res['JZZ58']
    V_Series00['V32k'] = dict_res['JZZ58']
    #02
    lamada_4k_34.extend([0 for _ in range(len(dict_res['JZZ57']))])
    V_Series00['JZZ59'] = dict_res['JZZ59']  # 下游流量边界
    V_Series00['V43k'] = dict_res['JZZ59']
    V_Series00['V34k'] = dict_res['JZZ58']
    V_Series00['V44k'] = dict_res['JZZ59']
    # 03
    lamada_3k_34.extend([0 for _ in range(len(dict_res['JZZ58']))])

    # iter_re = []
    # tar_id = [['V21k', 'V22k'], ['V23k', 'V22k'], ['V11k', 'V12k'], ['V33k', 'V32k'], ['V34k', 'V33k'],
    #           ['V44k', 'V43k']]

    #存储与目标水位偏差
    # lel_de = []

    for k in range(0, iterations):
        start_time = time.time()

        # ====================== 并行执行控制器（核心改造部分） ======================
        # 创建进程池（建议进程数=CPU核心数，避免过度调度）
        pool = Pool(processes=4)  # 4个控制器对应4个进程

        # 提交并行任务
        task_00 = pool.apply_async(run_control_00,
                                   args=(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, k))
        task_01D = pool.apply_async(run_control_01D, args=(
        bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, k))
        task_02D = pool.apply_async(run_control_02D, args=(
        bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, k))
        task_03D = pool.apply_async(run_control_03D, args=(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, k))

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

        # ====================== 原有逻辑（无需修改） ======================
        # 统计匹配情况
        # iter_re_tp = dict()
        # for i in range(0, len(tar_id)):
        #     arr_V21k = np.array(V_Series00[tar_id[i][0]])
        #     arr_V22k = np.array(V_Series00[tar_id[i][1]])
        #     abs_dif_V21_V22 = np.abs(arr_V21k - arr_V22k)
        #     # 存储
        #     iter_re_tp[tar_id[i][0] + '-' + tar_id[i][1]] = abs_dif_V21_V22
        # iter_re.append(iter_re_tp)

        # ====================== 结果输出与保存 ======================
        # # 根据最优解计算中间状态值
        # project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ADMM_C2/模型参数表_完整.xlsx')
        #
        # # 定义模拟时间步长
        # timestep: int = project.timestep
        # # 定义控制时间步长
        # contimestep: int = project.contimestep
        # st_u = []  # 构建输出控制动作
        # for i in range(0, len(V_Series00['V11k'])):
        #     if i * timestep % contimestep == 0:
        #         tp = [V_Series00['V11k'][i], V_Series00['V22k'][i], V_Series00['V33k'][i], V_Series00['JZZ59'][i]]
        #         st_u.append(tp)
        #
        # # 赋值各工程实体边界条件
        # for name, value in vars(BoundaryType).items():
        #     readInputfile('../data/ADMM_C2/input_完整.xlsx', value, project)
        #
        # # 赋值状态空间方程bo类
        # (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
        #  , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix) = orgInputMatrix(project)
        #
        # # 根据最优解计算中间状态值
        # flow_series, x_matrix, x_uplevel_timelen = calOptimalEquResult(st_u, tp_uplevel, ini_Flow, project
        #                                                                , matrix, x_matrix, d_offtake_matrix
        #                                                                , refer_traj, matrix_Q, matrix_R)

        # 结果保存
        # re_lel_tp = storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)
        # lel_de.append(re_lel_tp.copy())

        # ====================== 结果输出与保存 ======================


        # 参数更新
        for s in range(0, len(lamada_1k_12)):
            lamada_1k_12[s] = lamada_1k_12[s] + beta * (V_Series00['V11k'][s] - V_Series00['V12k'][s])
            lamada_2k_12[s] = lamada_2k_12[s] + beta * (V_Series00['V21k'][s] - V_Series00['V22k'][s])
            lamada_2k_23[s] = lamada_2k_23[s] + beta * (V_Series00['V22k'][s] - V_Series00['V23k'][s])
            lamada_3k_23[s] = lamada_3k_23[s] + beta * (V_Series00['V32k'][s] - V_Series00['V33k'][s])
            lamada_4k_34[s] = lamada_4k_34[s] + beta * (V_Series00['V43k'][s] - V_Series00['V44k'][s])
            lamada_3k_34[s] = lamada_3k_34[s] + beta * (V_Series00['V33k'][s] - V_Series00['V34k'][s])

        # 反向初值引导
        # if k != iterations - 1:
        V_Series00['V43k'] = V_Series00['V44k']
        V_Series00['V33k'] = V_Series00['V34k']
        V_Series00['V22k'] = V_Series00['V23k']
        V_Series00['V32k'] = V_Series00['V33k']
        V_Series00['V21k'] = V_Series00['V22k']
        V_Series00['V11k'] = V_Series00['V12k']

        print(f'\n第{k}代计算完成，耗时: {time.time() - start_time:.2f}秒')

    # ====================== 结果输出与保存（原有逻辑） ======================
    # 根据最优解计算中间状态值
    project = readParafile(bgtm, edtm, 5, 15, 15, '../data/ADMM_C1/模型参数表_完整.xlsx')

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
        readInputfile('../data/ADMM_C1/input_完整.xlsx', value, project)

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

    # 输出迭代结果
    # for list_index, dict_item in enumerate(iter_re):
    #     print(f"===== 列表序号：{list_index} =====")
    #     for dict_key, dict_value in sorted(dict_item.items()):
    #         print(f"  字典索引 {dict_key} 对应的内容：", end='\t')
    #         for i in range(0, len(dict_value)):
    #             print(dict_value[i], end='\t')
    #         print(end='\n')
    #
    # # 输出目标水位偏差值
    # for i in range(0, len(lel_de)):
    #     print(f"===== 迭代次数:第{i}代 =====", end='\t')
    #     for j in range(0, len(lel_de[i])):
    #         print(lel_de[i][j], end='\t')
    #     print(end='\n')


























# # 读取时间
# bgtm: str = '2024-12-24 00:00:00'
# edtm: str = '2024-12-24 08:00:00'
# iterations: int = 5
# # 参数初始化
# lamada_1k_12 = []
# lamada_2k_12 = []
# lamada_2k_23 = []
# lamada_3k_23 = []
# lamada_3k_34 = []
# lamada_4k_34 = []
# beta = 0.0000001
# rou = 0.0000001
# V22k = []
# V11kplus = []
# V21k = []
# V12k = []
# V_Series00 = dict()
# iter_re = []
# tar_id = [['V21k','V22k'], ['V23k','V22k'], ['V11k','V12k'], ['V33k','V32k'], ['V34k','V33k'], ['V44k','V43k']]
#
# # 组织外部输入的闸门过流流量边界
# df = pd.read_excel('../data/ADMM_C1/input_完整.xlsx', 'boundary_Flowseries')
# dict_tp00 = series_read(df)
#
# # 处理dict，改为流量调控值形式
# dict_res: Dict[str, List[float]] = dict()  # 处理结果
# for i in dict_tp00.keys():
#     re = list()
#     for t in range(1, len(dict_tp00[i])):
#         re.append(dict_tp00[i][t] - dict_tp00[i][t - 1])
#     dict_res[i] = re
#
# # 00
# lamada_1k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
# lamada_2k_12.extend([0 for _ in range(len(dict_res['JZZ56']))])
# V_Series00['V22k'] = dict_res['JZZ57']
# V_Series00['V11k'] = dict_res['JZZ56']  # V11kplus
# V_Series00['V21k'] = dict_res['JZZ57']
# V_Series00['V12k'] = dict_res['JZZ56']
# #01
# lamada_2k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
# lamada_3k_23.extend([0 for _ in range(len(dict_res['JZZ56']))])
# V_Series00['V23k'] = dict_res['JZZ57']  # v23K
# V_Series00['V33k'] = dict_res['JZZ58']
# V_Series00['V32k'] = dict_res['JZZ58']
# #02
# lamada_4k_34.extend([0 for _ in range(len(dict_res['JZZ57']))])
# V_Series00['JZZ59'] = dict_res['JZZ59']  # 下游流量边界
# V_Series00['V43k'] = dict_res['JZZ59']
# V_Series00['V34k'] = dict_res['JZZ58']
# V_Series00['V44k'] = dict_res['JZZ59']
# # 03
# lamada_3k_34.extend([0 for _ in range(len(dict_res['JZZ58']))])
#
# for k in range(0, iterations):
#
#     #*******************************************************0号控制器方案及输入bo类构建****************************************************************/
#
#     # 调用优化0号控制器
#     for i in range(0, 2):
#         # 顺序优化从上游节点至下游节点
#         # Control_00D(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, V_Series00, i, k)
#         Control_00(bgtm, edtm, lamada_1k_12, lamada_2k_12, beta, rou, V_Series00, i, k)
#
#     #*******************************************************1号控制器方案及输入bo类构建****************************************************************/
#
#     # 调用优化1号控制器
#     for i in range(0, 3):
#         # 顺序优化从上游节点至下游节点
#         Control_01D(bgtm, edtm, lamada_1k_12, lamada_2k_12, lamada_2k_23, lamada_3k_23, beta, rou, V_Series00, i, k)
#
#     #*******************************************************2号控制器方案及输入bo类构建****************************************************************/
#
#     # 调用优化2号控制器
#     for i in range(0, 3):
#         # 顺序优化从上游节点至下游节点
#         Control_02D(bgtm, edtm, V_Series00, lamada_2k_23, lamada_3k_23, lamada_4k_34, lamada_3k_34, beta, rou, i, k)
#
#     # 调用优化3号控制器
#     for i in range(0,1):
#         # 顺序优化从上游节点至下游节点
#         Control_03D(bgtm, edtm, V_Series00, lamada_3k_34, beta, rou, i, k)
#
#
#     # 统计匹配情况
#     iter_re_tp = dict()
#     for i in range(0, len(tar_id)):
#         arr_V21k = np.array(V_Series00[tar_id[i][0]])
#         arr_V22k = np.array(V_Series00[tar_id[i][1]])
#         abs_dif_V21_V22 = np.abs(arr_V21k-arr_V22k)
#         # 存储
#         iter_re_tp[tar_id[i][0]+'-'+tar_id[i][1]] = abs_dif_V21_V22
#     iter_re.append(iter_re_tp)
#
#     # ******************************************************D-ADMM控制器调用逻辑及参数更新**************************************************************/
#     for s in range(0, len(lamada_1k_12)):
#         lamada_1k_12[s] = lamada_1k_12[s] + beta * (V_Series00['V11k'][s] - V_Series00['V12k'][s])
#         lamada_2k_12[s] = lamada_2k_12[s] + beta * (V_Series00['V21k'][s] - V_Series00['V22k'][s])
#         lamada_2k_23[s] = lamada_2k_23[s] + beta * (V_Series00['V22k'][s] - V_Series00['V23k'][s])
#         lamada_3k_23[s] = lamada_3k_23[s] + beta * (V_Series00['V32k'][s] - V_Series00['V33k'][s])
#         lamada_4k_34[s] = lamada_4k_34[s] + beta * (V_Series00['V43k'][s] - V_Series00['V44k'][s])
#         lamada_3k_34[s] = lamada_3k_34[s] + beta * (V_Series00['V33k'][s] - V_Series00['V34k'][s])
#
#     # 反向初值引导
#     # if k != iterations-1:
#     V_Series00['V43k'] = V_Series00['V44k']
#     V_Series00['V33k'] = V_Series00['V34k']
#     V_Series00['V22k'] = V_Series00['V23k']
#     V_Series00['V32k'] = V_Series00['V33k']
#     V_Series00['V21k'] = V_Series00['V22k']
#     V_Series00['V11k'] = V_Series00['V12k']
#
#     print('\n'+f'第{k}代计算过程')
#
# #************************************************************结果输出与保存***********************************************************************/
#
# # 根据最优解计算中间状态值
# # 构建基础方案类
# project = readParafile(bgtm,edtm,5,15,15,'../data/ADMM_C1/模型参数表_完整.xlsx')
#
# # 定义模拟时间步长
# timestep: int = project.timestep
# # 定义控制时间步长
# contimestep: int = project.contimestep
# st_u = [] # 构建输出控制动作
# Thres_hold = 0.5 # 添加控制死区
# for i in range(0, len(V_Series00['V11k'])):
#     if i * timestep % contimestep == 0:
#         tp = []
#         # tp.append(V_Series00['JZZ55'][i])
#         # if abs(V_Series00['V11k'][i]) <= Thres_hold:
#         #     V_Series00['V11k'][i] = 0
#         # if abs(V_Series00['V22k'][i]) <= Thres_hold:
#         #     V_Series00['V22k'][i] = 0
#         # if abs(V_Series00['V33k'][i]) <= Thres_hold:
#         #     V_Series00['V33k'][i] = 0
#         tp.append(V_Series00['V11k'][i])
#         tp.append(V_Series00['V22k'][i])
#         tp.append(V_Series00['V33k'][i])
#         tp.append(V_Series00['JZZ59'][i])
#         st_u.append(tp)
#
# # 赋值各工程实体边界条件
# for name,value in vars(BoundaryType).items():
#     readInputfile('../data/ADMM_C1/input_完整.xlsx', value, project)
#
# # 赋值状态空间方程bo类
# (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
#  , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix) = orgInputMatrix(project)
#
# # 根据最优解计算中间状态值
# flow_series, x_matrix, x_uplevel_timelen = calOptimalEquResult(st_u,tp_uplevel,ini_Flow,project
#                                                                , matrix, x_matrix, d_offtake_matrix
#                                                                , refer_traj, matrix_Q, matrix_R)
#
# # 结果保存
# storageStateEquResult(flow_series, x_matrix, x_uplevel_timelen, project)
#
# #末节点结果保存
# # 结果保存
# storageEndResult(project.seekEntityById('JZZ59', EntityType.GATE), st_u, project.seekEntityById('JZZ59', EntityType.GATE).flowseries[0], project)
#
# # 输出结果
# writeOutput(project)
#
# # 输出迭代结果
# for list_index, dict_item in enumerate(iter_re):
#     print(f"===== 列表序号：{list_index} =====")
#     # 2. 遍历字典的索引和对应列表（按索引0-4排序）
#     # sorted确保字典按索引0-4顺序输出
#     for dict_key, dict_value in sorted(dict_item.items()):
#         # 输出字典索引+格式化后的数组（换行）
#         print(f"  字典索引 {dict_key} 对应的内容：", end='\t')
#         # 输出
#         for i in range(0, len(dict_value)):
#             print(dict_value[i], end='\t')
#         print(end='\n')









