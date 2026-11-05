'''
    积分时滞（ID）模型的状态空间方程计算及求解
'''
from typing import List, Dict

import cvxpy as cp
import numpy as np
from numpy import ndarray

from Bean.GateEntity import GateEntity
from ZhongxianProject_Storage.Bean import Project
from ZhongxianProject_Storage.Bean.CanalEntity import CanalEntity
from ZhongxianProject_Storage.Util.EntityType import EntityType
from scipy.sparse import block_diag

def get_integers_between_floats(num1, num2):
    # 检查输入是否为有效的数字
    if not (isinstance(num1, (int, float)) and isinstance(num2, (int, float))):
        raise ValueError("输入必须是整数或小数")
    # 对两个数进行排序
    start, end = sorted([num1, num2])
    # 找出位于两个数之间的最小整数
    start_int = int(start) + (1 if start > int(start) else 0)
    # 找出位于两个数之间的最大整数，不包含最后一个输入的数
    end_int = int(end) - (1 if end == int(end) else 0)
    # 生成位于两个数之间的整数列表
    return [i for i in range(start_int, end_int+1) if start_int <= i <= end_int]






def constructionOfIdStateEqu(sequence: List[str], entitys: Dict[str,CanalEntity], project: Project):
    '''
    积分时滞模型_串联渠池的空间状态方程构建及求解
    :param project: 模型计算方案类--存储方案基本信息
    :param sequence: 渠池计算顺序标识
    :param entitys: 渠池计算实体存储字典
    :return: 状态空间方程系数矩阵 A_状态矩阵 B_控制矩阵 D_扰动矩阵
    '''

    # 构建字典存储不同渠段的系数矩阵
    matrixs = list()

    # 循环构建不同渠段的系数矩阵并存储
    i = 0
    for str in sequence:
        # 实例化当前渠池实体
        canalentity: CanalEntity = entitys[str]
        # 构建单个渠池的空间状态方程
        size: int = 3+int(canalentity.T_d/project.timestep)
        # 系统状态矩阵构建
        matrix_A = np.zeros((size,size))
        # 二重循环赋值系统状态矩阵
        for i_1 in range(0,size):
            for i_2 in range(0,size):
                if i_1 == 0: # 第k+1时段的水位值计算公式
                    if i_2 == 0:
                        matrix_A[i_1, i_2] = 1
                    elif i_2 == 1:
                        matrix_A[i_1, i_2] = 1
                    elif i_2 == size-1:
                        matrix_A[i_1, i_2] = float(project.timestep/canalentity.As)
                    else:
                        matrix_A[i_1, i_2] = 0
                elif i_1 == 1: # 第k+1时段的水位变化值计算公式W
                    if i_2 == 1:
                        matrix_A[i_1,i_2] = 1
                    elif i_2 == size-1:
                        matrix_A[i_1, i_2] = float(project.timestep / canalentity.As)
                    else:
                        matrix_A[i_1, i_2] = 0
                elif i_1 == 2: # 第k时段的流量变化量
                    matrix_A[i_1,i_2] = 0
                else: # 输水滞时后的流量变化值
                    if (i_1-1) == i_2:
                        matrix_A[i_1, i_2] = 1
                    else:
                        matrix_A[i_1, i_2] = 0

        # 系统控制矩阵构建
        matrix_B = np.zeros((size,1),dtype='float')
        matrix_B[2,0] = 1
        # 系统扰动矩阵构建
        matrix_D = np.zeros((size,1),dtype='float')
        matrix_D[0,0] = -float(project.timestep / canalentity.As)
        matrix_D[1,0] = -float(project.timestep / canalentity.As)
        # 存储结果
        tp_matrix = list()
        tp_matrix.append(matrix_A)
        tp_matrix.append(matrix_B)
        tp_matrix.append(matrix_D)
        matrixs.append(tp_matrix)
        i+= 1

    # 返回系数矩阵
    return matrixs





def stateEquSolution_01(matrix: List[List[float]], x_matrix: List[List[ndarray]]
                     , d_offtake_matrix: List[List[ndarray]], refer_traj: List[ndarray], matrix_Q: ndarray
                     , matrix_R: ndarray, matrix_con: List[List[ndarray]], uplevel_Ini: List[float]
                     , boundarylevel: List[float],flowlimit: List[List[ndarray]] , ini_flow: List[float]
                     , selection_matrix: ndarray, target_nu: int, flowseriesbo: dict, V11kplus: List[float], V22k: List[float]
                     , lambda_1k_12: List[float], beta: float, rou: float, V12kplus: List[float], V32k: List[float], lambda_2k_12: List[float]
                     , lambda_2k_23: List[float], lambda_3k_23: List[float], V33k:List[float], V22kplus: List[float], project: Project):
    '''
    使用二次规划方法求解空间状态方程，得到最优控制动作序列
    :param uplevel_Ini: 工程沿线各渠池上游初始水位状态
    :param ini_flow: 初始流量状态_沿线各渠池上游节制闸
    :param boundarylevel:边界水位_工程线路最上游水位序列
    :param matrix_con: 渠池下游水位约束上、下限矩阵
    :param matrix_R: 控制输入权重矩阵
    :param d_out_matrix 渠池出流变化量扰动矩阵
    :param d_offtake_matrix 渠池分水变化量扰动矩阵
    :param x_matrix: 初始状态的状态矩阵
    :param matrix 状态空间方程系数矩阵
    :param refer_traj 各渠池下游闸前的目标水位
    :param matrix_Q 状态权重矩阵
    :param selection_matrix 系统状态提取矩阵
    :param project 模型计算方案类_用于存储方案基础信息
    :param target_nu 目标优化闸控制动作对应的序号
    :param flowseriesbo 除优化闸门外所有闸门的流量边界
    :param flowlimit
    matrix: Tuple[ndarray[Any, dtype]], x_matrix: List[List[ndarray[float]]]
                     , d_offtake_matrix: List[List[ndarray[float]]], refer_traj: List[ndarray[float]], matrix_Q: ndarray[Any, dtype]
                     , matrix_R: ndarray[Any, dtype], matrix_con: List[List[ndarray[float]]], uplevel_Ini: List[float]
                     , boundarylevel: List[float],flowlimit: List[List[ndarray[[float]]]] , ini_flow: List[float] ,project: Project
    :return:
    '''
    # 定义模拟时间长度
    timelen: int = project.timestepsize

    # 定义模拟时间步长
    timestep: int = project.timestep

    # 定义控制时间步长
    contimestep: int = project.contimestep

    # 定义目标函数步长
    tartimestep: int = project.tartimestep

    # 定义矩阵维度（控制动作维度）
    m = len(project.calSequence)

    # 定义控制动作矩阵维度
    n = len(project.calSequence)+1

    # 约束转换
    flowlimit = np.array(flowlimit)
    matrix_con = np.array(matrix_con)
    refer_traj = np.array(refer_traj)

    # 构建稀疏块对角矩阵
    A_blocks = [matrix[i][0] for i in range(m)]
    B_blocks = [matrix[i][1] for i in range(m)]
    D_blocks = [matrix[i][2] for i in range(m)]
    A_sparse = block_diag(A_blocks)
    B_sparse = block_diag(B_blocks)
    D_sparse = block_diag(D_blocks)

    # 初始化状态矩阵
    x_all_list = [x_matrix[i][0] for i in range(m)]
    x_all = np.vstack(x_all_list)  # 垂直堆叠状态矩阵，确保形状与 A_sparse 兼容

    # 提前计算控制时间步长和目标函数步长的判断条件
    control_steps = [t for t in range(timelen) if t * timestep % contimestep == 0]
    control_steps_lel = [t for t in range(timelen) if (t+1) * timestep % contimestep == 0]
    target_steps = [t for t in range(timelen) if (t + 1) * timestep % tartimestep == 0]

    # # 添加约束条件(闸门流量调增约束)
    constraints = list()

    # 初始化决策变量：每个控制时间步长一个控制动作（流量调整值不是流量值）
    st_u = cp.Variable((len(control_steps), n))
    lower_limits_matrix = np.array([flowlimit[:n, t, 0].reshape(-1, 1) for t in control_steps])
    upper_limits_matrix = np.array([flowlimit[:n, t, 1].reshape(-1, 1) for t in control_steps])
    constraints.extend([
        cp.hstack([cp.reshape(st_u[i],(n,1)) for i in range(len(control_steps))]) >= cp.hstack(lower_limits_matrix),
        cp.hstack([cp.reshape(st_u[i],(n,1)) for i in range(len(control_steps))]) <= cp.hstack(upper_limits_matrix)
    ])

    # 定义目标函数值和不同时段渠池上游水位存储列表
    J_terms = []
    x_sel_matrices = []
    lower_limits_sel_matrices = []
    upper_limits_sel_matrices = []
    # J = 0

    # 初始化当前块的状态矩阵
    x_block = x_all.copy()

    # 循环时间步长
    for t in range(0, timelen):  # 这个地方可能要改

        # 初始化当前块的控制动作矩阵（针对00控制器做了修正，仅关注控制器优化位置的决策变量）
        if t  in control_steps: # 控制步长
            u_series = st_u[t * timestep // contimestep] # 一个包含所有u的列表
        else:
            # 非控制步长：控制动作设为0（cvxpy常数）
            u_series = [cp.Constant(0.0) for _ in range(n)]

        # 修改控制动作矩阵u
        # 构建控制动作矩阵u_block（cvxpy表达式）
        # 列表存储每个位置的元素（cvxpy变量或固定值）
        u_elements = [] # 控制动作元素
        for i in range(m):# 一共两个渠池
            if i == target_nu: # 渠池1
                # 目标优化闸：使用控制变量（cvxpy变量）
                u_elements.append(u_series[i])
            else:
                # 非优化闸：使用固定值（来自flowseriesbo）
                gate = project.gateEntitys[i]
                id_tp = gate.id
                if i == 0:
                    # 固定值转为cvxpy常数（确保类型兼容）
                    u_elements.append(cp.Constant(flowseriesbo['V12k'][t]))
                else:
                    # 固定值转为cvxpy常数（确保类型兼容）
                    u_elements.append(cp.Constant(flowseriesbo['V22k'][t]))


        # 堆叠为cvxpy矩阵（保持类型一致）
        u_block = cp.vstack(u_elements)

        # 初始化当前块的扰动矩阵
        d_block = np.array([d_offtake_matrix[i][t + 1] for i in range(m)])  # 逻辑正确m*1
        d_block = cp.vstack(d_block)

        # 处理最后一个渠池的出流变化量
        # 处理其他元素
        if target_nu == 0:
            d_id = project.gateEntitys[2].id
            d_id0 = project.gateEntitys[1].id
            new_values = [flowseriesbo['V22k'][t], flowseriesbo['V32k'][t]]  # 下游控制节点
        elif target_nu == 1:
            d_id = project.gateEntitys[2].id
            new_values = [u_series[1],flowseriesbo['V32k'][t]] #下游控制节点
        else:
            d_id = project.gateEntitys[1].id
            new_values = [flowseriesbo['V22k'][t], u_series[2]]
        # combined = new_values + [d_out_tp_values[t]]
        combined = new_values # 两个闸或者决策变量，或是已知控制动作序列
        # 将列表转为 cvxpy 矩阵
        d_out_tp_matrix = cp.vstack(combined) #m*1

        # 计算空间状态方程
        d = d_block + d_out_tp_matrix
        x_plus = A_sparse @ x_block + B_sparse @ u_block + D_sparse @ d
        # 更新状态矩阵
        x_block = x_plus
        # 更新渠池出流扰动矩阵和控制动作矩阵
        # 累加水位约束违反值（虚拟变量1）
        x_sel = selection_matrix @ x_plus

        # 添加控制动作目标
        if t in control_steps:

            # 控制动作约束权重矩阵转换
            target_weightR = np.zeros((1, 1))
            target_weightRre = np.zeros((1, 1))

            if target_nu == 2:
                target_weightR[0, 0] = matrix_R[0,0]
                target_weightRre[0, 0] = matrix_R[0,0]
            else:
                target_weightR[0, 0] = matrix_R[0,0]
                target_weightRre[0, 0] = matrix_R[0,0]
            # 添加J中的控制动作目标
            u_copy = []
            u_copy2 = []
            u_copy3 = []

            if target_nu == 0:
                u0 = u_series[0]
                # 第二项
                term2 = lambda_1k_12[t] * (V11kplus[t] - u0)
                # term2 = beta / 2 * cp.square(V11kplus[t] - u0)
                # 第三项
                term3 = beta / 2 * cp.square(V11kplus[t] - u0)
                # term3 = beta / 2 * cp.square(V11kplus[t] - u0)
                # 构建ucopy,并添加目标函数
                u_copy.append(V22k[t])
                cp.vstack(u_copy)
                u_copy2.append(V32k[t])
                cp.vstack(u_copy2)
                # 目标函数累加
                J_terms.append(
                    cp.quad_form(u_copy, target_weightR) + cp.quad_form(u_copy2, target_weightR)+ term2 + term3)  # 仅计入目标位置的偏差
                # 构建ucopy3
                u_copy3.append(u0)

            elif target_nu == 1:
                # 第二项
                u0 = u_series[1]
                term2 = lambda_2k_12[t] * (V12kplus[t] - u0) + beta / 2 * cp.square(V12kplus[t] - u0)
                # term2 = beta / 2 * cp.square(V12kplus[t] - u0) + beta / 2 * cp.square(V12kplus[t] - u0)
                # 第三项
                term3 = lambda_2k_23[t] * (u0 - V32k[t]) + beta / 2 * cp.square(u0 - V32k[t])
                # term3 = beta / 2 *cp.square(u0 - V32k[t]) + beta / 2 * cp.square(u0 - V32k[t])
                # 构建ucopy,并添加目标函数
                u_copy.append(V12kplus[t])
                cp.vstack(u_copy)
                u_copy2.append(V32k[t])
                cp.vstack(u_copy2)
                # 叠加目标函数
                J_terms.append(
                    cp.quad_form(u_copy, target_weightR) + cp.quad_form(u_copy2, target_weightR) + term2 + term3)  # 仅计入目标位置的偏差
                # 构建ucopy3
                u_copy3.append(u0)


            elif target_nu == 2:
                u0 = u_series[2]
                # 第二项
                term2 = lambda_3k_23[t] * (u0-V33k[t])
                # term2 = rou / 2 * cp.square(u0 - V33k[t])
                # 第三项
                term3 = rou / 2 * cp.square(u0 - V33k[t])
                # 构建ucopy,并添加目标函数
                u_copy.append(V12kplus[t])
                cp.vstack(u_copy)
                u_copy2.append(V22kplus[t])
                cp.vstack(u_copy2)
                # 叠加目标函数
                J_terms.append(
                    cp.quad_form(u_copy, target_weightR) + cp.quad_form(u_copy2, target_weightR)+ term2 + term3)  # 仅计入目标位置的偏差
                # 构建ucopy3
                u_copy3.append(u0)

            # 添加控制动作目标（控制器本身所属节制闸）
            u_copy3z = cp.vstack(u_copy3)
            J_terms.append(cp.quad_form(u_copy3z, target_weightRre))



        # 目标函数累加（每目标步长累加一次目标函数，添加水位控制目标）
        if t in target_steps:

            # 添加约束条件
            lower_limits_sel = matrix_con[:m, t + 1, 0].reshape(-1, 1)
            upper_limits_sel = matrix_con[:m, t + 1, 1].reshape(-1, 1)
            # 生成约束条件
            x_sel_matrices.append(x_sel)
            lower_limits_sel_matrices.append(lower_limits_sel)
            upper_limits_sel_matrices.append(upper_limits_sel)

            #添加目标函数
            refer_tp = refer_traj[:m, t+1].reshape(-1, 1)
            re_xsel = x_sel - refer_tp
            # 这里改了，因为为渠首节点，所以仅关注渠首节点所属渠池的下游水位
            # 仅提取target_nu对应的水位偏差（核心修改）
            # re_xsel_target = np.zeros((2,1))
            # re_xsel_target[0, 0] = re_xsel[0,0]  # 形状为(1,)的标量偏差（仅关注第一个闸）
            # re_xsel_target[1, 0] = re_xsel[1,0]  # 形状为(1,)的标量偏差（仅关注第一个闸）
            # 仅对target_nu的偏差计算加权平方（使用matrix_Q中对应位置的权重）
            # 若matrix_Q是对角矩阵，直接取对角线元素；若非对角，取对应位置的权重
            # target_weight = matrix_Q[0,0]  # target_nu对应的权重
            # matrix_Q[0,0] = 0
            matrix_Q[1, 1] = 0
            # 目标函数累加
            J_terms.append(cp.quad_form(re_xsel, matrix_Q))  # 仅计入目标位置的偏差


    # 向量化水位约束
    constraints.extend([
        cp.vstack(x_sel_matrices) >= cp.vstack(lower_limits_sel_matrices),
        cp.vstack(x_sel_matrices) <= cp.vstack(upper_limits_sel_matrices)
    ])
    # 构建目标函数
    J = sum(J_terms)

    # 定义优化问题
    optProblem = cp.Problem(cp.Minimize(J), constraints)

    # 求解优化问题
    optProblem.solve(solver=cp.MOSEK, verbose=False)
    # optProblem.solve(solver=cp.ECOS, max_iters=5000, verbose=True, abstol=1e-8, reltol=1e-8, feastol=1e-8)
    # 保留小数位数
    if st_u.value is not None:
        st_u_rounded = np.round(st_u.value, 12)
    else:
        st_u_rounded = None
        print('求解结果错误！')
    # 返回最优控制序列及系统状态过程
    return st_u_rounded




def calOptimalEquResult(st_u, uplevel_Ini, ini_flow, project: Project, matrix: List[List[float]],
                        x_matrix: List[List[ndarray]], d_offtake_matrix: List[List[ndarray]]
                        , dict_res, tar_u, refer_traj: List[ndarray], matrix_Q: ndarray, matrix_R: ndarray):
    '''
    计算最优值对应的序列值及目标函数
    :param st_u: 控制变量
    :param uplevel_Ini: 工程沿线各渠池上游初始水位状态
    :param ini_flow: 初始流量状态_沿线各渠池上游节制闸
    :param boundarylevel:边界水位_工程线路最上游水位序列
    :param matrix_con: 渠池下游水位约束上、下限矩阵
    :param matrix_R: 控制输入权重矩阵
    :param d_out_matrix 渠池出流变化量扰动矩阵
    :param d_offtake_matrix 渠池分水变化量扰动矩阵
    :param x_matrix: 初始状态的状态矩阵
    :param matrix 状态空间方程系数矩阵
    :param refer_traj 各渠池下游闸前的目标水位
    :param matrix_Q 状态权重矩阵
    :param project 模型计算方案类_用于存储方案基础信息
    :param dict_res 非决策变量节制闸调控动作
    :param tar_u 目标优化闸门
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

    # 循环时间步长
    for t in range(0, timelen):  # 这个地方可能要改

        # 初始化临时存储渠池上游水位及过流流量的列表
        x_uplevel = [None]*m
        u_flow = [None]*m
        st_flow = [None] * m

        for i in range(m - 1, -1, -1):  # 从下游向上游索引
            canal = project.seekEntityById(project.calSequence[i], EntityType.CANAL)
            # 初始化状态序列
            x = x_matrix[i][t]
            # 获取渠池出流变化量
            d_out_tp_matrix = np.zeros((1, 1))
            if i == m - 1:
                if tar_u == 0:
                    d_gate_flow = dict_res['V32k']
                    d_out_tp_matrix[0, 0] = d_gate_flow[t]  # 注意: 没有最后一个渠池的出流变化量_这部分为边界存在d_offtake里边
                elif tar_u == 1:
                    d_gate_flow = dict_res['V32k']
                    d_out_tp_matrix[0, 0] = d_gate_flow[t]  # 注意: 没有最后一个渠池的出流变化量_这部分为边界存在d_offtake里边
                else:
                    if t * timestep % contimestep == 0:
                        d_out_tp_matrix[0,0] = st_u[t * timestep // contimestep][tar_u]
                    else:
                        d_out_tp_matrix[0,0] = 0
            else:
                if tar_u ==0:
                    d_gate_flow = dict_res['V22k']
                    d_out_tp_matrix[0, 0] = d_gate_flow[t]  # 注意: 没有最后一个渠池的出流变化量_这部分为边界存在d_offtake里边
                elif tar_u == 1:
                    if t * timestep % contimestep == 0:
                        d_out_tp_matrix[0,0] = st_u[t * timestep // contimestep][tar_u]
                    else:
                        d_out_tp_matrix[0,0] = 0
                else:
                    d_gate_flow = dict_res['V22k']
                    d_out_tp_matrix[0, 0] = d_gate_flow[t]  # 注意: 没有最后一个渠池的出流变化量_这部分为边界存在d_offtake里边

            # 实例化扰动矩阵
            a_matrix, b_matrix, d_matrix = matrix[i]
            # 更新扰动矩阵
            d = d_offtake_matrix[i][t + 1] + d_out_tp_matrix[0, 0]  # 将渠池的出流变化量和分水变化量求和
            d = np.array(d).reshape(1, 1)
            # 重定义控制动作序列
            if t * timestep % contimestep == 0:
                if i == 0:
                    if tar_u == 0:
                        u = np.array(st_u[t * timestep // contimestep][tar_u]).reshape(1, 1)
                    elif tar_u == 1:
                        u = np.array(dict_res['V12k'][t]).reshape(1, 1)
                    else:
                        u = np.array(dict_res['V12k'][t]).reshape(1, 1)
                else:
                    if tar_u == 0:
                        u = np.array(dict_res['V22k'][t]).reshape(1, 1)
                    elif tar_u == 1:
                        u = np.array(st_u[t * timestep // contimestep][tar_u]).reshape(1,1)
                    else:
                        u = np.array(dict_res['V22k'][t]).reshape(1, 1)
            else:
                u = np.zeros((1, 1))
            # 计算空间状态方程
            x_plus = a_matrix @ x + b_matrix @ u + d_matrix @ d
            # if t == 0:
            #     print(canal.id,x_plus,x,u,d)
            # 赋值
            x_matrix[i].append(x_plus.copy())
            # 更新渠池出流扰动矩阵和控制动作矩阵
            # 根据t+1时段的渠池的下游水位推求其上游水位状态
            # 根据t+1时段的渠池上游流量调整至推求其过流流量
            u_tp_flow = u+flow_series[t][i]
            u_flow[i] = u_tp_flow # 用值
            x_uplevel[i] = canal.get_UpLevel(u_tp_flow, x_plus[0,0])  # 赋值t+1时刻的渠池上游水位（用值）
            st_flow[i] = u  # 赋值控制动作

        # 添加渠池上游水位状态
        x_uplevel_timelen.append(x_uplevel.copy())
        flow_series.append(u_flow.copy())

    # 返回最优控制序列及系统状态过程
    return flow_series, x_matrix, x_uplevel_timelen



def storageStateEquResult(flowSeries: List[List[float]]
                          , x_matrix: List[List[ndarray]]
                          , x_UpLevelTimeLen: list, projectT: Project):
    '''
    存储状态空间方程计算结果
    :param x_UpLevelTimeLen: 先t后i 渠池各时刻上游水位
    :param flowSeries: 先t后i 渠池上游闸门过流流量序列
    :param x_matrix: 系统状态矩阵  时间_串联渠池_单渠池 （每个串联渠池多一个虚拟变量）先i后t
    :param projectT: 系统方案类
    :return:
    '''
    for i in range(len(projectT.calSequence)): # 循环渠池序列
        tp_dlevel_list = [] # 渠池下游水位
        tp_ulevel_list = [] # 渠池上游水位
        tp_flow_list = [] # 渠池过流流量
        for t in range(0, projectT.timestepsize+1):
            x = x_matrix[i][t]
            d_level = x[0,0]
            u_level = x_UpLevelTimeLen[t][i]
            flow = flowSeries[t][i]
            tp_dlevel_list.append(d_level)
            tp_ulevel_list.append(u_level)
            tp_flow_list.append(flow)
        canal = projectT.seekEntityById(projectT.calSequence[i], EntityType.CANAL)
        canal.downEntity.level_Upstream = tp_dlevel_list #渠池下游水位赋值，即下游实体上游水位赋值
        canal.upEntity.level_Downstream = tp_ulevel_list #渠池上游水位赋值，即上游实体下游水位赋值
        canal.upEntity.flowseries = tp_flow_list # 渠池上游过流流量赋值



def writeOutput(project: Project):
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
        up_level = gate.level_Upstream
        down_level = gate.level_Downstream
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
        for flow in gate.flowseries:
            if isinstance(flow, np.ndarray):
                print(flow[0][0], end='\t')
            else:
                print(flow, end='\t')
        print(end='\n')






def orgInputMatrix(project: Project):
    '''
    组织矩阵运算输入矩阵
    :param project: 模型输入方案类
    '''
    matrix = constructionOfIdStateEqu(project.calSequence,project.canalMap,project)# 系数矩阵
    # x_matrix构建
    time_len = project.timestepsize
    m = len(project.canalMap)
    x_matrix = list()#先i在t（取用）
    d_offtake_matrix = list()#先i后t
    refer_traj = list() #先i后t
    matrix_con = list() # 渠池下游水位约束先i后t
    # uplevel_Ini = list() # 线路上游初始时刻水位先t后i
    # matrix_Q = np.zeros((1,1))  # 状态权重矩阵
    # np.fill_diagonal(matrix_Q, 1)
    # matrix_R = np.zeros((1, 1))  # 控制权重矩阵
    # np.fill_diagonal(matrix_R, 1)
    tp_uplevel = list() # uplevel_Ini
    boundaryLevel = list() #工程线路上游水位序列先i后t
    boundaryLevel.append(project.seekEntityById(project.calSequence[0],EntityType.CANAL).upEntity.level_Upstream)
    flowLimit_con = list() # 先i后t渠池上游过流能力约束 先i后t
    ini_Flow = list() # 先t后i 渠池上游过流流量
    flow_series_bo = list() # 先t后i 除优化对象外其余所有闸门的流量边界
    # 构建一个结果处理系数矩阵
    Positions = []
    Positions.append(0)

    count_number: int = 0
    # 矩阵赋值
    for i in range(0, m): #循环渠池计算顺序，按照从上游到下游的顺序排列
        tp_x_matrix = list()
        tp_matrix_con = list()
        tp_flowLimit_con = list()
        tp_flowLimit_con_d = list() # 00
        # 构建单个渠池的状态矩阵
        canal = project.seekEntityById(project.calSequence[i],EntityType.CANAL)
        # 渠池上游过流流量赋值
        ini_Flow.append(canal.upEntity.flowseries[0])
        d_gate = canal.downEntity
        u_gate = canal.upEntity
        tp_dtake_matrix = np.zeros((len(project.time_range),1))
        for intake in canal.intakeEntitys:
            if not intake.intake_FlowSeries: continue
            re_flow_series = np.zeros((len(intake.intake_FlowSeries),1))
            for t in range(time_len):
                if t == 0:
                    re_flow_series[t] = intake.intake_FlowSeries[t]-intake.ini_intakeDelay #初始时刻流量变化量
                else:
                    re_flow_series[t] = intake.intake_FlowSeries[t] - intake.intake_FlowSeries[t - 1] #其余时刻流量变化量
            if len(tp_dtake_matrix) == 0: #判断当前数组是否为空
                tp_dtake_matrix = re_flow_series.copy()
            else:
                tp_dtake_matrix+= re_flow_series
        d_offtake_matrix.append(tp_dtake_matrix)
        size: int = 3 + int(canal.T_d/project.timestep)
        x_matrix_ini = np.zeros((size,1))
        x_matrix_ini[0] = d_gate.level_Upstream[0]
        x_matrix_ini[1] = d_gate.level_Upstream[0]-d_gate.ini_LevelDelay  # 初始时刻水位状态变幅值
        x_matrix_ini[2] = u_gate.flowseries[0]-u_gate.ini_FlowDelay[0] # 初始时刻流量变幅值
        # x_matrix_ini[size-1] = u_gate.ini_FlowDelay[len(u_gate.ini_FlowDelay)-2]-u_gate.ini_FlowDelay[len(u_gate.ini_FlowDelay)-1] # k-t 和 k-t-1的流量差,delayflow还得是一个序列
        for j in range(3,size):# 改成size
            x_matrix_ini[j] = u_gate.ini_FlowDelay[j-3]-u_gate.ini_FlowDelay[j-2] # 赋值初始状态下逐步的流量变化值
        tp_x_matrix.append(x_matrix_ini)
        x_matrix.append(tp_x_matrix)
        count_number+= x_matrix_ini.shape[0]
        if i != 0: Positions.append(x_matrix[i-1][0].shape[0]+Positions[i-1])
        # 循环时间赋值闸前目标水位
        tp_refer_tar = np.zeros((time_len+1,1))
        tp_refer_tar.fill(d_gate.level_Target)
        refer_traj.append(tp_refer_tar)
        # 循环时间赋值水位约束（渠池下游水位约束）
        for t in range(0, time_len+1):
            tp_con = np.zeros((2,1))
            tp_conflow = np.zeros((2,1))
            tp_conflow_d = np.zeros((2,1))
            # 水位约束
            tp_con[0,0] = d_gate.level_limit[t][0]
            tp_con[1,0] = d_gate.level_limit[t][1]
            tp_matrix_con.append(tp_con)
            # 流量约束
            if t != time_len:
                tp_conflow[0,0] = canal.upEntity.flow_limit[t][0]
                tp_conflow[1,0] = canal.upEntity.flow_limit[t][1]
                tp_flowLimit_con.append(tp_conflow)
                # 00
                if canal.downEntity.nodeType == 'end':
                    tp_conflow_d[0, 0] = canal.downEntity.flow_limit[t][0]
                    tp_conflow_d[1, 0] = canal.downEntity.flow_limit[t][1]
                    tp_flowLimit_con_d.append(tp_conflow_d)

        matrix_con.append(tp_matrix_con)
        flowLimit_con.append(tp_flowLimit_con)
        # 00控制器特需，添加渠池下游闸的流量约束
        if canal.downEntity.nodeType == 'end':
            flowLimit_con.append(tp_flowLimit_con_d)

        # 赋值渠池上游初始时刻水位
        tp_uplevel.append(canal.upEntity.level_Downstream[0])


    # 构建权重矩阵
    matrix_Q = np.zeros((m, m))  # 状态权重矩阵
    np.fill_diagonal(matrix_Q, 1)
    matrix_R = np.zeros((m, m))  # 控制权重矩阵
    np.fill_diagonal(matrix_R, 0)
    # 构建选择矩阵
    selection_matrix = np.zeros((len(Positions), count_number))
    for i, pos in enumerate(Positions):
        selection_matrix[i, pos] = 1

    # 返回参数
    return (matrix, x_matrix, d_offtake_matrix, refer_traj, matrix_Q, matrix_R, matrix_con
            , tp_uplevel, boundaryLevel, flowLimit_con, ini_Flow, selection_matrix)





def storageEndResult(gate_ed: GateEntity, stu, iniflow: float, project: Project):

    ini_flow_end = iniflow
    time_len = project.timestepsize
    # 定义模拟时间步长
    timestep: int = project.timestep
    # 定义控制时间步长
    contimestep: int = project.contimestep
    re = []
    re.append(ini_flow_end)
    for i in range(0, time_len):
        if i * timestep % contimestep == 0:
            d_out = stu[i * timestep // contimestep][len(stu[i * timestep // contimestep])-1]
        else:
            d_out = 0
        ini_flow_end+= d_out
        re.append(ini_flow_end)
    gate_ed.flowseries = re.copy()


















