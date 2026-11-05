from typing import Tuple, Any, List

from numpy import ndarray, dtype


class StateEquBo:

    # 状态空间方程系数矩阵
    matrix: Tuple[ndarray] = None

    # 初始状态的系统状态矩阵
    x_matrix: ndarray = None

    # 渠池分水量变化扰动矩阵
    d_offtake_matrix: ndarray = None

    # 渠池出流变化扰动矩阵
    d_out_matrix: ndarray = None

    # 各渠池下游闸前的目标水位
    refer_traj: ndarray = None

    # 系统状态权重矩阵
    matrix_Q: ndarray = None

    # 系统控制动作权重矩阵
    matrix_R: ndarray = None

    # 渠池下游水位约束上、下限矩阵
    matrix_con: List[List[List[float]]] = None

    # 工程沿线各渠池上游初始水位状态
    uplevel_Ini: List[float] = None

    # 边界水位_工程线路最上游水位序列
    boundarylevel: List[float] = None

    # 初始流量状态_沿线各渠池上游节制闸
    ini_flow: List[float] = None