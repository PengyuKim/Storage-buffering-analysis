from filterpy.kalman import KalmanFilter
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter




def kalman_filter(data):
    """
    二维数据样本卡尔曼滤波方法
    :param data: 一维数据样本
    """

    #　初始化卡尔曼滤波器
    kf = KalmanFilter(dim_x=2, dim_z=1)
    dt = 300
    # 状态转移矩阵 F
    kf.F = np.array([
        [1,dt],
        [0,1,]
    ])
    # 观测矩阵H
    kf.H = np.array([
        [1,0]
    ])
    # 初始状态和协方差
    kf.x = np.array([data[0], 0]) #初始速度设置为零
    kf.P = np.diag([10, 1000]) # 初始位置不确定
    # 过程噪声协方差Q
    q = 0.000001
    kf.Q = np.eye(2)*q
    kf.Q[1,1] *= 0.1 #速度噪声较小
    # 观测噪声协方差R
    noise_std = 50 # 假设传感器噪声标准差为20m
    kf.R = np.eye(1) * noise_std**2

    # 运行卡尔曼滤波
    filtered_states = []
    for z in data:
        kf.predict()
        kf.update(z)
        filtered_states.append(kf.x.copy())

    # 提取滤波后的位置信息
    filtered_states_array = np.array(filtered_states)
    filtered_positions = filtered_states_array[:, 0] # 提取x


    # # 可视化结果
    # time = np.arange(len(data)) * dt / 3600  # <span style="color:red">&zwnj;**新增：时间轴（小时）**&zwnj;</span>
    # # 设置中文字体
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 用SimHei字体（黑体）
    # plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    # plt.figure(figsize=(12, 6))
    # plt.scatter(time, data, c='blue', s=20, alpha=0.6,
    #             label='观测数据')  # <span style="color:red">&zwnj;**修正：data直接作为y值**&zwnj;</span>
    # plt.plot(time, filtered_positions, 'r--', linewidth=2, label='滤波轨迹')
    # plt.xlabel('时间 (小时)')  # <span style="color:red">&zwnj;**修正：X轴标签**&zwnj;</span>
    # plt.ylabel('位置 (米)')  # <span style="color:red">&zwnj;**修正：Y轴标签**&zwnj;</span>
    # plt.legend()
    # plt.title('一维数据卡尔曼滤波结果')  # <span style="color:red">&zwnj;**修正：标题**&zwnj;</span>
    # plt.grid(True)
    # plt.show()


    return filtered_positions




# 中值滤波函数
def Median_Filter(window_left, window_right, arr):
    """
    中值滤波算法
    :param window_left: 滑窗
    :param window_right: 滑窗
    """
    size = len(arr)
    result = []
    for i in range(window_left, size - window_right):
        temp = []
        for j in range(-window_left, window_right + 1):
            temp.append(arr[i + j])
        temp.sort()
        point = temp[len(temp) // 2]
        result.append(point)
    # 可视化结果
    # 设置中文字体
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 用SimHei字体（黑体）
    # plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    # plt.figure(figsize=(12, 6))
    # plt.scatter(range(len(arr)), arr, c='blue', s=20, alpha=0.6, label='原始数据')
    # plt.plot(range(len(result)), result, 'r--', linewidth=2, label='中值滤波结果')
    # plt.xlabel('样本索引')
    # plt.ylabel('值')
    # plt.legend()
    # plt.title('中值滤波效果')
    # plt.grid(True)
    # plt.show()
    return result



def Savitzky_Golay_filter(data):
    """
    SG滤波算法
    :param data: 数据
    """
    # 应用SG滤波
    filtered_data = savgol_filter(data, window_length=5, polyorder=2)  # 窗口大小为5，多项式阶数为2

    # 可视化结果
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用SimHei字体（黑体）
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    plt.figure(figsize=(12, 6))
    plt.scatter(range(len(data)), data, c='blue', s=20, alpha=0.6, label='原始数据')
    plt.plot(range(len(filtered_data)), filtered_data, 'r--', linewidth=2, label='SG滤波结果')
    plt.xlabel('样本索引')
    plt.ylabel('值')
    plt.legend()
    plt.title('SG滤波效果')
    plt.grid(True)
    plt.show()

