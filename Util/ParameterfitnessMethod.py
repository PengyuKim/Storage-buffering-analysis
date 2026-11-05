'''
积分时滞模型参数拟合方法
'''

import random
import matplotlib.pyplot as plt
import numpy as np
from autograd import grad
from deap import base, creator, tools, algorithms
from scipy.optimize import minimize
from typing import  List


def paraFitting( Ts: float,t: int, T: int, Q, Q_out, L, AsBounds):
    '''
    参数拟合_根据数据序列采用最小二乘法，搜索得到特征参数As
    :param Ad: 积分面积
    :param t: 输水时滞
    :param T: 辨识开始标志点（初步设想是从零开始至最大时滞时长处）
    :param Ts: 控制步长持续时间（单位：min）
    :param Q: 流量调控序列（每min一个值）
    :param L: 水位边界条件（每min一个值）
    :param AsBounds: As的取值范围[最小值，最大值]
    '''

    # 目标函数
    def objective_function(Ad):
        Ad = np.clip(Ad, AsBounds[0], AsBounds[1])
        # Ad = int(Ad)
        error_terms = []
        y_tp: List[float] = list()
        y_tp.append(L[T - 1])
        key: int = 0
        for i in range(T,len(Q)):
            y_i = (Ts/Ad)*(Q[i-t]-Q_out[i])+y_tp[key]
            y_tp.append(y_i)
            error_terms.append((L[i]-y_i) ** 2)
            key+= 1
        return np.sum(error_terms)

    # 绘图处理函数
    def draw_function(Ad):
        error_terms = []
        y_tp: List[float] = list()
        y_tp.append(L[T - 1])
        y_rtp: List[float] = list()
        y_rtp.append(L[T - 1])
        x_tp: List[float] = list()
        x_tp.append(1)
        key: int = 0
        for i in range(T, len(Q)):
            y_i = (Ts / Ad) * (Q[i - t] - Q_out[i]) + y_tp[key]
            y_tp.append(y_i)
            y_rtp.append(L[i])
            error_terms.append((L[i] - y_i) ** 2)
            key += 1
            x_tp.append(key+1)
        return x_tp,y_tp,y_rtp


    # 设置初始猜测值
    # initial_guess = (AsBounds[0]+AsBounds[1])/2
    initial_guess = AsBounds[0]

    # 设置梯度函数
    objective_function_gradient = grad(objective_function)


    # 调整SLSQP方法的参数
    options = {
        'disp': True,  # 显示优化过程的信息（可选：False以隐藏信息）
        'ftol': 1e-18,  # 函数值容差，用于判断收敛
        'maxiter': 4000,  # 最大迭代次数
        'eps': 1e-18
    }

    # 优化求解
    result = minimize(objective_function, initial_guess, bounds=[AsBounds], method='SLSQP', options=options
                      , jac=objective_function_gradient)

    # 输出结果
    optimal_a = result.x[0]

    # 使用最优解重新计算目标函数值
    optimal_objective_value = objective_function(optimal_a)

    print(f"Optimal a: {optimal_a}")
    print(f"Optimal objective function value: {optimal_objective_value}")

    # 指定中文字体（这里以SimHei为例，确保您的系统中安装了该字体）
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

    # 绘图进行对比分析
    x,y1,y2 = draw_function(optimal_a)
    # 创建折线图
    plt.plot(x, y1, label='模拟水位', marker='o')  # 第一条折线
    plt.plot(x, y2, label='真实水位', marker='s')  # 第二条折线
    # 添加标题和标签
    plt.title("水位模拟图")
    plt.xlabel("X 轴")
    plt.ylabel("Y 轴")
    # 显示网格
    plt.grid(True)
    # 添加图例
    plt.legend()
    # 显示图像
    plt.show()

    return optimal_a, optimal_objective_value,L[T-1]




def paraFittingGA(Ts: float,t: int, T: int, Q, Q_out, L, AsBounds):
    '''
        参数拟合_根据数据序列采用最小二乘法，搜索得到特征参数As
        :param Ad: 积分面积
        :param t: 输水时滞
        :param T: 辨识开始标志点（初步设想是从零开始至最大时滞时长处）
        :param Ts: 控制步长持续时间（单位：min）
        :param Q: 流量调控序列（每min一个值）
        :param L: 水位边界条件（每min一个值）
        :param AsBounds: As的取值范围[最小值，最大值]
    '''

    # 计算适应度（即误差的平方）
    def create_eval_Funciton(individual):
        Ad = individual[0]
        if not (AsBounds[0] <= Ad <= AsBounds[1]):
            return [float('inf')]  # 返回一个非常大的值作为惩罚
        error_terms = []
        y_tp: list[float] = list()
        y_tp.append(L[T - 1])
        key: int = 0
        for i in range(T, len(Q)):
            y_i = (Ts / Ad) * (Q[i - t] - Q_out[i]) + y_tp[key]
            y_tp.append(y_i)
            error_terms.append((L[i] - y_i) ** 2)
            key += 1
        return [np.sum(error_terms)]

    # 设置DEAP的相关参数
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.uniform, AsBounds[0], AsBounds[1])  # 定义x的取值范围，根据问题调整
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, 1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("mate", tools.cxBlend, alpha=0.5)  # 交叉操作
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)  # 变异操作
    toolbox.register("select", tools.selTournament, tournsize=3)  # 选择操作
    toolbox.register("evaluate", create_eval_Funciton)  # 注册适应度函数

    # 设置遗传算法参数
    population_size = 50
    num_generations = 100
    crossover_prob = 0.7
    mutation_prob = 0.2

    # 初始化种群
    population = toolbox.population(n=population_size)

    # 运行遗传算法
    algorithms.eaSimple(population, toolbox, cxpb=crossover_prob, mutpb=mutation_prob, ngen=num_generations,
                        verbose=True)
    # 获取最优解
    best_ind = tools.selBest(population, k=1)[0]
    best_x = best_ind[0]
    best_f = create_eval_Funciton(best_ind)[0]

    # if best_x<0:
    #     print('报错')

    print(f"最优解 x = {best_x}, 对应的函数值 f(x) = {best_f}")
    return best_x, best_f











