'''
二次函数求解工具
'''
import math
from deap import base, creator, tools, algorithms
import numpy as np
import random



def quadraticSolve(a: float, b: float, c: float, y: float):
    '''
    :param a: 方程参数a
    :param b: 方程参数b
    :param c: 方程参数c
    :param y: 入参y
    '''
    # 计算二次方程的系数
    coeff_a: float = a
    coeff_b: float = b
    coeff_c: float = c-y

    # 求解二次方程
    roots = np.roots([coeff_a, coeff_b, coeff_c])

    # 返回结果
    return roots


def powerFunSolve(a: float, b: float, y: float):
    '''
    幂函数求解
    :param a: a 幂函数参数
    :param b: b 幂函数参数
    :param y: y 入参
    '''

    x: float = math.pow(y/a, 1/b)

    return x


# 遗传算法主函数
def genetic_algorithm(a, b, c, B, deltaH, TQ):
    '''
        使用GA算法，求解反算节制闸的开度
        :param a: 方程参数a
        :param b: 方程参数b
        :param c: 方程参数c
        :param B: 闸室底宽
        :param deltaH: 闸前、后水位差
        :param TQ: 目标流量
        '''

    # 计算适应度（即误差的平方）
    def create_eval_Funciton(individual):
        x = individual[0]
        # m = a * x ** 2 + b * x + c
        m = a * x ** b
        Q = m * B * x * math.sqrt(2 * 9.8 * deltaH)
        return (abs(Q - TQ),)
    # 设置DEAP的相关参数
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # 最小化问题
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("attr_float", random.uniform, 0, 10)  # 定义x的取值范围，根据问题调整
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
    return best_x,best_f






