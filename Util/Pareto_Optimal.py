"""
@author Jin Pengyu
2026-01-26
"""


# 第二步：定义帕累托最优筛选函数（双最小指标专用）
def pareto_optimal(data, iter_nums):
    n = len(data)
    pareto_idx = []  # 存储帕累托最优解的索引
    for i in range(n):
        is_pareto = True
        for j in range(n):
            if i == j:
                continue
            # 判定规则：若j点的两个指标都≤i点，且至少一个严格小，则i点非帕累托
            if (data[j][0] <= data[i][0]) and (data[j][1] <= data[i][1]):
                if (data[j][0] < data[i][0]) or (data[j][1] < data[i][1]):
                    is_pareto = False
                    break
        if is_pareto:
            pareto_idx.append(i)
    # 提取帕累托最优的迭代次数和对应指标
    pareto_iter = [iter_nums[i] for i in pareto_idx]
    pareto_data = [data[i] for i in pareto_idx]
    # 第三步：运行筛选，输出结果
    print("帕累托最优迭代次数：", pareto_iter)
    print("对应收敛精度、水位偏差：", pareto_data)
