'''
水动力计算调用工具（基于mikeio）
'''
import copy
import os
import subprocess
import time
from typing import List, Dict
import numpy as np
import pandas as pd
from Util.ParameterfitnessMethod import paraFitting


def orgModelPara(targetid: List[str], typeid: List[str], Var: List[float]
                 , intakeid: str, levelBoundary: List[str], flowBoundary: List[float], intakeIds: List[float]):
    '''
    水动力入参组织
    :param filepath:
    :param targetid: 修改目标标识
    :param typeid: 修改类型目标标识
    :param Var: 变量值
    :param intakeid: 分水口id
    :param levelBoundary: 水位边界条件
    :param flowBoundary: 流量边界条件
    :param intakeIds: 分水口修改id
    :return:
    '''
    key: int = 0
    for string in typeid:

        if string == 'deltaQ':# 已完成

            #读取TXT
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 获取deltaQ值及修改对应的行列
            deltaQ = Var[key]
            column_index = 0 # 尚无匹配值
            tp_target = lines[0].strip().split('\t')
            for i in range(0,len(tp_target)): # 寻找目标渠池对应的排序
                if tp_target[i] == targetid[key]:
                    column_index = i

            rows_index = [501,620] # 扰动时长持续120分钟
            # 更改对应位置的数据然后重新拼到一起
            row_tar = lines[rows_index[0]-1].strip().split('\t')[column_index]
            for i in range(0, len(lines)):
                if rows_index[0] <= i <= rows_index[1]:
                    row = lines[i].strip().split('\t')
                    row[column_index] = str(float(row_tar)+deltaQ)
                    lines[i] = '\t'.join(row)+'\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

        elif string == 'H':

            # 读取TXT
            with open('../data/hydrodynamic/INPUTFILE/INITIAL_STATUS.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 更改参数
            up_lel = levelBoundary[0]
            d_lel = levelBoundary[len(levelBoundary)-1]
            #　更改下游初始水位
            row = lines[1].strip().split('\t')
            row[1] = str(d_lel)
            lines[1] = '\t'.join(row)+'\n'
            # 更改中间渠池的上、下游水位
            key_tp = 1
            for i in range(3,len(lines)-2):
                row = lines[i].strip().split('\t')
                row[1] = str(levelBoundary[key_tp])
                row[2] = str(levelBoundary[key_tp+1])
                lines[i] = '\t'.join(row)+'\n'
                key_tp = key_tp+2
            # 更改下游初始水位
            row = lines[len(lines)-1].strip().split('\t')
            row[0] = up_lel
            lines[len(lines)-1] = str(row[0])+'\t\t\n'
            # 写入TXT
            with open('../data/hydrodynamic/INPUTFILE/INITIAL_STATUS.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

            # 读取Boundary TXT
            with open('../data/hydrodynamic/INPUTFILE/BOUNDARY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 更改参数
            for i in range(10, len(lines)):
                row = lines[i].strip().split('\t')
                row[1] = str(d_lel)
                lines[i] = '\t'.join(row)+'\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/BOUNDARY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)


        elif string == 'qd': # 已完成

            # 　读取TXT
            with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            tp_target = lines[0].strip().split('\t')
            column_index = 0  # 尚无匹配值
            for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                if tp_target[i] == intakeid:
                    column_index = i
            for i in range(1, len(lines)): # 调整分水流量
                row = lines[i].strip().split('\t')
                row[column_index] = str(float(Var[key]))
                for j in range(column_index+1, len(tp_target)):
                    row[j] = str(0) # 当前渠池下游所有分水口取水流量赋值为0
                lines[i] = '\t'.join(row)+'\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)
            # 调整闸门引水流量工况
            # 读取TXT
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 获取deltaQ值及修改对应的行列
            column_index = 0  # 尚无匹配值
            tp_target = lines[0].strip().split('\t')
            for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                if tp_target[i] == targetid[key]:# 寻找渠池下游节制闸的排序
                    column_index = i
            # 更改对应位置的数据然后重新拼到一起（更改渠池下游的所有节制闸的引水流量）
            for i in range(1, len(lines)):
                row = lines[i].strip().split('\t')
                row[column_index] = str(float(row[column_index-1]) - Var[key])
                for j in range(column_index+1, len(tp_target)):
                    row[j] = str(float(row[column_index-1]) - Var[key])
                lines[i] = '\t'.join(row) + '\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)


        elif string == 'qin':

            # 读取分水口TXT
            with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            tp_target = lines[0].strip().split('\t')
            column_index = 0  # 尚无匹配值
            tar_iflow = 0  # 目标取水流量
            if pd.isnull(intakeid):
                column_index = len(tp_target)
            else:
                for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                    if tp_target[i] == intakeid:
                        column_index = i

            for i in range(1, len(lines)):  # 调整分水流量
                row = lines[i].strip().split('\t')
                if pd.isnull(intakeid):
                    tar_iflow = 0
                else:
                    tar_iflow = float(row[column_index])

            # 读取闸门调控TXT
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 获取对应的闸门id顺序
            tp_key = 1 # 循环标识
            column_index = 0  # 尚无匹配值
            tp_intake = [flowBoundary[0] - flowBoundary[1]]  # 暂时存储分水流量
            tp_target = lines[0].strip().split('\t')
            for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                if tp_target[i] == targetid[key]:
                    column_index = i
            for i in range(1, len(lines)):
                row = lines[i].strip().split('\t')
                for j in range(0, len(row)):
                    if j == column_index:
                        row[j] = str(Var[key])
                    elif j == column_index+1:
                        row[j] = str(Var[key]-tar_iflow)
                    else:
                        row[j] = str(flowBoundary[tp_key])
                        tp_key+= 1
                tp_key = 1 # 归零重新循环
                lines[i] = '\t'.join(row) + '\n'
                if i == 1:# 存储分水流量
                    for j in range(1, len(row)):
                        tp_intake.append(float(row[j-1])-float(row[j]))

            # 覆写文件
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

            # 读取分水口TXT
            with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 修改TXT
            tp_key = 0
            tp_target = lines[0].strip().split('\t')
            for i in range(1, len(lines)):  # 调整分水流量
                row = lines[i].strip().split('\t')
                for j in range(0, len(row)):
                    if tp_target[j] in intakeIds:
                        row[j] = str(tp_intake[tp_key])
                        tp_key+= 1
                tp_key = 0 # 归零至下一次循环
                lines[i] = '\t'.join(row) + '\n'
            # 　覆写文件
            with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

            #　读取boundary txt文件
            with open('../data/hydrodynamic/INPUTFILE/BOUNDARY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 更改参数
            u_flow = flowBoundary[0]
            for i in range(10, len(lines)):
                row = lines[i].strip().split('\t')
                row[0] = str(u_flow)
                lines[i] = '\t'.join(row) + '\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/BOUNDARY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

            # 更改ini status txt 文件
            with open('../data/hydrodynamic/INPUTFILE/INITIAL_STATUS.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 更改参数
            #　更改下游初始水位
            row = lines[1].strip().split('\t')
            row[0] = str(u_flow)
            lines[1] = '\t'.join(row)+'\n'
            # 写入TXT
            with open('../data/hydrodynamic/INPUTFILE/INITIAL_STATUS.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)


        elif string == 'deltaQ_out':

            # 读取TXT
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 获取deltaQ值及修改对应的行列
            deltaQ = Var[key]
            column_index = 0  # 尚无匹配值
            tp_target = lines[0].strip().split('\t')
            for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                if tp_target[i] == targetid[key]:
                    column_index = i

            rows_index = [501, 620]  # 扰动时长持续120分钟
            # 更改对应位置的数据然后重新拼到一起
            row_tar = lines[rows_index[0] - 1].strip().split('\t')[column_index] # 渠池下游闸门的过流量
            for i in range(0, len(lines)):
                if rows_index[0] <= i <= rows_index[1]:
                    row = lines[i].strip().split('\t')
                    row[column_index] = str(float(row_tar) + deltaQ) # 渠池下游闸门的过流量加扰动
                    lines[i] = '\t'.join(row) + '\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)



        else: # 已完成（包含不平衡量和流量脉冲两者、qunb）

            # 读取TXT
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
                lines = file.readlines()
            # 获取deltaQ值及修改对应的行列
            deltaQ = Var[key]
            column_index = 0  # 尚无匹配值
            tp_target = lines[0].strip().split('\t')
            for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
                if tp_target[i] == targetid[key]:
                    column_index = i

            rows_index = [501, 560]  # 不平衡量扰动时长持续60分钟
            rows_index2 = [561, 680] # 不平衡量扰动时长持续120分钟
            # 更改对应位置的数据然后重新拼到一起
            row_tar = lines[rows_index[0] - 1].strip().split('\t')[column_index]
            for i in range(0, len(lines)):
                if rows_index[0] <= i <= rows_index[1]: #修正不平衡量扰动值
                    row = lines[i].strip().split('\t')
                    row[column_index] = str(float(row_tar) + deltaQ)
                    lines[i] = '\t'.join(row) + '\n'
                if rows_index2[0] <= i <= rows_index2[1]: #修正流量脉冲值
                    if i == rows_index2[0]:
                        row_tar = lines[rows_index2[0] - 1].strip().split('\t')[column_index]
                        deltaQ = Var[key+1]
                    row = lines[i].strip().split('\t')
                    row[column_index] = str(float(row_tar) + deltaQ)
                    lines[i] = '\t'.join(row) + '\n'
            # 重新覆写
            with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
                file.writelines(lines)

        key+=1





def hydroCal(mike11_Path: str, monitor_file_path: str):
    '''
    水动力调用计算
    :param mike11_Path: mike11安装路径
    :param project_File: 水动力模拟文件路径
    :return:
    '''
    # 检查文件尺寸及大小
    def checkSize(filepath):
        # 检查文件大小是否在一段时间内不再变化
        file_size = os.path.getsize(filepath)
        time.sleep(0.5)
        new_file_size = os.path.getsize(filepath)
        return file_size == new_file_size


    # 删除对应位置文件
    try:
        # 检查文件是否存在
        if os.path.exists(monitor_file_path):
            # 删除文件
            os.remove(monitor_file_path)
            print(f"文件 {monitor_file_path} 已成功删除。")
        else:
            print(f"文件 {monitor_file_path} 不存在。")
    except PermissionError:
        print(f"没有权限删除文件 {monitor_file_path}。")
    except Exception as e:
        print(f"删除文件 {monitor_file_path} 时出现错误: {e}")

    # 设置工作位置
    # 设置工作目录为 EXE 文件所在目录
    working_directory = os.path.dirname(mike11_Path)
    os.chdir(working_directory)
    # 调用程序
    result = subprocess.Popen([mike11_Path])
    # 输出结果
    try:
        while True:
            # 检查文件是否存在
            if os.path.exists(monitor_file_path):
                print(f"文件 {monitor_file_path} 已找到，终止程序。")
                # 检查文件尺寸
                while not checkSize(monitor_file_path):
                    time.sleep(0.5)
                # 终止EXE程序
                result.terminate()
                # 等待程序终止
                result.wait()
                break
            # 每隔1秒检查一次
            time.sleep(1)
    except KeyboardInterrupt:
        # 如果用户手动中断程序，也终止EXE程序
        print("用户手动中断程序，终止EXE程序。")
        result.terminate()
        result.wait()







def orgModelResult(q_up, q_down, level, T: List[int], Ts, intakeflow: List[float], Asbounds: List[float]):
    '''
    水动力计算结果组织
    :param q_up: 渠池上游流量
    :param q_down: 渠池下游流量
    :param level: 渠池下游水位
    :param T: 输水时滞集合
    :param Ts: 时间步长
    :param intakeflow: 分水流量序列
    :param Asbounds: 取值范围
    :return:
    '''
    # 提取对应序列的输入数据
    q_up_np = [q_up.iloc[i] for i in range(100-T[len(T)-1], len(q_up))]
    q_down_np = [q_down.iloc[i] for i in range(100-T[len(T)-1], len(q_down))]
    level_np = [level.iloc[i] for i in range(100-T[len(T)-1], len(level))]
    intakeflow_np = [intakeflow[i] for i in range(100-T[len(T)-1], len(intakeflow))]

    # 卡尔曼滤波算法
    # level_np = kalman_filter(level_np)
    # level_np = Median_Filter(5,5,level_np)
    # level_np = Savitzky_Golay_filter(level_np)

    # 添加分水流量值
    arr1 = np.array(q_down_np)
    arr2 = np.array(intakeflow_np)
    q_out = (arr1+arr2).tolist()
    solution = {}# 存储解集
    # 调用模型开始计算
    for t in T:
        optimal_a, optimal_value, level = paraFitting(Ts, int(t), T[len(T)-1], q_up_np, q_out, level_np, Asbounds)
        solution[optimal_value] = [optimal_a,t,level] # 存储

    optimal_value_fin = min(solution.keys())
    return solution[optimal_value_fin] # 返回最优的解



def orgParaTable(path: str, Hspace: Dict, Qspace: Dict):
    """
    按照格式要求组织参数拟合工作表
    :param path:
    :param Hspace: Dict[str,Dict[str, str]]
    :param Qspace: Dict[str,Dict[str, str]]
    """
    def one_ini (fre_input:float, target_id:str, canal_id: List[str], no_despace: List[str]
                  , div_reid: str, T_respace: str, Ts_value:str, As_value:str, result_id: str
                  , div_seriesid:str):
        """
        实现在一个基底的基础上，添加若干个控制变量下的数据条（在下游某个控制变量基础上，添加不同频率的值）
        :param fre_input: 当前添加变量的取值频率
        :param target_id: 控制变量标识（仅一个值）
        :param canal_id: 当前取值id
        :param no_despace:当前控制变量的取值范围
        tp_target = []  # 拟合类型（后边需要反过来）
            tp_canal = []  # 拟合标识（这个后边也要反过来）
            var_value = []  # 变量值（反过来）
            div_tpid = []  # 分水口
            T_tpspace = []  # T取值范围
            Ts_tp = []  # Ts
            As_tpspace = []  # As取值范围
            res_tp = []  # 结果取值列头
            div_seriestp = []  # 分水口序列id
            Hspace_tp = []  # H范围 Dict[str,Dict[str, str]]
            Qspace_tp = []  # Q范围 Dict[str,Dict[str, str]]
        """
        frequency = 1 / fre_input + 1
        data_map = {}
        for fre in range(0, int(frequency)):
            fre_tp = round(fre*fre_input,2)
            tp_target = []  # 拟合类型（后边需要反过来）
            tp_canal = []  # 拟合标识（这个后边也要反过来）
            var_value = []  # 变量值（反过来）
            div_tpid = []  # 分水口
            T_tpspace = []  # T取值范围
            Ts_tp = []  # Ts
            As_tpspace = []  # As取值范围
            res_tp = []  # 结果取值列头
            div_seriestp = []  # 分水口序列id
            Hspace_tp = []  # H范围 Dict[str,Dict[str, str]]
            Qspace_tp = []  # Q范围 Dict[str,Dict[str, str]]
            if target_id == 'H':
                tp_target.append(target_id)
                tp_canal.append(canal_id[1])
                Hspace_tp.append(Hspace[canal_id[0]][str(fre_tp)])
            elif target_id == 'deltaQ':
                tp_target.append(target_id)
                tp_canal.append(canal_id[0])
            elif target_id == 'qd':
                tp_target.append(target_id)
                tp_canal.append(canal_id[1])
            elif target_id == 'qunb':
                tp_target.append(target_id)
                tp_canal.append(canal_id[0])
            elif target_id == 'qin':
                tp_target.append(target_id)
                tp_canal.append(canal_id[0])
                Qspace_tp.append(Qspace[canal_id[0]][str(fre_tp)])
            elif target_id == 'deltaQ_out':
                tp_target.append(target_id)
                tp_canal.append(canal_id[1])

            var_value.append((float(no_despace[1]) - float(no_despace[0])) * fre_tp + float(no_despace[0]))
            div_tpid.append(div_reid)
            T_tpspace.append(T_respace)
            Ts_tp.append(Ts_value)
            As_tpspace.append(As_value)
            res_tp.append(result_id)
            div_seriestp.append(div_seriesid)
            # 定义map添加值
            tp_data_list = {'tp_target': tp_target, 'tp_canal': tp_canal, 'var_value': var_value, 'div_tpid': div_tpid
                , 'T_tpspace': T_tpspace, 'Ts_tp': Ts_tp, 'As_tpspace': As_tpspace, 'res_tp': res_tp
                , 'div_seriestp': div_seriestp, 'Hspace_tp': Hspace_tp, 'Qspace_tp': Qspace_tp}
            # 赋值
            data_map[str(fre_tp)] = tp_data_list
        return data_map




    def one_plus (fre_input:float, target_id:str, canal_id: List[str], no_despace: List[str], tp_target
                  , tp_canal, var_value, div_tpid, T_tpspace, Ts_tp, As_tpspace, res_tp, div_seriestp
                  , Hspace_tp, Qspace_tp):
        """
        记得每次输入的时候，数据基底都deepcopy一下
        实现在一个基底的基础上，添加若干个控制变量下的数据条（在下游某个控制变量基础上，添加不同频率的值）
        :param fre_input: 当前添加变量的取值频率
        :param target_id: 控制变量标识（仅一个值）
        :param canal_id: 当前取值id
        :param no_despace:当前控制变量的取值范围
        tp_target = []  # 拟合类型（后边需要反过来）
            tp_canal = []  # 拟合标识（这个后边也要反过来）
            var_value = []  # 变量值（反过来）
            div_tpid = []  # 分水口
            T_tpspace = []  # T取值范围
            Ts_tp = []  # Ts
            As_tpspace = []  # As取值范围
            res_tp = []  # 结果取值列头
            div_seriestp = []  # 分水口序列id
            Hspace_tp = []  # H范围 Dict[str,Dict[str, str]]
            Qspace_tp = []  # Q范围 Dict[str,Dict[str, str]]
        """
        frequency = 1 / fre_input + 1
        data_map = {}
        for fre in range(0, int(frequency)):
            fre_tp = round(fre*fre_input,2)
            tp_target_re = copy.deepcopy(tp_target) # 拟合类型（后边需要反过来）
            tp_canal_re = copy.deepcopy(tp_canal) # 拟合标识（这个后边也要反过来）
            var_value_re = copy.deepcopy(var_value) # 变量值（反过来）
            Hspace_tp_re = copy.deepcopy(Hspace_tp) # H范围 Dict[str,Dict[str, str]]
            Qspace_tp_re = copy.deepcopy(Qspace_tp)  # Q范围 Dict[str,Dict[str, str]]
            if target_id == 'H':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[1])
                Hspace_tp_re.append(Hspace[canal_id[0]][str(fre_tp)])
            elif target_id == 'deltaQ':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[0])
            elif target_id == 'qd':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[1])
            elif target_id == 'qunb':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[0])
            elif target_id == 'qin':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[0])
                Qspace_tp_re.append(Qspace[canal_id[0]][str(fre_tp)])
            elif target_id == 'deltaQ_out':
                tp_target_re.append(target_id)
                tp_canal_re.append(canal_id[1])
            var_value_re.append((float(no_despace[1]) - float(no_despace[0])) * fre_tp + float(no_despace[0]))

            # 定义map添加值
            tp_data_list = {'tp_target': tp_target_re, 'tp_canal': tp_canal_re, 'var_value': var_value_re, 'div_tpid': div_tpid
                , 'T_tpspace': T_tpspace, 'Ts_tp': Ts_tp, 'As_tpspace': As_tpspace, 'res_tp': res_tp
                , 'div_seriestp': div_seriestp, 'Hspace_tp': Hspace_tp_re, 'Qspace_tp': Qspace_tp_re}
            # 赋值
            data_map[str(fre_tp)] = tp_data_list
        return data_map



    # 读取参数
    df = pd.read_excel(path, sheet_name='参数组织0429')
    # 结果写入列表
    data_w_list = []
    for i in range(len(df)):
        # 获取变量数目
        target_id = str(df.iloc[i,0]).split(',')# 控制变量标识
        canal_id = str(df.iloc[i,1]).split(',')# 渠池标识
        div_reid = str(df.iloc[i,14])# 分水口
        T_respace = str(df.iloc[i,15])# T取值范围
        Ts_value = str(df.iloc[i,16])#Ts值
        As_value = str(df.iloc[i,17])#As取值范围
        result_id = str(df.iloc[i,18])# 结果取值列头
        div_seriesid = str(df.iloc[i,19])# 分水口序列id
        base_disbutance = float(df.iloc[i,20]) # 基础扰动值
        # 初始化数据条
        if len(target_id) == 1:
            fre_tp = float(df.iloc[i,3])
            no_despace = str(df.iloc[i,2]).split(',')
            datamap = one_ini(fre_tp, target_id[0], canal_id, no_despace, div_reid, T_respace, Ts_value, As_value,
                     result_id, div_seriesid)
            # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
            for value in datamap.values():
                # 颠倒拟合类型，拟合标识，变量值的位置
                value['tp_target'].reverse()
                value['tp_canal'].reverse()
                value['var_value'].reverse()
                # 统一添加deltaQ
                if 'qunb' in value['tp_target'] and 'deltaQ' in value['tp_target']:
                    value['tp_target'].pop()
                    value['tp_canal'].pop()
                elif 'qunb' in value['tp_target']:
                    value['var_value'].append(base_disbutance)
                elif 'deltaQ' in value['tp_target']:
                    pass
                else:
                    value['tp_target'].append('deltaQ')
                    value['tp_canal'].append(canal_id[0])
                    value['var_value'].append(base_disbutance)
                # 将上述结果整理为列表存储然后写入结果
                retp_target = ",".join(str(item) for item in value['tp_target'])
                retp_canal = ",".join(str(item) for item in value['tp_canal'])
                retp_value = ",".join(str(item) for item in value['var_value'])
                tp_qspace_re = value['Qspace_tp'][0] if value['Qspace_tp'] else None
                tp_hsqace_re = value['Hspace_tp'][0] if value['Hspace_tp'] else None
                data_w_list.append([retp_target, retp_canal, retp_value, value['div_tpid']
                                    , value['T_tpspace'], value['Ts_tp'], value['As_tpspace']
                                    , value['res_tp'], value['div_seriestp'], tp_hsqace_re
                                    , tp_qspace_re])

        elif len(target_id) == 2:

            fre_tp = float(df.iloc[i, 5])
            no_despace = str(df.iloc[i, 4]).split(',')
            datamap = one_ini(fre_tp, target_id[1], canal_id, no_despace, div_reid # 第二个变量
                               , T_respace, Ts_value, As_value, result_id, div_seriesid)
            for value in datamap.values():
                data_map2 = one_plus(float(df.iloc[i, 3]),  target_id[0], canal_id # 第一个变量
                , str(df.iloc[i, 2]).split(','), copy.deepcopy(value['tp_target'])
                , copy.deepcopy(value['tp_canal']), copy.deepcopy(value['var_value'])
                , copy.deepcopy(value['div_tpid']), copy.deepcopy(value['T_tpspace'])
                , copy.deepcopy(value['Ts_tp']), copy.deepcopy(value['As_tpspace'])
                ,copy.deepcopy(value['res_tp']), copy.deepcopy(value['div_seriestp'])
                , copy.deepcopy(value['Hspace_tp']), copy.deepcopy(value['Qspace_tp']))
                # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
                for value2 in data_map2.values(): # 循环变量、整理并赋值
                    # 颠倒拟合类型，拟合标识，变量值的位置
                    value2['tp_target'].reverse()
                    value2['tp_canal'].reverse()
                    value2['var_value'].reverse()
                    # 统一添加deltaQ
                    if 'qunb' in value2['tp_target'] and 'deltaQ' in value2['tp_target']:
                        value2['tp_target'].pop()
                        value2['tp_canal'].pop()
                    elif 'qunb' in value2['tp_target']:
                        value2['var_value'].append(base_disbutance)
                    elif 'deltaQ' in value2['tp_target']:
                        pass
                    else:
                        value2['tp_target'].append('deltaQ')
                        value2['tp_canal'].append(canal_id[0])
                        value2['var_value'].append(base_disbutance)
                    # 将上述结果整理为列表存储然后写入结果
                    retp_target = ",".join(str(item) for item in value2['tp_target'])
                    retp_canal = ",".join(str(item) for item in value2['tp_canal'])
                    retp_value = ",".join(str(item) for item in value2['var_value'])
                    tp_qspace_re = value2['Qspace_tp'][0] if value2['Qspace_tp'] else None
                    tp_hsqace_re = value2['Hspace_tp'][0] if value2['Hspace_tp'] else None
                    data_w_list.append([retp_target, retp_canal, retp_value, value2['div_tpid'][0]
                                           , value2['T_tpspace'][0], value2['Ts_tp'][0], value2['As_tpspace'][0]
                                           , value2['res_tp'][0], value2['div_seriestp'][0], tp_hsqace_re
                                           , tp_qspace_re])
        elif len(target_id) == 3:

            fre_tp = float(df.iloc[i, 7])
            no_despace = str(df.iloc[i, 6]).split(',')
            datamap = one_ini(fre_tp, target_id[2], canal_id, no_despace, div_reid  # 第二个变量
                              , T_respace, Ts_value, As_value, result_id, div_seriesid)
            for value in datamap.values():
                data_map2 = one_plus(float(df.iloc[i, 5]), target_id[1], canal_id  # 第一个变量
                                     , str(df.iloc[i, 4]).split(','), copy.deepcopy(value['tp_target'])
                                     , copy.deepcopy(value['tp_canal']), copy.deepcopy(value['var_value'])
                                     , copy.deepcopy(value['div_tpid']), copy.deepcopy(value['T_tpspace'])
                                     , copy.deepcopy(value['Ts_tp']), copy.deepcopy(value['As_tpspace'])
                                     , copy.deepcopy(value['res_tp']), copy.deepcopy(value['div_seriestp'])
                                     , copy.deepcopy(value['Hspace_tp']), copy.deepcopy(value['Qspace_tp']))
                # 第二次循环
                for value2 in data_map2.values():
                    data_map3 = one_plus(float(df.iloc[i, 3]), target_id[0], canal_id  # 第一个变量
                                         , str(df.iloc[i, 2]).split(','), copy.deepcopy(value2['tp_target'])
                                         , copy.deepcopy(value2['tp_canal']), copy.deepcopy(value2['var_value'])
                                         , copy.deepcopy(value2['div_tpid']), copy.deepcopy(value2['T_tpspace'])
                                         , copy.deepcopy(value2['Ts_tp']), copy.deepcopy(value2['As_tpspace'])
                                         , copy.deepcopy(value2['res_tp']), copy.deepcopy(value2['div_seriestp'])
                                         , copy.deepcopy(value2['Hspace_tp']), copy.deepcopy(value2['Qspace_tp']))
                    # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
                    for value3 in data_map3.values():  # 循环变量、整理并赋值
                        # 颠倒拟合类型，拟合标识，变量值的位置
                        value3['tp_target'].reverse()
                        value3['tp_canal'].reverse()
                        value3['var_value'].reverse()
                        # 统一添加deltaQ
                        if 'qunb' in value3['tp_target'] and 'deltaQ' in value3['tp_target']:
                            value3['tp_target'].pop()
                            value3['tp_canal'].pop()
                        elif 'qunb' in value3['tp_target']:
                            value3['var_value'].append(base_disbutance)
                        elif 'deltaQ' in value3['tp_target']:
                            pass
                        else:
                            value3['tp_target'].append('deltaQ')
                            value3['tp_canal'].append(canal_id[0])
                            value3['var_value'].append(base_disbutance)
                        # 将上述结果整理为列表存储然后写入结果
                        retp_target = ",".join(str(item) for item in value3['tp_target'])
                        retp_canal = ",".join(str(item) for item in value3['tp_canal'])
                        retp_value = ",".join(str(item) for item in value3['var_value'])
                        tp_qspace_re = value3['Qspace_tp'][0] if value3['Qspace_tp'] else None
                        tp_hsqace_re = value3['Hspace_tp'][0] if value3['Hspace_tp'] else None
                        data_w_list.append([retp_target, retp_canal, retp_value, value3['div_tpid'][0]
                                               , value3['T_tpspace'][0], value3['Ts_tp'][0], value3['As_tpspace'][0]
                                               , value3['res_tp'][0], value3['div_seriestp'][0], tp_hsqace_re
                                               , tp_qspace_re])

        elif len(target_id) == 4:

            fre_tp = float(df.iloc[i, 9])
            no_despace = str(df.iloc[i, 8]).split(',')
            datamap = one_ini(fre_tp, target_id[3], canal_id, no_despace, div_reid  # 第二个变量
                              , T_respace, Ts_value, As_value, result_id, div_seriesid)
            for value in datamap.values():
                data_map2 = one_plus(float(df.iloc[i, 7]), target_id[2], canal_id  # 第一个变量
                                     , str(df.iloc[i, 6]).split(','), copy.deepcopy(value['tp_target'])
                                     , copy.deepcopy(value['tp_canal']), copy.deepcopy(value['var_value'])
                                     , copy.deepcopy(value['div_tpid']), copy.deepcopy(value['T_tpspace'])
                                     , copy.deepcopy(value['Ts_tp']), copy.deepcopy(value['As_tpspace'])
                                     , copy.deepcopy(value['res_tp']), copy.deepcopy(value['div_seriestp'])
                                     , copy.deepcopy(value['Hspace_tp']), copy.deepcopy(value['Qspace_tp']))
                # 第二次循环
                for value2 in data_map2.values():
                    data_map3 = one_plus(float(df.iloc[i, 5]), target_id[1], canal_id  # 第一个变量
                                         , str(df.iloc[i, 4]).split(','), copy.deepcopy(value2['tp_target'])
                                         , copy.deepcopy(value2['tp_canal']), copy.deepcopy(value2['var_value'])
                                         , copy.deepcopy(value2['div_tpid']), copy.deepcopy(value2['T_tpspace'])
                                         , copy.deepcopy(value2['Ts_tp']), copy.deepcopy(value2['As_tpspace'])
                                         , copy.deepcopy(value2['res_tp']), copy.deepcopy(value2['div_seriestp'])
                                         , copy.deepcopy(value2['Hspace_tp']), copy.deepcopy(value2['Qspace_tp']))
                    # 第三次循环
                    for value3 in data_map3.values():
                        data_map4 = one_plus(float(df.iloc[i, 3]), target_id[0], canal_id  # 第一个变量
                                             , str(df.iloc[i, 2]).split(','), copy.deepcopy(value3['tp_target'])
                                             , copy.deepcopy(value3['tp_canal']), copy.deepcopy(value3['var_value'])
                                             , copy.deepcopy(value3['div_tpid']), copy.deepcopy(value3['T_tpspace'])
                                             , copy.deepcopy(value3['Ts_tp']), copy.deepcopy(value3['As_tpspace'])
                                             , copy.deepcopy(value3['res_tp']), copy.deepcopy(value3['div_seriestp'])
                                             , copy.deepcopy(value3['Hspace_tp']), copy.deepcopy(value3['Qspace_tp']))
                        # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
                        for value4 in data_map4.values():  # 循环变量、整理并赋值
                            # 颠倒拟合类型，拟合标识，变量值的位置
                            value4['tp_target'].reverse()
                            value4['tp_canal'].reverse()
                            value4['var_value'].reverse()
                            # 统一添加deltaQ
                            if 'qunb' in value4['tp_target'] and 'deltaQ' in value4['tp_target']:
                                value4['tp_target'].pop()
                                value4['tp_canal'].pop()
                            elif 'qunb' in value4['tp_target']:
                                value4['var_value'].append(base_disbutance)
                            elif 'deltaQ' in value4['tp_target']:
                                pass
                            else:
                                value4['tp_target'].append('deltaQ')
                                value4['tp_canal'].append(canal_id[0])
                                value4['var_value'].append(base_disbutance)
                            # 将上述结果整理为列表存储然后写入结果
                            retp_target = ",".join(str(item) for item in value4['tp_target'])
                            retp_canal = ",".join(str(item) for item in value4['tp_canal'])
                            retp_value = ",".join(str(item) for item in value4['var_value'])
                            tp_qspace_re = value4['Qspace_tp'][0] if value4['Qspace_tp'] else None
                            tp_hsqace_re = value4['Hspace_tp'][0] if value4['Hspace_tp'] else None
                            data_w_list.append([retp_target, retp_canal, retp_value, value4['div_tpid'][0]
                                                   , value4['T_tpspace'][0], value4['Ts_tp'][0], value4['As_tpspace'][0]
                                                   , value4['res_tp'][0], value4['div_seriestp'][0], tp_hsqace_re
                                                   , tp_qspace_re])

        elif len(target_id) == 5:

            fre_tp = float(df.iloc[i, 11])
            no_despace = str(df.iloc[i, 10]).split(',')
            datamap = one_ini(fre_tp, target_id[4], canal_id, no_despace, div_reid  # 第二个变量
                              , T_respace, Ts_value, As_value, result_id, div_seriesid)
            for value in datamap.values():
                data_map2 = one_plus(float(df.iloc[i, 9]), target_id[3], canal_id  # 第一个变量
                                     , str(df.iloc[i, 8]).split(','), copy.deepcopy(value['tp_target'])
                                     , copy.deepcopy(value['tp_canal']), copy.deepcopy(value['var_value'])
                                     , copy.deepcopy(value['div_tpid']), copy.deepcopy(value['T_tpspace'])
                                     , copy.deepcopy(value['Ts_tp']), copy.deepcopy(value['As_tpspace'])
                                     , copy.deepcopy(value['res_tp']), copy.deepcopy(value['div_seriestp'])
                                     , copy.deepcopy(value['Hspace_tp']), copy.deepcopy(value['Qspace_tp']))
                # 第二次循环
                for value2 in data_map2.values():
                    data_map3 = one_plus(float(df.iloc[i, 7]), target_id[2], canal_id  # 第一个变量
                                         , str(df.iloc[i, 6]).split(','), copy.deepcopy(value2['tp_target'])
                                         , copy.deepcopy(value2['tp_canal']), copy.deepcopy(value2['var_value'])
                                         , copy.deepcopy(value2['div_tpid']), copy.deepcopy(value2['T_tpspace'])
                                         , copy.deepcopy(value2['Ts_tp']), copy.deepcopy(value2['As_tpspace'])
                                         , copy.deepcopy(value2['res_tp']), copy.deepcopy(value2['div_seriestp'])
                                         , copy.deepcopy(value2['Hspace_tp']), copy.deepcopy(value2['Qspace_tp']))
                    # 第三次循环
                    for value3 in data_map3.values():
                        data_map4 = one_plus(float(df.iloc[i, 5]), target_id[1], canal_id  # 第一个变量
                                             , str(df.iloc[i, 4]).split(','), copy.deepcopy(value3['tp_target'])
                                             , copy.deepcopy(value3['tp_canal']), copy.deepcopy(value3['var_value'])
                                             , copy.deepcopy(value3['div_tpid']), copy.deepcopy(value3['T_tpspace'])
                                             , copy.deepcopy(value3['Ts_tp']), copy.deepcopy(value3['As_tpspace'])
                                             , copy.deepcopy(value3['res_tp']), copy.deepcopy(value3['div_seriestp'])
                                             , copy.deepcopy(value3['Hspace_tp']), copy.deepcopy(value3['Qspace_tp']))

                        # 第四次循环
                        for value4 in data_map4.values():
                            data_map5 = one_plus(float(df.iloc[i, 3]), target_id[0], canal_id  # 第一个变量
                                                 , str(df.iloc[i, 2]).split(','), copy.deepcopy(value4['tp_target'])
                                                 , copy.deepcopy(value4['tp_canal']), copy.deepcopy(value4['var_value'])
                                                 , copy.deepcopy(value4['div_tpid']), copy.deepcopy(value4['T_tpspace'])
                                                 , copy.deepcopy(value4['Ts_tp']), copy.deepcopy(value4['As_tpspace'])
                                                 , copy.deepcopy(value4['res_tp']),copy.deepcopy(value4['div_seriestp'])
                                                 , copy.deepcopy(value4['Hspace_tp']), copy.deepcopy(value4['Qspace_tp']))
                            # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
                            for value5 in data_map5.values():  # 循环变量、整理并赋值
                                # 颠倒拟合类型，拟合标识，变量值的位置
                                value5['tp_target'].reverse()
                                value5['tp_canal'].reverse()
                                value5['var_value'].reverse()
                                # 统一添加deltaQ
                                if 'qunb' in value5['tp_target'] and 'deltaQ' in value5['tp_target']:
                                    value5['tp_target'].pop()
                                    value5['tp_canal'].pop()
                                elif 'qunb' in value5['tp_target']:
                                    value5['var_value'].append(base_disbutance)
                                elif 'deltaQ' in value5['tp_target']:
                                    pass
                                else:
                                    value5['tp_target'].append('deltaQ')
                                    value5['tp_canal'].append(canal_id[0])
                                    value5['var_value'].append(base_disbutance)
                                # 将上述结果整理为列表存储然后写入结果
                                retp_target = ",".join(str(item) for item in value5['tp_target'])
                                retp_canal = ",".join(str(item) for item in value5['tp_canal'])
                                retp_value = ",".join(str(item) for item in value5['var_value'])
                                tp_qspace_re = value5['Qspace_tp'][0] if value5['Qspace_tp'] else None
                                tp_hsqace_re = value5['Hspace_tp'][0] if value5['Hspace_tp'] else None
                                data_w_list.append([retp_target, retp_canal, retp_value, value5['div_tpid'][0]
                                                       , value5['T_tpspace'][0], value5['Ts_tp'][0], value5['As_tpspace'][0]
                                                       , value5['res_tp'][0], value5['div_seriestp'][0], tp_hsqace_re
                                                       , tp_qspace_re])

        elif len(target_id) == 6:

            fre_tp = float(df.iloc[i, 13])
            no_despace = str(df.iloc[i, 12]).split(',')
            datamap = one_ini(fre_tp, target_id[5], canal_id, no_despace, div_reid  # 第二个变量
                              , T_respace, Ts_value, As_value, result_id, div_seriesid)
            for value in datamap.values():
                data_map2 = one_plus(float(df.iloc[i, 11]), target_id[4], canal_id  # 第一个变量
                                     , str(df.iloc[i, 10]).split(','), copy.deepcopy(value['tp_target'])
                                     , copy.deepcopy(value['tp_canal']), copy.deepcopy(value['var_value'])
                                     , copy.deepcopy(value['div_tpid']), copy.deepcopy(value['T_tpspace'])
                                     , copy.deepcopy(value['Ts_tp']), copy.deepcopy(value['As_tpspace'])
                                     , copy.deepcopy(value['res_tp']), copy.deepcopy(value['div_seriestp'])
                                     , copy.deepcopy(value['Hspace_tp']), copy.deepcopy(value['Qspace_tp']))
                # 第二次循环
                for value2 in data_map2.values():
                    data_map3 = one_plus(float(df.iloc[i, 9]), target_id[3], canal_id  # 第一个变量
                                         , str(df.iloc[i, 8]).split(','), copy.deepcopy(value2['tp_target'])
                                         , copy.deepcopy(value2['tp_canal']), copy.deepcopy(value2['var_value'])
                                         , copy.deepcopy(value2['div_tpid']), copy.deepcopy(value2['T_tpspace'])
                                         , copy.deepcopy(value2['Ts_tp']), copy.deepcopy(value2['As_tpspace'])
                                         , copy.deepcopy(value2['res_tp']), copy.deepcopy(value2['div_seriestp'])
                                         , copy.deepcopy(value2['Hspace_tp']), copy.deepcopy(value2['Qspace_tp']))
                    # 第三次循环
                    for value3 in data_map3.values():
                        data_map4 = one_plus(float(df.iloc[i, 7]), target_id[2], canal_id  # 第一个变量
                                             , str(df.iloc[i, 6]).split(','), copy.deepcopy(value3['tp_target'])
                                             , copy.deepcopy(value3['tp_canal']), copy.deepcopy(value3['var_value'])
                                             , copy.deepcopy(value3['div_tpid']), copy.deepcopy(value3['T_tpspace'])
                                             , copy.deepcopy(value3['Ts_tp']), copy.deepcopy(value3['As_tpspace'])
                                             , copy.deepcopy(value3['res_tp']), copy.deepcopy(value3['div_seriestp'])
                                             , copy.deepcopy(value3['Hspace_tp']), copy.deepcopy(value3['Qspace_tp']))

                        # 第四次循环
                        for value4 in data_map4.values():
                            data_map5 = one_plus(float(df.iloc[i, 5]), target_id[1], canal_id  # 第一个变量
                                                 , str(df.iloc[i, 4]).split(','), copy.deepcopy(value4['tp_target'])
                                                 , copy.deepcopy(value4['tp_canal']), copy.deepcopy(value4['var_value'])
                                                 , copy.deepcopy(value4['div_tpid']), copy.deepcopy(value4['T_tpspace'])
                                                 , copy.deepcopy(value4['Ts_tp']), copy.deepcopy(value4['As_tpspace'])
                                                 , copy.deepcopy(value4['res_tp']), copy.deepcopy(value4['div_seriestp'])
                                                 , copy.deepcopy(value4['Hspace_tp']),copy.deepcopy(value4['Qspace_tp']))
                            # 第五次循环
                            for value5 in data_map5.values():
                                data_map6 = one_plus(float(df.iloc[i, 3]), target_id[0], canal_id  # 第一个变量
                                                     , str(df.iloc[i, 2]).split(','), copy.deepcopy(value5['tp_target'])
                                                     , copy.deepcopy(value5['tp_canal']),copy.deepcopy(value5['var_value'])
                                                     , copy.deepcopy(value5['div_tpid']), copy.deepcopy(value5['T_tpspace'])
                                                     , copy.deepcopy(value5['Ts_tp']), copy.deepcopy(value5['As_tpspace'])
                                                     , copy.deepcopy(value5['res_tp']),copy.deepcopy(value5['div_seriestp'])
                                                     , copy.deepcopy(value5['Hspace_tp']),copy.deepcopy(value5['Qspace_tp']))
                                # 把里边每条数据调位置反过来，加上deltaQ，然后整理为列表
                                for value6 in data_map6.values():  # 循环变量、整理并赋值
                                    # 颠倒拟合类型，拟合标识，变量值的位置
                                    value6['tp_target'].reverse()
                                    value6['tp_canal'].reverse()
                                    value6['var_value'].reverse()
                                    # 统一添加deltaQ
                                    if 'qunb' in value6['tp_target'] and 'deltaQ' in value6['tp_target']:
                                        value6['tp_target'].pop()
                                        value6['tp_canal'].pop()
                                    elif 'qunb' in value6['tp_target']:
                                        value6['var_value'].append(base_disbutance)
                                    elif 'deltaQ' in value6['tp_target']:
                                        pass
                                    else:
                                        value6['tp_target'].append('deltaQ')
                                        value6['tp_canal'].append(canal_id[0])
                                        value6['var_value'].append(base_disbutance)
                                    # 将上述结果整理为列表存储然后写入结果
                                    retp_target = ",".join(str(item) for item in value6['tp_target'])
                                    retp_canal = ",".join(str(item) for item in value6['tp_canal'])
                                    retp_value = ",".join(str(item) for item in value6['var_value'])
                                    tp_qspace_re = value6['Qspace_tp'][0] if value6['Qspace_tp'] else None
                                    tp_hsqace_re = value6['Hspace_tp'][0] if value6['Hspace_tp'] else None
                                    data_w_list.append([retp_target, retp_canal, retp_value, value6['div_tpid'][0]
                                                           , value6['T_tpspace'][0], value6['Ts_tp'][0], value6['As_tpspace'][0]
                                                           , value6['res_tp'][0], value6['div_seriestp'][0], tp_hsqace_re
                                                           , tp_qspace_re])

    # 把列表写入到固定的路径
    headers = ['拟合类型','拟合标识','变量值','分水口','T取值范围','Ts','As取值范围'
        ,'结果取值列头','分水口序列id','H取值范围','Q取值范围']
    # 写入结果
    df_w = pd.DataFrame(data_w_list, columns=headers)
    # 写入到定义的sheet
    # 使用 ExcelWriter 以追加模式写入新的工作表
    with pd.ExcelWriter(path, engine='openpyxl', mode='a') as writer:
        df_w.to_excel(writer, sheet_name='new_sheet0429', index=False)




























