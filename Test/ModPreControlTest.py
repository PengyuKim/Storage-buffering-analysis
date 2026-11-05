"""
模型预测控制测试
"""
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List
from openpyxl import load_workbook
from pandas import DataFrame
import matplotlib
import numpy as np

from ZhongxianProject_Storage.Util.ENKF import traditional_enkf_filter, enkf_init, is_stable
from ZhongxianProject_Storage.Util.ModPreControlUtil import CalCalculation_deltak

# 强制指定使用 PyQt5 后端
matplotlib.use('Qt5Agg')
from ZhongxianProject_Storage.Util.EntityType import EntityType
from ZhongxianProject_Storage.Util.HydrodynamicUtil import hydroCal
from ZhongxianProject_Storage.Bean.Project import Project
from ZhongxianProject_Storage.Util.ModPreControlUtil import singleCalCalculation
import pandas as pd

sys.setrecursionlimit(10000)



def writeOutput(project: Project, up_level_id, down_level_id, flowseries_id):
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
        up_level = up_level_id[gate.id]
        down_level = down_level_id[gate.id]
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
        for flow in flowseries_id[gate.id]:
            if isinstance(flow, np.ndarray):
                print(flow[0][0], end='\t')
            else:
                print(flow, end='\t')
        print(end='\n')



def write_Excel(df_w: DataFrame, excel_path, sheet_name):
    # 加载 Excel 文件
    wb = load_workbook(excel_path)

    # 若工作表存在则删除
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]

    # 创建新的工作表
    new_sheet = wb.create_sheet(sheet_name)

    # 写入表头
    new_sheet.append(df_w.columns.tolist())

    # 逐行写入数据
    for row in df_w.values.tolist():
        new_sheet.append(row)

    # 保存工作簿
    wb.save(excel_path)




def readAndHydroCall(flowseries: Dict, project: Project, start: int, restart:int, intake: Dict):
    """
    水动力模型参数更新及调用
    """
    target_reid = {'JZZ56': 'JZZ56-岗头隧洞进口节制闸'
        , 'JZZ57': 'JZZ57-西黑山节制闸', 'JZZ58': 'JZZ58-瀑河倒虹吸出口节制闸'
        , 'JZZ59': 'JZZ59-北易水倒虹吸出口节制闸', 'JZZ60':'JZZ60-坟庄河倒虹吸出口节制闸'}

    # 设置工作目录为 EXE 文件所在目录（不会变）
    working_directory = os.path.dirname('D:\Files\pyworkspace\pythonProject\Test\ModPreControlTest.py')
    os.chdir(working_directory)
    # 获取水位结果
    # 读取CSV文件
    df = pd.read_csv('../data/hydrodynamic/OUTPUTFILE/dynamic_gate_result(COM).csv'
                     , encoding='gbk', header=[0, 1])
    # 获取对应位置的水位数据
    for gate in project.gateEntitys:
        if gate.id not in target_reid.keys():
            pass
        else:
            level_series = df[(target_reid[gate.id], 'Zup')]
            flowseries[gate.id]['up_level'][1] = level_series.iloc[restart]# 保证两个值一样
            flowseries[gate.id]['up_level'][0] = level_series.iloc[restart]








def paraOrgAndHydroCall(flowseries: Dict, project: Project, start: int, restart:int, intake: Dict, deltak: Dict):
    """
    水动力模型参数更新及调用
    """
    target_id = {'JZZ56':'岗头', 'JZZ57':'西黑山'
        , 'JZZ58':'瀑河'}
    target_reid = { 'JZZ57': 'JZZ57-西黑山节制闸', 'JZZ58': 'JZZ58-瀑河倒虹吸出口节制闸'
        , 'JZZ59': 'JZZ59-北易水倒虹吸出口节制闸'}
    intake_reid = {'F71':'F71-徐水刘庄分水口','T50':'T50-瀑河退水闸'}
    # 水动力模型参数控制动作更新
    gate_flow_dict = {}
    for gate in project.gateEntitys:
        tp_flow = flowseries[gate.id]['flow_series'][1]
        gate_flow_dict[gate.id] = tp_flow
    # 读取TXT
    with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'r', encoding='ansi') as file:
        lines = file.readlines()
    # 读取txt并更新参数
    for key in target_id.keys():
        # 获取deltaQ值及修改对应的行列
        deltaQ = gate_flow_dict[key]
        column_index = 0  # 尚无匹配值
        tp_target = lines[0].strip().split('\t')
        for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
            if tp_target[i] == target_id[key]:
                column_index = i

        # rows_index = [722, 726]  # 扰动时长持续120分钟
        rows_index = [start, start+4]  # 扰动时长持续5分钟
        # 更改对应位置的数据然后重新拼到一起
        for i in range(0, len(lines)):
            if rows_index[0] <= i <= rows_index[1]:
                row = lines[i].strip().split('\t')
                row[column_index] = str(deltaQ)
                lines[i] = '\t'.join(row) + '\n'
    # 重新覆写
    with open('../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt', 'w', encoding='ansi') as file:
        file.writelines(lines)

    # 更新分水口用水计划
    with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'r', encoding='ansi') as file:
        lines = file.readlines()
    for key in intake_reid.keys():
        tp_target_d = lines[0].strip().split('\t')
        column_index = 0  # 尚无匹配值
        for i in range(0, len(tp_target_d)):  # 寻找目标渠池对应的排序
            if tp_target_d[i] == intake_reid[key]:
                column_index = i
        for i in range(0, len(lines)):  # 调整分水流量
            if start <= i <= start+4:
                row = lines[i].strip().split('\t')
                tp_intakeflow = intake[key][1]
                row[column_index] = str(float(tp_intakeflow))
                lines[i] = '\t'.join(row) + '\n'
    # 重新覆写
    with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'w', encoding='ansi') as file:
        file.writelines(lines)
    # 删除输出文件
    # 删除对应位置文件
    monitor_file_path = '../data/hydrodynamic/OUTPUTFILE/dynamic_gate_result(COM).csv'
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

    # 调用计算
    hydroCal('D:\python\pyworkspace\ZhongxianProject_Storage\data\hydrodynamic\Hydrodynamic_model.exe'
             , 'D:\python\pyworkspace\ZhongxianProject_Storage\data\hydrodynamic\OUTPUTFILE\dynamic_gate_result(COM).csv')

    # 设置工作目录为 EXE 文件所在目录（不会变）
    working_directory = os.path.dirname('D:\python\pyworkspace\ZhongxianProject_Storage\Test\ModPreControlTest.py')
    os.chdir(working_directory)
    # 获取水位结果
    # 读取CSV文件
    df = pd.read_csv('../data/hydrodynamic/OUTPUTFILE/dynamic_gate_result(COM).csv'
                     , encoding='gbk', header=[0, 1])
    # 获取对应位置的水位数据
    for gate in project.gateEntitys:
        if gate.id not in target_reid.keys():
            pass
        else:
            level_series = df[(target_reid[gate.id], 'Zup')]
            flowseries[gate.id]['up_level'][1] = level_series.iloc[restart]# 保证两个值一样
            flowseries[gate.id]['up_level'][0] = level_series.iloc[restart]#理论上来讲应该不一样才对
            # deltak[gate.id] = level_series.iloc[restart]-level_series.iloc[restart-1] # 赋值deltak




def rewrite_list(re_listpre, tar_ids: List[str], res, project, trigger, filepath):
    """
    覆写delay_flow
    Returns
    -------

    """
    re_list = []
    # if not trigger:
    #     for key in res.keys():
    #         res[key]['flow_series'][0] = res[key]['flow_series'][1]

    for id in tar_ids:
        entity = project.seekEntityById(id,EntityType.GATE)
        if entity.id in re_listpre:
            tp_delay = re_listpre[entity.id].copy()
        else:
            tp_delay = entity.ini_FlowDelay.copy()
        tp_delay = tp_delay[:-1]
        # 将列表的每个值转换为字符串并使用逗号连接
        result = ','.join(str(x) for x in tp_delay)
        result = str(res[entity.id]['flow_series'][0]) + ',' + result
        tp_list = [entity.id, entity.name, result]
        re_list.append(tp_list)
        # 生成返回值
        if len(tar_ids) == 4:
            tp_delay.insert(0, res[entity.id]['flow_series'][0])
            re_listpre[entity.id] = tp_delay.copy()
    # 把列表写入到固定的路径
    headers = ['节制闸编号', '节制闸名称', '过流流量/(m³/s)']
    # 写入结果
    df_w = pd.DataFrame(re_list, columns=headers)
    # 写入Excel
    write_Excel(df_w, filepath, 'boundary_DelayFlow')




def saveintake(project: Project, counter):
    '''
    将模型输出打印到控制台上
    :param project: 模型控制方案类
    :return: 返回存储结果
    '''
    # 存储第0时刻和第1时刻的状态变量值
    dic_intake = {}
    # 遍历分水口取水流量
    for intake in project.intakeEntitys:
        if not intake.intake_FlowSeries: continue
        intakeflow = intake.intake_FlowSeries
        re_intake = [intakeflow[counter], intakeflow[counter+1]]
        dic_intake[intake.id] = re_intake

    return dic_intake

if __name__ == '__main__':
    # 定义初始时间
    start_time = datetime(2024, 9, 21, 0, 0, 0)
    # 定义结束时间
    end_time = datetime(2024, 9, 21, 8, 0, 0)
    # 定义结束时间计数
    end_time_count = datetime(2024, 9, 21, 8, 0, 0)
    # 定义每次循环增加的时间间隔，这里设置为 1 小时
    time_increment = timedelta(minutes=5)
    # id
    Control0_id = ['JZZ56', 'JZZ57']
    Control1_id = ['JZZ56','JZZ57','JZZ58']
    Control2_id = ['JZZ57','JZZ58','JZZ59']
    Control3_id = ['JZZ58', 'JZZ59']
    Controal_id = ['JZZ56', 'JZZ57', 'JZZ58', 'JZZ59']
    # 计数器
    counter = 0
    d_counter = 0
    res_b = None
    intake_b = None
    deltak_b = None
    inistart = 722
    ini_restart = 145
    # 存储结果
    project_b = None
    uplevel = {}
    downlevel = {}
    flowseries = {}
    # 暂存
    delay_re = dict() #存储的是延迟流量，初始为空
    # 控制器触发辨识符
    trigger = True
    # 目标流量
    target_flow = {'JZZ56':70.51,'JZZ57':35.51,'JZZ58':30.51}
    # 控制动作权重
    R = 0.0
    # EnKF初始化
    Xa_prev_JZZ57, x_hat_prev_JZZ57 = enkf_init(65.64) #西黑山节制闸水位初始化
    Xa_prev_JZZ58, x_hat_prev_JZZ58 = enkf_init(64.327)  # 西黑山节制闸水位初始化
    Xa_prev_JZZ59, x_hat_prev_JZZ59 = enkf_init(62.958)  # 西黑山节制闸水位初始化
    Enfk_id = ['JZZ57','JZZ58','JZZ59']


    # 加载保存的标准化器
    As_dict = {}
    # 开始循环
    current_time = start_time
    target_Type = False
    yk_history_JZZ57 = []
    yk_history_JZZ58 = []
    yk_history_JZZ59 = []
    history_hatJZZ57 = []
    history_hatJZZ58 = []
    history_hatJZZ59 = []
    while current_time < end_time:
        # 在这里可以进行你需要的操作，例如打印当前时间
        formatted_time_start = current_time.strftime('%Y-%m-%d %H:%M:%S')
        formatted_time_end = end_time_count.strftime('%Y-%m-%d %H:%M:%S')
        print(formatted_time_start)
        # 判断是否需要触发控制器（条件判断机制雏形）
        # if uplevel['JZZ56'][counter]>0:
        #     trigger = True
        # else:
        #     trigger = False

        # if trigger:
        res, intake, project, deltak, tp_type, model_h_JZZ57, model_h_JZZ58, model_h_JZZ59 = singleCalCalculation(formatted_time_start, formatted_time_end
                                              , res_b, intake_b, inistart, ini_restart, deltak_b, target_Type, R, target_flow)
            # d_counter = 0
            # d_counter+= 1
        # else:
        #     res = res_b
        #     intake = saveintake(project_b, d_counter) #更新了intake
        #     project = project_b
        #     deltak = deltak_b
        #     tp_type = target_Type
        #     # 更新deltak
        #     CalCalculation_deltak(project, intake, deltak)
        #     d_counter+= 1



        # 覆写各个控制器的boundary_DelayFlow
        rewrite_list(delay_re, Control0_id, res, project, trigger, '../data/ControlGroup/input_00.xlsx') # 更新了res，更新了delay flow
        rewrite_list(delay_re, Control1_id, res, project, trigger, '../data/ControlGroup/input_01.xlsx')
        rewrite_list(delay_re, Control2_id, res, project, trigger, '../data/ControlGroup/input_02.xlsx')
        rewrite_list(delay_re, Control3_id, res, project, trigger, '../data/ControlGroup/input_03.xlsx')
        rewrite_list(delay_re, Controal_id, res, project, trigger, '../data/ControlGroup/input_完整.xlsx')
        # 调用水动力计算
        paraOrgAndHydroCall(res, project, inistart, ini_restart, intake, deltak) # 更新了deltak

        # 卡尔曼滤波获取真实值
        for key in Enfk_id:
            if key == 'JZZ57':
                # 判断是否平稳
                yk_history_JZZ57.append(res[key]['up_level'][1])
                stable_flag = is_stable(yk_history_JZZ57, stable_thresh=0.008)
                x_hat, Xa = traditional_enkf_filter(Xa_prev_JZZ57, res[key]['up_level'][1], model_h_JZZ57, 30,  0.0000013,  0.00000000062,stable_flag, history_hatJZZ57)  # 滤波后的水位+水位集合x_hat_JZZ57
                Xa_prev_JZZ57 = Xa # 更新初始状态
            elif key == 'JZZ58':
                # 判断是否平稳
                yk_history_JZZ58.append(res[key]['up_level'][1])
                stable_flag = is_stable(yk_history_JZZ58, stable_thresh=0.02)
                x_hat, Xa = traditional_enkf_filter(Xa_prev_JZZ58, res[key]['up_level'][1], model_h_JZZ58, 30, 0.0000013, 0.00000000082,stable_flag, history_hatJZZ58)  # 滤波后的水位+水位集合x_hat_JZZ58
                Xa_prev_JZZ58 = Xa # 更新初始状态
            else:
                # 判断是否平稳
                yk_history_JZZ59.append(res[key]['up_level'][1])
                stable_flag = is_stable(yk_history_JZZ59, stable_thresh=0.001)
                x_hat, Xa = traditional_enkf_filter(Xa_prev_JZZ59, res[key]['up_level'][1], model_h_JZZ59, 30,  0.0000013,  0.00000000062,stable_flag, history_hatJZZ59)  # 滤波后的水位+水位集合x_hat_JZZ58
                Xa_prev_JZZ59 = Xa  # 更新初始状态
            # 更新初始水位
            gate = project.seekEntityById(key, EntityType.GATE)
            res[gate.id]['up_level'][1] = x_hat  # 保证两个值一样
            res[gate.id]['up_level'][0] = x_hat  # 理论上来讲应该不一样才对


        # 更新取值序列
        inistart += 5
        ini_restart += 1
        # 添加存储结果
        for key in res.keys():
            if counter == 0:
                uplevel[key] = [res[key]['up_level'][0], res[key]['up_level'][1]]
                downlevel[key] = [res[key]['down_level'][0], res[key]['down_level'][1]]
                flowseries[key] = [res[key]['flow_series'][0], res[key]['flow_series'][1]]
            else:
                uplevel[key].append(res[key]['up_level'][1])
                downlevel[key].append(res[key]['down_level'][1])
                flowseries[key].append(res[key]['flow_series'][1])

        # 更新权重系数
        flow_tp_sum = 0
        # level_tp_sum = 0
        for key in target_flow.keys():
            flow_tp_sum+= abs(res[key]['flow_series'][1]-target_flow[key])
            # level_tp_sum+= abs(uplevel[key][len(uplevel[key])-1]-uplevel[key][len(uplevel[key])-2])
        # if flow_tp_sum<= 5:
        #     R = 0.0001
        #     print('控制动作权重系数已更新！')


        # 更新
        res_b = res
        intake_b = intake
        project_b = project
        deltak_b = deltak
        target_Type = tp_type
        # 增加时间间隔
        current_time += time_increment
        end_time_count += time_increment
        counter += 1

    # 输出结果
    writeOutput(project_b, uplevel, downlevel, flowseries)


