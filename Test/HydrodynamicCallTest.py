'''
调用水动力计算并率定特征参数测试
'''
import os
import shutil
import pandas as pd
from Util.HydrodynamicUtil import orgModelPara, hydroCal, orgModelResult


def SingleParaFitting(typeid, target_id, value, div_id, T, Ts, As_bounds
                      , reTop, levelBoundary, flowBoundary, intakeIds):
    """
    单一参数拟合方法
    :param typeid: 拟合类型
    :param target_id: 拟合渠池
    :param value: 变量值
    :param div_id: 分水口
    :param T : T取值范围
    :param Ts: Ts
    :param As_bounds: As取值范围
    :param reTop: 结果取值列头
    :param levelBoundary: 水位边界
    :param flowBoundary: 流量边界
    :param intakeIds: 分水口修改id
    """
    # 删除原文件
    tp_filepath = '../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt'
    tp_gatepath = '../data/hydrodynamic/INPUTFILE/SluiceGate_BY.txt'
    tp_boupath = '../data/hydrodynamic/INPUTFILE/BOUNDARY.txt'
    tp_inipath = '../data/hydrodynamic/INPUTFILE/INITIAL_STATUS.txt'
    if os.path.exists(tp_filepath):
        os.remove(tp_filepath)
        os.remove(tp_gatepath)
        os.remove(tp_boupath)
        os.remove(tp_inipath)
        print(f"已删除文件: {tp_filepath}")
        print(f"已删除文件: {tp_gatepath}")
        print(f"已删除文件: {tp_boupath}")
        print(f"已删除文件: {tp_inipath}")
    else:
        print(f"文件 {tp_filepath} 不存在，无需删除。")
        print(f"文件 {tp_gatepath} 不存在，无需删除。")
        print(f"文件 {tp_boupath} 不存在，无需删除。")
        print(f"文件 {tp_inipath} 不存在，无需删除。")
    # 粘贴新文件
    shutil.copy2('../data/典型工况/INPUTFILE/SideOutFlow_BY.txt', tp_filepath)
    shutil.copy2('../data/典型工况/INPUTFILE/SluiceGate_BY.txt', tp_gatepath)
    shutil.copy2('../data/典型工况/INPUTFILE/BOUNDARY.txt', tp_boupath)
    shutil.copy2('../data/典型工况/INPUTFILE/INITIAL_STATUS.txt', tp_inipath)

    # 调用水动力更改输入参数方法
    orgModelPara(target_id, typeid, value, div_id, levelBoundary, flowBoundary, intakeIds)

    # 调用模型计算EXE（不会变）
    monitor_file_path = '/data/hydrodynamic/OUTPUTFILE/_result(COM).csv'
    hydroCal('D:\Files\pyworkspace\pythonProject\data\hydrodynamic\Hydrodynamic_model.exe', monitor_file_path)

    # 设置工作目录为 EXE 文件所在目录（不会变）
    working_directory = os.path.dirname('D:\Files\pyworkspace\pythonProject\Test\HydrodynamicCallTest.py')
    os.chdir(working_directory)

    # 读取CSV文件（不会变了）
    df = pd.read_csv('../data/hydrodynamic/OUTPUTFILE/_result(COM).csv'
                     , encoding='gbk', header=[0,1])
    # 整理数据（不会变了）
    q_up = df[(reTop[0],'Q')]
    q_down = df[(reTop[1], 'Q')]
    level = df[(reTop[2], 'Zup')]

    # 读取分水流量数据（不会变）
    intakeflow = []
    with open('../data/hydrodynamic/INPUTFILE/SideOutFlow_BY.txt', 'r', encoding='ansi') as file:
        lines = file.readlines()
    if pd.isnull(div_id):
        intakeflow = [0] * (len(lines) - 1)
    else:

        tp_target = lines[0].strip().split('\t')
        column_index = 0  # 对应列标题
        for i in range(0, len(tp_target)):  # 寻找目标渠池对应的排序
            if tp_target[i] == div_id:
                column_index = i
        for i in range(1, len(lines)):
            intakeflow.append(float(lines[i].split('\t')[column_index]))

    # 提取对应时间步长的值
    intakeflowre = []
    for i in range(0,len(intakeflow)):
        if i%Ts == 0:
            intakeflowre.append(intakeflow[i])

    # 组织结果并存储（不会变了）
    value = orgModelResult(q_up,q_down,level,T,Ts,intakeflowre,As_bounds)

    return value




def print_fitting_results(sum_value):
    for result in sum_value:
        print(result[0], end='\t')
        print(result[1], end='\t')
        print(result[2], end='\n')


# 读取数据
df = pd.read_excel('../data/参数拟合工作表new.xlsx', sheet_name='new_sheet0429')
sum_value = []
# 循环拟合参数并存储
try:
    for i in range(len(df)):
        print(f'第{i}次模拟计算', end='\n')
        typeid = [str(var) for var in str(df.at[i, '拟合类型']).split(',')]
        target_id = [str(var) for var in str(df.at[i, '拟合标识']).split(',')]
        div_id = df.at[i, '分水口']
        Ts = df.at[i, 'Ts']
        value_re = [float(var) for var in str(df.at[i, '变量值']).split(',')]
        T_re = [int(var) for var in str(df.at[i, 'T取值范围']).split(',')]
        AsBounds = [float(var) for var in str(df.at[i, 'As取值范围']).split(',')]
        reTop = [str(var) for var in str(df.at[i, '结果取值列头']).split(',')]
        levelBoundary = [float(var) for var in str(df.at[i, 'H取值范围']).split(',')]
        flowBoundary = [float(var) for var in str(df.at[i, 'Q取值范围']).split(',')]
        intakeIds = [str(var) for var in str(df.at[i, '分水口序列id']).split(',')]
        value = SingleParaFitting(typeid, target_id, value_re, div_id, T_re, int(Ts)
                                  , AsBounds, reTop, levelBoundary, flowBoundary, intakeIds)
        sum_value.append(value)
except Exception as e:
    print(f"模拟计算失败，错误信息：{e}")
    # 输出已有拟合结果
    print_fitting_results(sum_value)

else:
    # 输出拟合结果
    print_fitting_results(sum_value)