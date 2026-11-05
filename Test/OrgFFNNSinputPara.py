"""
整理FFNNS模型入参
"""
import openpyxl
import pandas as pd



# 读取数据
df = pd.read_excel('../data/参数拟合工作表new.xlsx',sheet_name='new_sheet_filtered')

# 获取默认值索引
df_2 = pd.read_excel('../data/参数拟合工作表new.xlsx', sheet_name='canal_default')
canal_def = {}
for i in range(0,len(df_2)):
    tp = {'qin': df_2.iloc[i, 1], 'H': df_2.iloc[i, 2], 'qd': df_2.iloc[i, 3], 'deltaQ_out': df_2.iloc[i, 4],
          'qunb': df_2.iloc[i, 5], 'deltaQ': df_2.iloc[i, 6]}
    canal_def[str(df_2.iloc[i,0])] = tp

# 过滤掉不对的数据
ini_write = []
for i in range(len(df)):
    despace = str(df.iloc[i,6]).split(',')
    # if int(df.iloc[i,11]) == int(despace[0]) or int(df.iloc[i,11]) == int(despace[1]):
    #     pass
    # else:
    tp_dict = {}
    tp_dict['target'] = str(df.iloc[i,7])
    tp_dict['As'] = str(df.iloc[i,11])
    tp_target = str(df.iloc[i, 0]).split(',')
    tp_value = str(df.iloc[i, 2]).split(',')
    for j in range(len(tp_target)):
        if tp_target[j] == 'qunb':
            tp_dict['qunb'] = tp_value[j]
            tp_dict['deltaQ_'] = tp_value[j + 1]
        else:
            tp_dict[tp_target[j]] = tp_value[j]
        tp_dict['H'] = df.iloc[i, 13]
    ini_write.append(tp_dict)
# 按顺序整理结果
for var in ini_write:
    dict_tp = var
    if 'qunb' not in dict_tp.keys():
        dict_tp['qunb'] = canal_def[dict_tp['target']]['qunb']
    if 'qin' not in dict_tp.keys():
        dict_tp['qin'] = canal_def[dict_tp['target']]['qin']
    if 'H' not in dict_tp.keys():
        dict_tp['H'] = canal_def[dict_tp['target']]['H']
    if 'deltaQ_out' not in dict_tp.keys():
        dict_tp['deltaQ_out'] = canal_def[dict_tp['target']]['deltaQ_out']
    if 'qd' not in dict_tp.keys():
        dict_tp['qd'] = canal_def[dict_tp['target']]['qd']
    if 'deltaQ' not in dict_tp.keys():
        dict_tp['deltaQ'] = canal_def[dict_tp['target']]['deltaQ']
# 整理结果并写入
puyang_list=[]
gangtou_list =[]
xihei_list = []
puhe_list = []
beiyishui_list = []
for var in ini_write:
    tp_list = []
    tp_list.append(var['qin'])
    tp_list.append(var['H'])
    tp_list.append(var['qd'])
    tp_list.append(var['deltaQ_out'])
    tp_list.append(var['qunb'])
    tp_list.append(var['deltaQ'])
    tp_list.append(var['As'])
    if var['target'] == 'JZZ55-蒲阳河倒虹吸出口节制闸,JZZ56-岗头隧洞进口节制闸,JZZ56-岗头隧洞进口节制闸':
        puyang_list.append(tp_list)
    elif var['target'] == 'JZZ56-岗头隧洞进口节制闸,JZZ57-西黑山节制闸,JZZ57-西黑山节制闸':
        gangtou_list.append(tp_list)
    elif var['target'] == 'JZZ57-西黑山节制闸,JZZ58-瀑河倒虹吸出口节制闸,JZZ58-瀑河倒虹吸出口节制闸':
        xihei_list.append(tp_list)
    elif var['target'] == 'JZZ58-瀑河倒虹吸出口节制闸,JZZ59-北易水倒虹吸出口节制闸,JZZ59-北易水倒虹吸出口节制闸':
        puhe_list.append(tp_list)
    elif var['target'] == 'JZZ59-北易水倒虹吸出口节制闸,JZZ60-坟庄河倒虹吸出口节制闸,JZZ60-坟庄河倒虹吸出口节制闸':
        beiyishui_list.append(tp_list)
# 分别写入结果
# 定义列表及其对应的工作表名称
lists_to_sheets = {
    'puyang_list': puyang_list,
    'gangtou_list': gangtou_list,
    'xihei_list': xihei_list,
    'puhe_list': puhe_list,
    'beiyishui_list': beiyishui_list
}

# 加载现有的 Excel 文件
file_path = '../data/模型训练数据集.xlsx'  # 替换为你的文件路径
try:
    wb = openpyxl.load_workbook(file_path)
except FileNotFoundError:
    print(f"文件 {file_path} 不存在，请确保文件路径正确。")
    exit()

# 遍历每个列表并写入对应的工作表
for sheet_name, data_list in lists_to_sheets.items():
    # 检查工作表是否已经存在
    if sheet_name in wb.sheetnames:
        print(f"工作表 '{sheet_name}' 已存在，跳过创建。")
        continue

    # 创建一个新的工作表
    ws = wb.create_sheet(title=sheet_name)

    # 写入表头
    headers = ['qin', 'H', 'qd', 'deltaQ_out', 'qunb', 'deltaQ', 'As']
    ws.append(headers)

    # 写入数据
    for row in data_list:
        ws.append(row)

# 保存文件
wb.save(file_path)

print(f"数据已成功写入现有 Excel 文件 '{file_path}'")



