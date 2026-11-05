"""
处理数据
"""
import pandas as pd

df = pd.read_excel('../data/模型训练数据集.xlsx',sheet_name = '多项式')

tp_dic = {}
for i in range(0,len(df)):
    if df.iloc[i][1] in tp_dic.keys():
         tp = tp_dic[df.iloc[i][1]]
         tp[df.iloc[i][0]] = df.iloc[i][2]
    else:
        tp_dic[df.iloc[i][1]] = {df.iloc[i][0]: df.iloc[i][2]}

# 组织重新写入
re_list = []
for key in tp_dic.keys():
    tp = tp_dic[key]
    if len(tp) == 1:
        continue
    for key2 in tp.keys():
        re_list.append([key2, key, tp[key2]])

# 写入
headers = ['x','y','z']

# 写入结果
df_w = pd.DataFrame(re_list, columns=headers)
# 写入到定义的sheet
# 使用 ExcelWriter 以追加模式写入新的工作表
with pd.ExcelWriter('../data/new.xlsx', engine='openpyxl', mode='a') as writer:
    df_w.to_excel(writer, sheet_name='new_sheet0429', index=False)