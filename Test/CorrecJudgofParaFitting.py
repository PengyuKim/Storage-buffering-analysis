"""
参数拟合正确性判断
"""
import pandas as pd


# 读取数据
df = pd.read_excel("../data/参数拟合工作表new.xlsx",sheet_name='new_sheet')

valid_rows = []
valid_rows_re = []

# 循环判断数据
for i in range(len(df)):
    despace = df.iloc[i,6].split(',')
    re_tp = df.iloc[i]
    if int(df.iloc[i,11]) == int(despace[0]) or int(df.iloc[i,11]) == int(despace[1]):
        valid_rows.append(df.iloc[i])
    elif int(re_tp[12]) != 12 and int(re_tp[12]) != 4 and int(re_tp[12]) != 6 and int(re_tp[12]) != 9 and int(re_tp[12]) != 6:
        pass
    else:
        valid_rows_re.append(df.iloc[i])

# valid_rows_re2 = []
# # # 循环判断时间段
# for i in range(len(valid_rows_re)):
#     re_tp = valid_rows_re[i]
#     if int(re_tp[12]) != 12 and int(re_tp[12]) != 4 and int(re_tp[12]) != 6 and int(re_tp[12]) != 9 and int(re_tp[12]) != 6:
#         if re_tp[7] == 'JZZ55-蒲阳河倒虹吸出口节制闸,JZZ56-岗头隧洞进口节制闸,JZZ56-岗头隧洞进口节制闸':
#             re_tp.iloc[4] = '12'
#         elif re_tp[7] == 'JZZ56-岗头隧洞进口节制闸,JZZ57-西黑山节制闸,JZZ57-西黑山节制闸':
#             re_tp.iloc[4] = '4'
#         elif re_tp[7] == 'JZZ57-西黑山节制闸,JZZ58-瀑河倒虹吸出口节制闸,JZZ58-瀑河倒虹吸出口节制闸':
#             re_tp.iloc[4] = '6'
#         elif re_tp[7] == 'JZZ58-瀑河倒虹吸出口节制闸,JZZ59-北易水倒虹吸出口节制闸,JZZ59-北易水倒虹吸出口节制闸':
#             re_tp.iloc[4] = '9'
#         elif re_tp[7] == 'JZZ59-北易水倒虹吸出口节制闸,JZZ60-坟庄河倒虹吸出口节制闸,JZZ60-坟庄河倒虹吸出口节制闸':
#             re_tp.iloc[4] = '6'
#         valid_rows_re2.append(re_tp)



# 将符合条件的行转换为 DataFrame
new_df = pd.DataFrame(valid_rows_re)

# 写入到原文件的新 sheet 中
with pd.ExcelWriter("../data/参数拟合工作表new.xlsx", mode='a', engine='openpyxl') as writer:
    new_df.to_excel(writer, sheet_name='new_sheet_filtered', index=False)
