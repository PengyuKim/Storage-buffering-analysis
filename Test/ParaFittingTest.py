'''
参数辨识设计测试类
'''
import pandas as pd
import numpy as np
from ZhongxianProject_Storage.Util.ParameterfitnessMethod import paraFitting, paraFittingGA

# 读取数据
data_series = pd.read_excel('../data/序列参数表.xlsx',sheet_name='序列值')
data_para = pd.read_excel('../data/序列参数表.xlsx',sheet_name='参数')
data_prepare = pd.read_excel('../data/序列参数表.xlsx',sheet_name='待处理数据')

# 获取模型参数
Q_np = np.array(data_series['Q'])
Q_out_np = np.array(data_series['Qout'])
L_np = np.array(data_series['L'])
Q_Dout_np = np.array(data_prepare['T48-界河退水闸'])
Q_Dout_npre = []
Q_Dout_npre.append(Q_Dout_np[0])

# 数据前处理
for i in range(0,len(Q_Dout_np)):
    if (i+1)%5 == 0:
        Q_Dout_npre.append(Q_Dout_np[i])

Q_Dout_npre2 = []
# for i in range(0,len(Q_Dout_npre)):
#     if i >= 85 and i <= 180:
#         Q_Dout_npre2.append(Q_Dout_npre[i])
for i in range(0,len(Q_out_np)):
    Q_out_np[i] = Q_out_np[i]+Q_Dout_npre[i]

# 数据类型转化
Ts = data_para['Ts'][0]
AsBounds = list()
tp_boundsAs = str(data_para['Asbounds'][0])
for i in tp_boundsAs.split(','):
    AsBounds.append(float(i))

tBounds = list()
tp_boundt = str(data_para['tbounds'][0])
for i in tp_boundt.split(','):
    tBounds.append(float(i))

T: int = int(tBounds[len(tBounds)-1])-1

# 调用模型开始计算
for t in tBounds:
    paraFitting(Ts,int(t),6,Q_np,Q_out_np,L_np,AsBounds)
# paraFitting(Ts,12,T,Q_np,Q_out_np,L_np,AsBounds,tBounds)
# paraFittingGA(Ts,12,T,Q_np,Q_out_np,L_np,AsBounds)


