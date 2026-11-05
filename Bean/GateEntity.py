'''
    节制闸实体类_用于构建工程拓扑结构
'''
from typing import List
from Bean.Entity import Entity
from dataclasses import dataclass

@dataclass
class GateEntity(Entity):

    # 节制闸设计过流流量
    designflow: float

    # 闸前目标水位
    level_Target: float

    # 节制闸加大过流流量
    enlargeflow: float

    # 节制闸设计最大开度
    enlargeopenness: float

    # 节制闸过流系数
    m: List[float]

    # 节制闸过流流量序列
    flowseries: List[float]

    # 节制闸开度序列
    openingsequence: List[float]

    # 节制闸过流系数_二次
    formula_coefficients: List[float]

    # 节制闸闸前水位约束
    level_limit: List[List[float]]

    # 节制闸闸前水位序列
    level_Upstream: List[float]

    # 节制闸闸后水位序列
    level_Downstream: List[float]

    # 节制闸过流能力约束
    flow_limit: List[List[float]]

    # 输水时滞时间至初始状态的流量
    ini_FlowDelay: List[float]

    # 初始时刻前一时刻的水位
    ini_LevelDelay: float

    # 节点类型
    nodeType: str


    # 定义构造函数
    def __init__(self, id, name, entityType, designflow, level_Target, enlargeflow, enlargeopenness
                 , m: List[float], flowseries: List[float], openingsequence: List[float],
                 formula_coefficients: List[float], level_limit: List[List[float]], level_Upstream: List[float],
                 level_Downstream: List[float], flow_limit: List[List[float]], ini_FlowDelay: List[float],
                 ini_LevelDelay: float, nodeType: str):
        super().__init__(id, name, entityType)
        self.designflow = designflow
        self.level_Target = level_Target
        self.enlargeflow = enlargeflow
        self.enlargeopenness = enlargeopenness
        self.flowseries = flowseries
        self.openingsequence = openingsequence
        self.formula_coefficients = formula_coefficients
        self.level_limit = level_limit
        self.level_Upstream = level_Upstream
        self.level_Downstream = level_Downstream
        self.flow_limit = flow_limit
        self.ini_FlowDelay = ini_FlowDelay
        self.ini_LevelDelay = ini_LevelDelay
        self.nodeType = nodeType
        self.m = m




    def clean(self):
        '''
        清空节制闸过流流量序列缓存
        清空节制闸开度序列缓存
        :return:
        '''
        self.designflow.clear()
        self.level_Target.clear()
        self.enlargeflow.clear()
        self.enlargeopenness.clear()
        self.flowseries.clear()
        self.openingsequence.clear()
        self.formula_coefficients.clear()
        self.level_limit.clear()
        self.level_Upstream.clear()
        self.level_Downstream.clear()
        self.flow_limit.clear()
        self.ini_FlowDelay.clear()
        self.ini_LevelDelay.clear()
        self.m.clear()


    def gate_flowCalculate(self,e: float, H: float):
        if not self.formula_coefficients:
            y = self.m[0] * pow(e / H, self.m[1])
        else:
            y = self.formula_coefficients[0] * pow(e / H, 2) + self.openingsequence[1] * (e / H) + self.openingsequence[2]