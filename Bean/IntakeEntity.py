'''
    分水口实体类_用于构建工程拓扑结构
'''
from typing import List

from Bean.Entity import Entity
from dataclasses import dataclass

@dataclass
class IntakeEntity(Entity):

    # 设计分水流量
    flow_design: float

    # 分水口取水流量序列
    intake_FlowSeries: List[float]

    # 输水时滞时间至初始状态的流量
    ini_intakeDelay: float

    # 构造函数设计
    def __init__(self, id, name, entityType, flow_design, intake_FlowSeries, ini_intakeDelay):
        super().__init__(id, name, entityType)
        self.flow_design = flow_design
        self.intake_FlowSeries = intake_FlowSeries
        self.ini_intakeDelay = ini_intakeDelay

    def clean(self):
        '''
        清空节制闸过流流量序列缓存
        清空节制闸开度序列缓存
        :return:
        '''
        self.flow_design.clear()
        self.intake_FlowSeries.clear()
        self.ini_intakeDelay.clear()

