'''
    明渠实体__用于构建工程拓扑结构
'''
from typing import List

from Bean.GateEntity import GateEntity
from Bean.IntakeEntity import IntakeEntity
from Bean.Entity import Entity
from dataclasses import dataclass

@dataclass
class CanalEntity(Entity):

    # 回水区面积
    As: float

    # 输水滞时
    T_d: float

    # 渠段上游工程实体
    upEntity: GateEntity

    # 渠段下游工程实体
    downEntity: GateEntity

    # 水头差曲线系数
    formula_level: List[float]

    # 分水口实体
    intakeEntitys: List[IntakeEntity]

    # 渠段退水闸实体
    releaseEntitys: List[Entity]

    # 渠段蓄量序列
    storageseries: List[float]

    # 上游默认扰动流量
    updisbur_def: float

    # 下游默认扰动流量
    dndisbur_def: float

    # 设计构造函数
    def __init__(self, id ,name, entityType, As, T_d, upEntity, downEntity, formula_level, intakeEntitys
                 , releaseEntitys, storageseries, updisbur_def, dndisbur_def):
        super().__init__(id ,name, entityType)
        self.As = As
        self.T_d = T_d
        self.upEntity = upEntity
        self.downEntity = downEntity
        self.formula_level = formula_level
        self.intakeEntitys = intakeEntitys
        self.releaseEntitys = releaseEntitys
        self.storageseries = storageseries
        self.updisbur_def = updisbur_def
        self.dndisbur_def = dndisbur_def





    def clean(self):
        '''
        渠池实体计算结果缓存清理
        :return:
        '''
        self.As.clear()
        self.T_d.clear()
        self.formula_level.clear()
        self.intakeEntitys.clear()
        self.releaseEntitys.clear()
        self.storageseries.clear()
        self.updisbur_def.clear()
        self.dndisbur_def.clear()



    def get_UpLevel(self,x_inflow:float,y_dlevel: float):
        '''
        渠池上游流量、下游水位计算渠池上游水位
        :param x_inflow:
        :param x:
        :return:
        '''
        y = y_dlevel+0.2
        return y

