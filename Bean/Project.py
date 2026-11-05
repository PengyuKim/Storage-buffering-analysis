'''
    调度/控制方案初始化（存储实体、计算顺序、计算模式等）
'''
from typing import List, Dict

from ZhongxianProject_Storage.Bean.CanalEntity import CanalEntity
from ZhongxianProject_Storage.Bean.GateEntity import GateEntity
from ZhongxianProject_Storage.Bean.IntakeEntity import IntakeEntity
from ZhongxianProject_Storage.Util.EntityType import EntityType
from dataclasses import dataclass

@dataclass
class Project:

    # 方案开始时间
    begtm: str

    # 方案结束时间
    edtm: str

    # 方案时间步长（模拟步长）
    timestep: int

    # 控制时间步长
    contimestep: int

    # 目标函数步长
    tartimestep: int

    # 按时间步长划分存在的时刻集合（len(time_range) = timestepsize+1）
    time_range: List[str]

    # 方案时段数量
    timestepsize: int

    # 渠段实体集合
    canalEntitys: List[CanalEntity]

    # 节制闸实体集合
    gateEntitys: List[GateEntity]

    # 分水口实体集合
    intakeEntitys: List[IntakeEntity]

    # 空间拓扑结果索引字典
    canalMap: Dict[str,CanalEntity]

    # 渠段计算顺序
    calSequence: List[str]



    def seekEntityByName(self, name: str, Type: EntityType):
        '''
        根据实体名称查找实体
        :param Type: 实体类型
        :param name: 实体名称
        :return:   实体
        '''
        if Type == EntityType.CANAL:
            for entity in self.canalEntitys:
                if entity.name == name:
                    return entity
        elif Type == EntityType.GATE:
            for entity in self.gateEntitys:
                if entity.name == name:
                    return entity
        elif Type == EntityType.INTAKE:
            for entity in self.intakeEntitys:
                if entity.name == name:
                    return entity


    def seekEntityById(self, id: str, Type: EntityType):
        '''
        根据id查找实体
        :param Type:实体类型
        :param id: 实体id
        :return: 实体
        '''
        if Type == EntityType.CANAL:
            for entity in self.canalEntitys:
                if entity.id == id:
                    return entity
        elif Type == EntityType.GATE:
            for entity in self.gateEntitys:
                if entity.id == id:
                    return entity

        elif Type == EntityType.INTAKE:
            for entity in self.intakeEntitys:
                if entity.id == id:
                    return entity

    def clear_all_entity_lists(self):
        """
        清空渠段实体集合、节制闸实体集合和分水口实体集合中所有实体的列表类型变量
        """
        for canal in self.canalEntitys:
            canal.clean()
        for gate in self.gateEntitys:
            gate.clean()
        for intake in self.intakeEntitys:
            intake.clean()




