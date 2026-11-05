'''
    工程实体父类_用于构建工程实体
'''
import enum

from Util.EntityType import EntityType
from dataclasses import dataclass

@dataclass()
class Entity:


    # id编号
    id: str

    # 名称
    name: str

    # 工程类型
    entityType: EntityType






    # 清除实体计算缓存方法
    def clean(self):
        '''
        清除实体内计算变量的缓存至
        :return:
        '''
        pass