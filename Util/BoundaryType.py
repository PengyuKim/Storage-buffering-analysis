'''
边界类型及赋值类
'''


class BoundaryType:



    # 节制闸过流能力
    gate_FlowLimit: int = 281501

    # 节制闸闸前水位约束
    gate_UpLevelLimit: int = 281502

    # 分水口取水流量序列
    intake_flowSeries: int = 281503

    # 上游水位边界条件
    boundary_Level: int = 281504

    # 下游水位边界条件
    boundary_DLevel: int = 281511

    # 初始状态边界_流量
    boundary_IniFlow: int = 281505

    # 初始状态边界_水位
    boundary_IniLevel: int = 281506

    # 输水延迟流量
    boundary_DelayFlow: int = 281507

    # 输水延迟水位
    boundary_DelayLevel: int = 281508

    # 分水延迟流量
    boundary_DelayIntake: int = 281509

    # 下游边界流量呢
    boundary_Flow: int = 281510

