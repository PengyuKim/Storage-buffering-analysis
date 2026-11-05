# 两子系统规模均衡划分

参考 Ocampo-Martinez、Bovo和Puig (2011)：Partitioning approach oriented to the decentralised predictive control of large-scale systems，Journal of Process Control 21(5):775–786，DOI https://doi.org/10.1016/j.jprocont.2010.12.005 。

这是该论文“规模均衡、减少跨区连接”思想在串联渠道中的适配，不是原文完整算法复现。固定两个非空连续子系统时，每种方案都只有一条跨区边，故枚举全部单边界位置，再按最大局部控制变量数、两组规模差、靠上游位置依次选优。不能据此声称最小化了水力耦合或实测计算时间。

负荷代理为 n_u,m = N_c × 本地参与优化的闸门流量序列数量。共享闸门的两个变量副本分别计入两个子问题；固定闸门按现有 FlexibleDADMMControlTest._is_fixed_copy 的最下游所有者规则处理。只统计控制变量，不统计辅助变量或约束。

## 运行
在 ZhongxianProject_Storage 根目录运行：

```powershell
python Util/load_balanced_partition/partition_two_subsystems.py
```

默认读取 data/MPC_C1/flexible_admm_config.json（当前是工况2），只生成两个子系统。输出位于 data/load_balanced_partition。依赖 Python >=3.8 和 openpyxl。不调用CVXPY、MOSEK或水动力模型。

可指定工作空间内另一份配置：

```powershell
python Util/load_balanced_partition/partition_two_subsystems.py --config "配置路径" --data-directory "对应模型与输入所在目录" --output-dir "data/load_balanced_partition/另一次运行"
```

## 输出
- partition_summary.txt：中文结果摘要。
- partition_result.json：方法、来源校验码、最优结果和并列方案。
- candidate_partitions.csv：所有候选边界的两个局部规模。
- canal_assignment.csv：逐渠段归属及正文渠池编号。
- flexible_admm_config_two_subsystems.json：继承源控制配置、替换subsystems和本机data_directory的配置副本。

输入模型包含13个渠段。正文绘图所用12个渠池从JZZ49-JZZ50开始。脚本保留上游JZZ48-JZZ49，不因其未列入正文12池图而删除其计算负荷。--paper-first-canal只影响显示编号，不影响优化或分区。全部读写路径被限制在当前工作空间内。

输出配置可传入 Test/FlexibleDADMMMPCControlTest.py 的 --config 参数，但本脚本不会启动控制仿真。新方案是否更快、精度如何，仍需后续控制实验检验。再次运行只更新本输出目录中的同名结果，不改原始配置、模型、输入或已有仿真结果。
