# 变量交互与低秩门控跨通道耦合

考查原版通道独立预测留下的跨变量信息及负迁移风险。路线从共享聚合瓶颈发展为门控残差保护，再检验含滞后对齐的异步交互。

- [文献调研、基线诊断与 v1→v2→v3 方案](docs/01_文献调研与问题诊断.md)
- [诊断数据](results/)
- [诊断图](figures/)
- [版本目录](versions/)
- [共享基准与公平评测规则](../shared_benchmark/README.md)

第一阶段交付为立项和原版诊断。版本演进的有效性、代价及反例待后续受控实验验证。

## 第二阶段

- [v0 到 v3 的设计、验证证据与迭代记录](docs/02_Idea推演与版本迭代日志_v0_to_v3.md)
- [v1 保留相位的秩四通信](versions/v1_lowrank/model.py) · [v2 外推稳定性保护](versions/v2_protected/model.py)
- [36 个任务的训练校准分割和收益分布](results/stage2_training_calibration_summary.csv) · [相位、边界与门控的 CPU 检查](results/stage2_cpu_checks.txt)

[配对结果](results/stage2/stage2_paired_summary.json) · [机制诊断图](figures/02_stage2_mechanisms.png) · [分割演化图](figures/02_stage2_evolution.png)

## 第三阶段

- [完整实验分析与局限性讨论](docs/03_完整实验分析与局限性讨论.md)
- [带局部去均值和有限时滞的秩四残差模型](versions/v3_lag_stabilized/model.py) · [配置与对照定义](versions/v3_lag_stabilized/config.json)
- [已知时滞、共同周期对照及通道扩展性](figures/03_mechanism_checks.png) · [训练内时滞分组](results/stage3_training_lag_groups.csv)

## 第三阶段结题

[完整实验与局限性](docs/03_完整实验分析与局限性讨论.md) · [36 项版本演进](results/version_progression_36settings.csv)

[消融](results/ablation_results.csv) · [多种子](results/multiseed_results.csv) · [版本演进图](figures/03_version_progression.png) · [机制对照图](figures/03_orthogonal_controls.png)

## 第四阶段 v4 结题

[终局融合与全链路报告](docs/04_v4终局融合突破与全链路总结.md) · [五代逐项 CSV](results/version_progression_36settings.csv) · [多种子 CSV](results/multiseed_results.csv) · [五代演进图](figures/03_version_progression.png)

第三阶段原结果表和演进图仍保留其原字节副本。独立复跑应在保留共享数据及旧模型检查点的隔离项目副本执行，并避免载入当前阶段的封存清单。

[第三阶段表归档](results/stage3_snapshot/) · [第四阶段运行入口](../shared_benchmark/stage4_runner.py)
