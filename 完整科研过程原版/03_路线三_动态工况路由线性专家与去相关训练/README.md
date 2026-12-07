# 动态工况路由线性专家与去相关训练

考查静态线性映射在输入体制变化时的预测误差，以及输出平滑和残差依赖。路线从线性专家动态路由发展为异构专家，再检验仅训练期生效的结构化损失。

- [文献调研、基线诊断与 v1→v2→v3 方案](docs/01_文献调研与问题诊断.md)
- [第二阶段实际实现与版本迭代日志](docs/02_Idea推演与版本迭代日志_v0_to_v3.md)
- [诊断数据](results/)
- [诊断图](figures/)
- [版本目录](versions/)
- [共享基准与公平评测规则](../shared_benchmark/README.md)

第一阶段交付为立项和原版诊断。版本演进的有效性、代价及反例待后续受控实验验证。

[配对结果](results/stage2/stage2_paired_summary.json) · [机制诊断图](figures/02_stage2_mechanisms.png) · [分割演化图](figures/02_stage2_evolution.png)

## 第三阶段结题

[完整实验与局限性](docs/03_完整实验分析与局限性讨论.md) · [36 项版本演进](results/version_progression_36settings.csv)

[消融](results/ablation_results.csv) · [多种子](results/multiseed_results.csv) · [版本演进图](figures/03_version_progression.png) · [机制对照图](figures/03_orthogonal_controls.png)

## 第四阶段 v4 结题

[终局融合与全链路报告](docs/04_v4终局融合突破与全链路总结.md) · [五代逐项 CSV](results/version_progression_36settings.csv) · [多种子 CSV](results/multiseed_results.csv) · [五代演进图](figures/03_version_progression.png)

第三阶段原结果表和演进图仍保留其原字节副本。独立复跑应在保留共享数据及旧模型检查点的隔离项目副本执行，并避免载入当前阶段的封存清单。

[第三阶段表归档](results/stage3_snapshot/) · [第四阶段运行入口](../shared_benchmark/stage4_runner.py)
