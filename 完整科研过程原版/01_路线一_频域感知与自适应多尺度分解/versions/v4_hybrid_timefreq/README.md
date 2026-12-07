# v4_hybrid_timefreq

路线一第四阶段由可训练的时域分支和冻结的全带宽 v3 分支组成。实验在每个数据集与步长组合上使用共享验证协议混合原版 DLinear、时域和频域预测。

- `predict_temporal(x)` 输出用训练段 MSE 拟合的时域预测。
- `load_spectral(state_dict, source_seed=...)` 装载已核验的 v3 `full` 检查点，保留训练段选择的物理周期。第四阶段训练与推理均冻结其参数。
- `predict_spectral(x)` 输出该检查点的完整 v3 预测。`components(x)` 按时域、频域顺序返回两项，形状均为 `[批量, 预测步, 通道]`。
- `forward(x)` 默认给出两项等权平均。共享运行器使用检查点对应的验证门控配置，并通过原始 DLinear 实例执行精确回退。
- `single_scale` 仅将时域尺度固定为 25。 `no_cross_lag` 去掉低秩跨通道项。 `temporal_only` 和 `spectral_only` 直接输出对应分支。

归档或移植时保留同级 `v3_coherence_decomp/model.py`。检查点保存 v3 权重、物理周期和来源种子。共享运行器同时负责记录原始检查点的 SHA-256。

[模型配置](config.json) · [第四阶段验证报告](../../docs/04_v4终局融合突破与全链路总结.md)
