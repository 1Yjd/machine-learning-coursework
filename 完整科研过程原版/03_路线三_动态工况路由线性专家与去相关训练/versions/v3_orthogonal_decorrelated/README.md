# v3_orthogonal_decorrelated

从服务器项目根执行。GPU 编号可用 2 或 3，绑定与内存规则由共享运行器复查。

~~~bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 \
  /home/jdyuan/.conda/envs/minions/bin/python shared_benchmark/stage3_runner.py train \
  --gpu 2 --method r3 --label r3_stage3_replay --seed 2021 --variant full --freq 0.01 --diff 0.01
~~~

省略数据筛选时训练全部 36 项。上例使用新的输出标签，避免覆盖封存权重。`--freq 0 --diff 0` 得到同一异构架构的时域监督列。FFT 和差分开销只在训练时出现。非零权重见共享验证选型锁。

[模型配置](config.json) · [共享协议](../../../shared_benchmark/第三阶段执行协议.md) · [验证损失系数回执](../../../shared_benchmark/stage3_objective_choice.json) · [结题报告](../../docs/03_完整实验分析与局限性讨论.md)
