# DLinear 多变量长期预测复现

[第二轮优化报告](structured_forecast/第二轮优化报告.md) 包含 36 项标准测试、后续 ETT 验证和等权融合结果。

[优化研究报告](优化研究报告.md) 收录冻结模型的滚动误差校正、36 项消融、三种子多尺度对照及复跑方法。

实验范围为论文表 2 的 DLinear 一列，覆盖 9 个数据集、每个 4 个预测长度。随机种子为 2021。ILI 的输入长度为 104 周，预测 24、36、48、60 周。其他数据集均输入 336 个采样点，预测 96、192、336、720 个采样点，各数据集的采样间隔不同。

[36 项测试结果与论文对照](main_table_results.csv) 中的 delta_MSE、delta_MAE 为本机值减论文值。每行报告一个数据集、一个预测长度和全部测试窗口的结果。[论文表 2](https://arxiv.org/pdf/2205.13504)

## 运行与核验

ETTh1 的四项使用作者训练入口。其余 32 项从作者脚本逐项读取学习率、批大小及预测长度，直接调用原版 DLinear 类。训练循环将标准化数据放到 GPU 上按窗口取批，采用 Adam、最多 10 轮、验证集早停耐心值 3。每轮保留验证损失，以验证集选择权重。最终测试按批累加平方误差和绝对误差。每个新增配置的 main_table 子目录内保存 checkpoint.pth 和 result.json，后者记录参数、验证曲线、测试指标、运行时间和 PyTorch 张量峰值显存。

在项目目录使用 PowerShell 执行。第二条命令会跳过已有 result.json 的配置，第三条独立加载全部 36 份权重，使用作者的测试数据类重算所有测试窗口的 MSE、MAE，通过数值核对后生成汇总 CSV。

~~~powershell
$python = 'E:\Users\anaconda3\envs\smart-ship\python.exe'
& $python .\run_main_table.py
& $python .\verify_main_table.py
~~~

ETT 数据取自 [ETDataset](https://github.com/zhouhaoyi/ETDataset)，其余五份 CSV 取自 [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library)。本地九份文件的 SHA-256 已记录在 dataset_hashes.csv。

## ETTh1 四项基线

按作者多变量预测脚本完成 ETTh1 的四个预测长度。每项读取过去 336 小时的 7 个变量，分别训练一个模型。数据按时间切分，只用训练段拟合标准化参数。表中均为标准化尺度下的测试误差。

| 预测长度（小时） | 测试窗口 | 论文 MSE | 本机 MSE | 论文 MAE | 本机 MAE | 耗时（秒） | 张量峰值显存（MiB） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 | 2785 | 0.375 | 0.384144 | 0.399 | 0.404713 | 36.91 | 19.92 |
| 192 | 2689 | 0.405 | 0.443487 | 0.416 | 0.449925 | 25.86 | 21.66 |
| 336 | 2545 | 0.439 | 0.446925 | 0.443 | 0.448371 | 36.70 | 24.27 |
| 720 | 2161 | 0.472 | 0.504245 | 0.490 | 0.514578 | 31.80 | 31.54 |

随机种子为 2021，批大小为 32，初始学习率为 0.005。四项都使用共享线性层、长度 25 的移动平均窗口及 FP32，各自按验证集损失选择权重。使用原始 CSV、训练段统计量和保存的预测独立重算，四项的 MSE 与 MAE 均与对应日志一致（绝对误差在 0.000002 内）。

本机 GPU 为 RTX 4060。耗时从进入官方训练入口计至完成测试输出。显存记录为 PyTorch 张量峰值，驱动、CUDA 上下文和缓存还会占用显存。表中为每个设置单次运行的结果。

## 在本机复跑

在本目录的 PowerShell 中执行以下命令。脚本默认使用本机已有的 smart-ship 环境，也可以通过 -Python 指定其他解释器。重复运行会更新同一配置的日志、权重和预测文件。

~~~powershell
foreach ($h in 96,192,336,720) { .\run_baseline.ps1 -Horizon $h }
~~~

Python 3.10.18，PyTorch 2.9.0+cu130，NumPy 1.26.4，pandas 2.3.3，scikit-learn 1.7.2，matplotlib 3.9.4。使用官方训练入口与原版模型，沿用作者 ETTh1 脚本的对应参数，将加载进程数设为 0 以适配 Windows。作者依赖表指定 PyTorch 1.9.0，本次使用上述本机环境。

## 文件

- baseline.log（96 小时）和 baseline_192.log、baseline_336.log、baseline_720.log 分别保存完整启动参数、每轮损失、最终测试误差、耗时和显存统计。
- LTSF-Linear/checkpoints 下的 checkpoint.pth 为验证集选出的模型。
- LTSF-Linear/results 下的 pred.npy 为测试集预测，形状为测试窗口数 × 预测长度 × 7。
- LTSF-Linear/test_results 下的 PDF 为作者程序输出的真实值与预测值对比图。

## 来源

[原论文，表 2](https://arxiv.org/pdf/2205.13504) · [作者代码的固定版本](https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6) · [ETTh1 原始数据](https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv)

本地 CSV 的 SHA-256 为 F18DE3AD269CEF59BB07B5438D79BB3042D3BE49BDEECF01C1CD6D29695EE066。


