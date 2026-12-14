# 本地 CPU 诊断样例

所有输入均在内存合成。模型使用种子 17 随机初始化，训练步数为 0。示例只验证执行、诊断和复查，无气象预报技能或分类精度结论。每次运行只构造一个样本，不下载任何数据或权重。

在工作区根目录执行下列 PowerShell 命令。将 `$python` 指向已安装 PyTorch 和 Torchvision 的解释器。本机 PINNS 环境的测试入口会在加载 PyTorch 前登记进程内动态库目录并加载 Pillow。

```powershell
$python = "$env:USERPROFILE\miniconda3\envs\PINNS\python.exe"
& $python -I -B tests/test_examples.py -v
& $python -I -B tests/test_examples.py --probe -v
& $python -I -B plugin/python/studio_runner.py --project examples/weather --config fault.json --preflight
& $python -I -B plugin/python/studio_runner.py --project examples/weather --config fault.json --run
& $python -I -B plugin/python/studio_runner.py --project examples/weather --config studio.json --run
```

前两条测试命令分别核对原生参考和开启采集后的结果。原生参考重复两次无钩子前向，再单独登记模块入口顺序。采集对照检查逐次调用顺序、参数量、类型、形状、有限值、非有限位置、已知依赖和首次可见异常。无梯度对照采用 `torch.no_grad()`，保留张量版本号供数据依赖检查。这里的逐值相等只用于同一环境的固定小样本。

| 项目 | 配置 | 输入和预期行为 | 含根模块的前向调用数 |
| --- | --- | --- | ---: |
| `examples/resnet18` | `studio.json` | Torchvision ResNet-18，RGB 渐变图 `[1,3,64,64]`，输出 `[1,1000]` | 76 |
| `examples/weather` | `studio.json`、`fault.json` | 3 帧历史场 `[1,3,2,2,8,12]`，输出 `[1,2,2,2,8,12]` | 13 |
| `examples/branches` | `studio.json`、`fault.json`、`negative.json` | 同一线性层注册为 `left` 和 `right`，两次输出均进入 `merge`，拼接并与原输入相加。负输入改走 `negative` | 6 |
| `examples/sequence` | `studio.json`、`long.json` | 词元和布尔掩膜 `[1,5]`，有效长度分别为 3 和 5，输出 `[1,2]`。两个维度表示批次和序列位置 | 3 |

气象模型为自编小型 ConvLSTM。按批次、时间、变量、气压层、行、列排列，变量为无量纲合成气温与相对湿度，层次为 850 和 500 hPa。`weather/semantics.json` 独立声明各轴含义。模型依次读入起报前 12 小时、6 小时和起报时的场，预测 6 小时场，再把该场和记忆状态送回同一个单元，预测 12 小时场。隐藏通道没有指定物理含义。这里未接入真实气象项目或参考观测。

先运行 `fault.json`，再运行 `studio.json`，两次输入摘要应一致，输出摘要应不同。气象故障在 `check` 第二次调用的输出写入一个 NaN，最终索引为 `[0,1,0,0,0,0]`。分支故障在 `scale` 输出写入四个 NaN。复查通过关闭注入完成，未模拟源码编辑。分支模型的数据相关条件会使 FX 符号追踪失败，预期状态为 `partial`，真实前向仍有 12 个进入和退出事件。
