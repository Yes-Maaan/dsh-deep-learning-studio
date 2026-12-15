![Deep Learning Studio · 看懂模型结构，追踪每一路张量](docs/images/cover.png)

# Deep Learning Studio

[![npm 版本](https://img.shields.io/npm/v/dsh-deep-learning-studio?logo=npm)](https://www.npmjs.com/package/dsh-deep-learning-studio)
[![npm 月下载量](https://img.shields.io/npm/dm/dsh-deep-learning-studio)](https://www.npmjs.com/package/dsh-deep-learning-studio)
[![GitHub Stars](https://img.shields.io/github/stars/Yes-Maaan/dsh-deep-learning-studio?style=social)](https://github.com/Yes-Maaan/dsh-deep-learning-studio/stargazers)

在 **DeepSeek Harness** 里读懂一个 PyTorch 模型。从全网简图展开到单个算子，沿高亮连线追踪张量，或在模块输入和输出处暂停一次前向，核对实际形状。

**0.28.0** 新增损失公式展示。点开损失卡可以逐项检查权重和可选项，再跳到计算这一项的代码行。[查看训练组件](#查看训练组件)

[安装](#安装) · [模型图解](#跟着示例看模型) · [断点调试](#断点调试) · [异常回放](#异常回放) · [实验管理](#实验管理) · [完整指南](GUIDE.md)

![双输入 Transformer 会话图解，源序列与目标序列经过交叉注意力汇合，最终输出逐位置分类概率](docs/images/overview.png)

## 安装

| 选择版本 | DSH 版本要求 | 安装方式 |
| --- | --- | --- |
| [npm 0.28.0](https://www.npmjs.com/package/dsh-deep-learning-studio) · [GitHub Release](https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/tag/v0.28.0) | `>=0.3.0-rc.2` | 在「添加插件」填包名，或使用[终端短命令](#安装-npm-发布版) |
| [源码版](plugin/package.json) | `>=0.3.0-rc.2` | 链接本地 `plugin` 目录 |
| [旧版 0.8.4](https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/tag/v0.8.4) | `0.3.0-rc.1` | 保留旧版或指定 `dsh-deep-learning-studio@0.8.4` |

桌面端请先启动一次 DSH，完全退出后再执行终端命令，安装完成后重新打开。**同一配置只安装一个版本**，切换前先在插件管理中移除旧版。

### 安装源码版

在系统终端克隆仓库并进入项目目录。已有本仓库的用户可直接在仓库根目录执行最后一行。

```sh
git clone https://github.com/Yes-Maaan/dsh-deep-learning-studio.git
cd dsh-deep-learning-studio
dsh plugin --profile desktop add ./plugin
```

Web 端将最后一行换为 `dsh plugin --profile web add ./plugin`。DSH 会链接本地目录，请保留这份仓库。

### 安装 npm 发布版

在 DSH **插件管理 → 添加插件** 的输入框中只填包名 `dsh-deep-learning-studio`，点击 **安装**。如果使用系统终端，按以下配置选择一条命令。

**桌面端**

```sh
dsh plugin --profile desktop add dsh-deep-learning-studio
```

**Web 端**

```sh
dsh plugin --profile web add dsh-deep-learning-studio
```

已链接本地开发版，或想安装固定版本？参阅[迁移与 GitHub Release 安装说明](GUIDE.md#安装与快速体验)。

## 跟着示例看模型

在 DSH 本地会话中打开本仓库，点标题栏的 **平台模式 → 项目模型**，选择 [StackedTransformer](examples/stacked/model.py#L68)。下面以源码版为例。

- **程序直出** 直接解析本地源码。只需 Python，无需安装 PyTorch 或加载权重，适合先看模型结构。
- **AI + Skill** 生成可编辑的绘图草稿。你可以指定要展开的分支，发送后在同一会话看图。选用实测时，工作台会先查找可复用的记录。

![选择程序直出或 AI + Skill，下方可提前设置一次前向的两路输入](docs/images/analysis-choice.png)

### 两路输入在哪里汇合？

进入 **简图**，展开 `decoder`。下图中，`target` 的序列长度为 `T`，编码器传来的 `memory` 长度为 `S`。两路输入经过两层解码器，输出长度仍是 `T`。

![解码器局部简图，target 和 memory 输入两层 DecoderLayer，输出形状为 B × T × 8](docs/images/decoder.png)

### 交叉注意力的 Q、K、V 分别来自哪里？

切到 **详细数据流**，展开一个解码层，分别点选 `x` 和 `memory`。沿橙色箭头从下往上读。左图中，`x` 经过自注意力、残差相加和归一化后提供查询 Q。右图中，`memory` 分叉后同时提供键 K 和值 V。

![同一解码层的两次输入追踪，左图高亮 x 到 query，右图高亮 memory 到 key 和 value](docs/images/inputs.png)

展开 `cross_attn` 可以继续看每个注意力头。这个示例把 8 个特征分给 4 个头，每头 2 维。单头计算 `QKᵀ` 得到 `T × S` 的分数矩阵，缩放后沿 `S` 维做 Softmax，再与值矩阵相乘得到 `T × 2`。下图是静态示意，单头内部省略了批量维度。

![交叉注意力内部展开，单头从 Q、K、V 投影经过缩放、Softmax 和加权求和，再拼接各头](docs/images/cross-attention.png)

### 从图上跳到实际调用

选中 `cross_attn`，打开 **源码**。多层示例在[第 41 行](examples/stacked/model.py#L41)调用 `self.cross_attn(x, memory, memory, ...)`。下图是[单层示例的第 48 行](examples/transformer/model.py#L48)，传参方式相同。端口位置会随连线调整，按名称核对即可。

![源码视图，左侧选中 cross_attn，右侧高亮 forward 中第 48 行的调用](docs/images/source.png)

### 不运行模型，也能查每层形状

打开 **形状表**，对照输入、输出和每个维度的来源。示例中，编码器保留 `B × S × 8`，前馈层的第一层把最后一维从 `8` 扩到 `16`。表里的“推导”表示静态分析结果，实测尺寸需要前向运行确认。

![形状表显示编码器自注意力、残差与前馈层的输入输出，以及声明和推导标记](docs/images/shapes.png)

### 在会话中重绘和导出

希望把重点放到某个分支时，可以在同一会话输入下面的指令，生成页首所示的 **会话图解**。

```text
/dlstudio-model-graph 画出 StackedTransformer 的全网总览，再单独画解码器，标明两路输入在哪里汇合。
```

用 **会话图解** 旁的下拉框切换总览和专题。点 **导出图解** 可保存独立 HTML，包含图、形状表和源码位置。

## 断点调试

想确认解码器输出的序列长度取决于哪一路输入？在 **详细数据流** 里找到 `decoder`，点 **入** 和 **出** 各设一个断点。

1. 选择 **运行到断点**，用 `source = [1, 5, 8]` 和 `target = [1, 3, 8]` 预检。核对 Python 环境与权限后点 **信任并启动调试**。
2. 在输入处核对 `memory` 的长度 `5` 和 `target` 的长度 `3`。按 `F10` 步过解码器，检查输出是否为 `[1, 3, 8]`。
3. 需要逐层检查时按 `F11` 步入子模块，`F9` 停在下一次模块输出，`F5` 继续运行。共享层可指定只在第几次调用时暂停。

> 单次前向和调试会执行真实项目代码。请只在可信项目中运行，使用工作区可写的会话和装有 PyTorch 的解释器。详见[调试操作](GUIDE.md#在详细图调试一次前向)与[运行权限](GUIDE.md#前向和调试需要什么权限)。

多分支图可以拖动模块、对齐或自动整理。工作台在本机记住当前视图的位置，移动节点不影响执行顺序。[画布操作说明](GUIDE.md#拖动模块对齐和自动整理)

## 查看训练组件

在 **项目模型 → 详细数据流** 里打开画布右侧的圆卡。窄屏时，圆卡位于画布底部。

| 想核对什么 | 在哪里看 |
| --- | --- |
| 总损失由哪些项组成？ | **损失** 逐项展示可核实的公式、权重和可选项。点 **公式** 跳到计算行。 |
| 哪些参数使用不同的学习率？ | **优化器** 显示参数组、学习率和权重衰减，可跳到构造位置。 |
| 学习率何时更新？ | 发现调度器线索时，**调度** 展示调度参数及调用位置。 |

圆卡只读，不启动训练。权重由运行时决定时，可通过 **定义、构造、调用** 回到源码核对。[训练组件的数据来源](GUIDE.md#在详细图查看损失优化器和学习率调度器)

## 异常回放

**模型输出出现 NaN，在哪一步开始？** 在 [气象合成样例](examples/weather/model.py#L45-L51) 中，打开[故障记录](verification/live/fault.json)，点 **首次可见异常**，可定位到 `check` 的第二次调用。将它设为对照记录，再打开[关闭故障注入后的记录](verification/live/fixed.json)。

![两次运行的输出统计对照，开启故障注入时含一个 NaN，关闭后 768 个值均为有限值](docs/images/compare.png)

两次输入相同。上图的 768 个输出值里有 1 个 NaN，下图的 768 个值全部有限。可直接导入已有记录查看，无需重新运行模型。

如果自己的模型前向失败，打开 **本次诊断详情** 查看异常调用和输入。可修改输入重新预检，也可把诊断交给当前会话的 AI 排查。[失败后继续调试](GUIDE.md#前向失败后请-ai-排查并继续)

## 实验管理

- **按配置绘图**　在 **AI + Skill → 实验配置** 选[双路序列配置](examples/stacked/双路序列.studio.toml)，核对原始尺寸或轻量验证尺寸。没有匹配记录时，确认后运行一次合成前向。[配置说明](GUIDE.md#按实验配置绘图)
- **跨会话复用**　在同一项目、工作树和 Git 提交下打开 **项目实测**。源码、设置和记录核验通过后，点 **复用并准备草稿**，无需重新运行。[复用条件](GUIDE.md#在其他会话使用已成功的前向)
- **整理实验**　在普通会话输入 `/algorithm-development`，初始化新项目或检查已有工程。新项目附带[实验总结模板](plugin/skills/algorithm-development/templates/实验总结模板.md)。[初始化与改造](GUIDE.md#用随包技能整理实验)

[更多示例与复现步骤](examples/README.md) · [接入自己的项目](GUIDE.md#接入自己的项目) · [开发与验证](GUIDE.md#开发与验证) · [反馈问题](https://github.com/Yes-Maaan/dsh-deep-learning-studio/issues)
