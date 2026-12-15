![Deep Learning Studio · 看懂模型结构，追踪每一路张量](docs/images/cover.png)

# Deep Learning Studio

[![npm 版本](https://img.shields.io/npm/v/dsh-deep-learning-studio?logo=npm)](https://www.npmjs.com/package/dsh-deep-learning-studio)
[![npm 月下载量](https://img.shields.io/npm/dm/dsh-deep-learning-studio)](https://www.npmjs.com/package/dsh-deep-learning-studio)
[![GitHub Stars](https://img.shields.io/github/stars/Yes-Maaan/dsh-deep-learning-studio?style=social)](https://github.com/Yes-Maaan/dsh-deep-learning-studio/stargazers)

在 **DeepSeek Harness** 里打开 Python 项目，直接从源码看模型结构。选中一路输入，就能沿着高亮连线追踪张量，跳回对应的 `forward` 调用。

本地开发版随包提供 `algorithm-development`，可用 `/dlstudio-algorithm-development` 直接调用。新建项目可从[实验项目标准 v1](plugin/skills/algorithm-development/references/standard.md)起步。已有项目点 **检查项目规范**，手动发送只读检查草稿，先核对训练实际使用的数据、模型、损失和优化器，再决定改造范围。详见[初始化与改造](GUIDE.md#用随包技能整理实验)。

[安装](#安装) · [跟着示例看模型](#跟着示例看模型) · [异常回放](#异常回放) · [完整指南](GUIDE.md) · [示例项目](examples/README.md)

![双输入 Transformer 会话图解，源序列与目标序列经过交叉注意力汇合，最终输出逐位置分类概率](docs/images/overview.png)

## 安装

**桌面端** · 本地开发版要求 DSH `>=0.3.0-rc.2`，不设版本上限。已发布的包按各自的版本声明匹配宿主。先启动一次桌面应用，完全退出后在系统终端执行以下命令，再重新打开应用。

```sh
dsh plugin --profile desktop add dsh-deep-learning-studio
```

**Web 端** · 独立使用 Web 版时执行下面这条命令。

```sh
dsh plugin --profile web add dsh-deep-learning-studio
```

已链接本地开发版，或想安装固定版本？参阅[迁移与 GitHub Release 安装说明](GUIDE.md#安装与快速体验)。

## 跟着示例看模型

### 两路输入在哪里汇合？

在 DSH 本地会话中打开本仓库，点标题栏的 **平台模式 → 项目模型**，选择 [StackedTransformer](examples/stacked/model.py#L68)。本地静态分析只需 Python，无需安装 PyTorch 或加载权重。

选 **程序直出** 可直接看源码结构。选 **AI + Skill → 实验配置**，可用[双路序列配置](<examples/stacked/双路序列.studio.toml>)核对当前 Git 提交中的实验原始尺寸或轻量验证尺寸。工作台先匹配已有实测，未命中时由你确认运行一次合成前向。发送生成的草稿后，技能结合实测和源码绘制总览与专题。也可直接选项目实测、自定义输入或仅按源码分析。详见[实验配置绘图](<GUIDE.md#按实验配置绘图>)与[跨会话复用](<GUIDE.md#在其他会话使用已成功的前向>)。

在 **详细数据流** 点模块的 **入** 或 **出** 设置断点，调试准备区会自动打开。选 **从入口单步** 或 **运行到断点**，完成预检并确认一次前向。暂停后可以步过当前层、步入子层、单步查看下一次输出或继续到下一处断点。详见[实时调试说明](<GUIDE.md#在详细图调试一次前向>)。

进入 **简图**，展开 `decoder`。下图中，`target` 的序列长度为 `T`，编码器传来的 `memory` 长度为 `S`。两路输入经过两层解码器，输出长度仍是 `T`。

![解码器局部简图，target 和 memory 输入两层 DecoderLayer，输出形状为 B × T × 8](docs/images/decoder.png)

### 交叉注意力的 Q、K、V 分别来自哪里？

切到 **详细数据流**，展开一个解码层，分别点选 `x` 和 `memory`。沿橙色箭头从下往上读。左图中，`x` 经过自注意力、残差相加和归一化后提供查询 Q。右图中，`memory` 分叉后同时提供键 K 和值 V。

![同一解码层的两次输入追踪，左图高亮 x 到 query，右图高亮 memory 到 key 和 value](docs/images/inputs.png)

### 从图上跳到实际调用

选中 `cross_attn`，打开 **源码**，默认定位到[单层 Transformer 示例的第 48 行](examples/transformer/model.py#L48)。`self.cross_attn(x, memory, memory, ...)` 的三个实参与图中三条输入一一对应。端口会按连线调整位置，请按名称核对。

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

## 异常回放

**模型输出出现 NaN，在哪一步开始？** 在 [气象合成样例](examples/weather/model.py#L45-L51) 中，打开[故障记录](verification/live/fault.json)，点 **首次可见异常**，可定位到 `check` 的第二次调用。将它设为对照记录，再打开[关闭故障注入后的记录](verification/live/fixed.json)。

![两次运行的输出统计对照，开启故障注入时含一个 NaN，关闭后 768 个值均为有限值](docs/images/compare.png)

两次输入相同。上图的 768 个输出值里有 1 个 NaN，下图的 768 个值全部有限。可直接导入已有记录查看，无需重新运行模型。

> **运行提示**　单次前向诊断会执行项目中的 Python 代码。请仅对可信项目使用，并在运行前核对解释器、输入形状和权限。

[更多示例与复现步骤](examples/README.md) · [接入自己的项目](GUIDE.md#接入自己的项目) · [开发与验证](GUIDE.md#开发与验证) · [反馈问题](https://github.com/Yes-Maaan/dsh-deep-learning-studio/issues)
