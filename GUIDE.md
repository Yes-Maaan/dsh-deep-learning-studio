# Deep Learning Studio 使用与开发指南

[返回图文首页](README.md)

Deep Learning Studio 是 DeepSeek Harness（DSH）的深度学习插件。它从本地 Python 源码生成模型结构图，追踪张量形状，并支持 PyTorch 单次前向诊断和回放。

## 安装与快速体验

### 桌面端安装（推荐）

适配 DeepSeek Harness `0.3.0-rc.1`。先启动一次桌面应用以初始化配置，然后完全退出应用，在系统终端执行以下命令。安装公开的 [npm 插件包](https://www.npmjs.com/package/dsh-deep-learning-studio) 无需登录。

```sh
dsh plugin --profile desktop add dsh-deep-learning-studio
```

如果桌面端已经链接 `@local/deep-learning-studio`，继续使用开发版无需操作。要迁移到发布版，请在上面的安装命令**之前**执行 `dsh plugin --profile desktop remove @local/deep-learning-studio`，避免两个版本重复注册。

### Web 端安装（可选）

独立使用 Web 版时执行下面的命令。两个配置各自管理插件。

```sh
dsh plugin --profile web add dsh-deep-learning-studio
```

### 通过 GitHub Release 安装固定版本

需要固定到 [v0.8.4](https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/tag/v0.8.4) 时，可按使用的配置选择下面一条命令。

```sh
dsh plugin --profile desktop add https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/download/v0.8.4/dsh-deep-learning-studio-0.8.4.tgz
dsh plugin --profile web add https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/download/v0.8.4/dsh-deep-learning-studio-0.8.4.tgz
```

### 使用步骤

1. 安装后重新打开 DSH，在插件管理中确认 Deep Learning Studio 已启用。
2. 在本地会话中打开含 Python 模型的项目，或用本仓库的 [Transformer 示例](examples/stacked/model.py) 体验静态分析。需要可用的 Python 解释器。
3. 在会话标题栏点 **平台模式**，查看模型并展开分组。点平台左上角的 **会话模式** 返回。也可从侧栏的“深度学习工作台”选择或新建工程。

## 在同一会话看图和重绘

1. **项目模型 → 简图** 先看蓝色输入数据、主要计算和橙色输出数据。点数据块可高亮直接关联的线，点有“展开”标记的分组进入其内部。局部图也有独立的输入、输出。重复层用数量标记。跨越多个阶段的次要连接在接收处以来源编号提示。
2. 需要精确端口、条件、残差、形状表或单路追踪时选 **详细数据流**。选择 **源码** 可以核对定义及调用位置。历史回放按本次调用显示，缺少证据的位置保留提示。
3. 需要补充或修正时，在同一会话输入 `/dlstudio-model-graph` 和要求。完成后模型区自动显示新的总览，在 **会话图解** 右侧的下拉框按序号和标题切换专题。选中步骤可进原模块、查看数据流或源码，点 **返回专题** 返回。展开 **会话说明** 可以读到公式、形状和依据。当前有未保存的输入时点 **载入新图解** 再切换。
4. 需要文件时点模型栏的 **导出图解**。当前选中的专题作为入口，文件包含程序图、同版其余专题、形状表、说明和来源。点 **查看已导出文件** 在原生侧栏打开。新文件保存在对应项目本会话的 `.dlstudio` 子目录，已有文件不覆盖。

## 先看形状，再试一次前向

1. 在 **项目模型** 选择真实的网络与预设。程序从本地源码生成结构和入口维度。双输入示例的 `source [B,S,8]` 和 `target [B,T,8]` 共享批量，序列长度分别用 S、T 表示。“形状表”展示可确证的逐层形状。没有运行证据时保留符号和未知轴。
2. 打开 **入口输入 → 填写并预检**。在图像分类样例中，保留 `[B,3,H,W]`，在“维度绑定”填 `B=1,H=224,W=224`。也可以把形状改成 `[B,3,224,224]` 并绑定 `B=1`。多个输入要逐项确认类型、形状和填充。可选项默认 None 时会显示启用后的建议。标为建议的值可确认或修改，无法推断秩时仅显示待核对的示例模板。只查看推导结果不需要 PyTorch 环境。
3. 运行前填入项目外的可信 PyTorch 解释器。点击 **预检输入**，核对源码、入口、形状、填充和权限。点击 **确认运行一次前向** 后会构造合成张量并执行当前模型。输入总计最多 64 MiB，CPU 单线程，单次限时 120 秒，种子 17。中间激活、模型参数和工程代码自行加载的资源并不计入输入预算。
4. 首次异常可以按调用查看输入、输出、源码及已记录路径。回到项目模型修改参数，重新预检。成功后可从实测记录直接导出含形状的单文件图解，查看按调用分列的实测形状和可确认的上游。旧记录可在“历史”中重新打开。

合成前向运行真实项目代码。Windows 只提供部分只读保护时，仅完全访问会话可逐次勾选可信入口并运行。项目代码仍可能读写文件或联网，不能对不可信项目使用。普通配置诊断仍要求完整只读保护。合成前向不会主动读取样本、外部权重或保存张量切片，不会启动额外的 FX 前向。

## 追踪输入和聚焦模块

1. 在项目模型或历史回放的“详细数据流”中点输入数据块，也可用“追踪输入”选择。输入按第一次使用的位置就近排布，编号仍对应模型参数顺序。[解码器示例](examples/transformer/model.py)中，`x` 从下方接入自注意力，`memory` 在交叉注意力旁分给 K 和 V。线上圆点标记同一来源的分叉。橙黄色表示当前选择，亮青色表示关联模块或数据，橙色粗箭头标出相应连接。点步骤卡片沿输入追踪定位，直接点模块框则改看该模块的全部直连关系。点击输出框可单独查看其来源，再点一次取消选择。
2. “入口输入”可查看形状模板和来源。填写各轴尺寸后，程序画布、路径和形状表同步更新。对话专题保留当次复核的说明和形状。算子声明、给定值、推导值与回放实测分开标记。无法追踪时展开“形状或路径证据不足”查看原因。
3. 点选一个模块或一次具体调用后点 **只看内部**。此时画布与左侧层级树只显示当前范围。可以再选下一级，或者用“上一级”和“返回全图”还原先前的展开和追踪。动态调试中按调用编号识别同一模块的不同调用。

## 可复用的模型分析技能

`/dlstudio-model-graph` 随当前 DSH 配置中的插件启用和停用。在其他本地模型项目的会话中也能使用，无需向各个项目复制文件。技能会从插件自己的资源目录按需加载不同模型的核对要点。进入目标工程后可以直接输入下面任意一条。

```text
/dlstudio-model-graph 根据当前工程的实际配置绘制模型结构图，先看总览，再展开主要分支。
/dlstudio-model-graph 只检查各个输入的形状、类型和可选条件，追踪到汇合点，标出源码依据。
/dlstudio-model-graph 按最新源码重绘，把重复层合并成组，保留全部输出头和残差专题。
```

技能调用 `dlstudio_project` 列举入口，`dlstudio_graph` 的 `inspect` 读取可分页的模块、端口、入口签名和条件证据。绘图使用 `display` 更新当前会话模型画布。工具不导出文件、不运行工程。独立导出包含相对源码位置和模型结构，仅在适当范围内分享。

各工程共享简图、独立输入输出块、就近布线、分叉标记和选中配色。日常本地解析无需调用技能。切换项目后重新核对模型入口、参数和版本，即使两个工程的文件名和类名相同，图解与回放也按会话和项目分别校验。需要修订时在目标会话调用技能，结果在“会话图解”中查看。模型动态注册或外部算子缺少静态依据时，保留待核对项。真实前向仍需用户单独确认。

## 打开或创建项目

- **已有项目**　选择“当前项目”、搜索已有工作区，或用“打开本地目录”选取模型所在的工程根目录。工作台自动使用本地 Python 标准库分析源码，不要求输入诊断配置、安装模型依赖或先运行推理。多个入口可在“源码模型”旁的列表切换。选择节点，点“源码”查看定义或调用位置。代码改动后点“重新分析”。
- **新建项目**　选一个已有仓库之外的可写父目录，填写项目名，复核目标路径后点“确认创建”。工作台独占创建新子目录，生成本地 `main` 仓库、可分析的示例模型、诊断配置、冒烟测试、忽略规则和中文研发目录。新会话会检查 `algorithm-development` 技能并准备指令。请在右侧补充研究目标，再手动发送。创建不会自动安装依赖、执行训练、暂存或提交。已有目录不会被覆盖。
- **项目工具**　点击会话的“打开右侧边栏”，继续使用已有目录、Git、工作树等插件。侧栏和会话模式一样位于最右侧。模型与会话在主列内分配空间，分隔条双击可恢复会话宽度。可用主列不足 800 像素时在模型和对话之间切换。侧栏开关、标签、手柄及全屏由 DSH 管理。
- **实验资料**　在侧栏点“＋”打开新标签页，选择“实验计划”或“报告与结论”。安装增强侧栏时，未固定入口可能在“更多”中。按主题关联计划和报告，另列工程报告和规范计划。点击标题、摘录位置或路径用 DSH 查看原文，可切回原标签页。无明确结论的报告只摘录进度或首段，模板不计入报告。引用前请核对原文，尤其是合成样本和实况数据的差别。
- **推理诊断**　需要指定配置、模型权重或输入工厂时，在“推理诊断”预检或导入，亦可直接打开“历史”。该方式仍要求完整只读保护。按入口给出合成尺寸使用项目模型中的“入口输入”。

## 换模型时怎样自动成图

在工程根目录对应的会话中点“平台模式”。分析器扫描本地 Python 源码，解析继承、工厂参数、声明式配置、容器与前向引用。打开另一个工程或点“重新分析”会根据当前源码重新计算，无需向 AI 提问。若有多个入口或预设，在“源码模型”右侧选择，例如 `swin_t` 或 `Nowcast [REGIONAL]`。点层级树中的模块可展开并定位对应节点，点“源码”核对定义和使用位置。

静态覆盖以 PyTorch 为主，兼容部分 Keras、Paddle 和 MindSpore 类式声明及顺序容器。动态注册、运行时配置、任意函数式模型、第三方自定义扩展和权重文件可能只得到部分结构。未定位的表达式会在分析范围内提示，形状未知时不将推测当作实测。真实采集仍限 PyTorch。自动查找 Python 失败时，可在“解析设置”指定可信的项目外解释器。本地模型图不依赖网络服务或训练数据。

可用同一套解析与布局程序导出独立 HTML。下例使用本机 Python 和工作区下的示例项目。`--entry` 可重复，用于按名称或候选编号指定多个模型，省略时取首个候选。命令不会覆盖同名输出。

```powershell
node scripts/atlas.mjs 'C:\Python314\python.exe' "verification/model-$([guid]::NewGuid()).html" --project examples/stacked
```

## 先看 Transformer 结构

1. 在“历史”中打开 `d80b3067` 开头的多层记录，或在同一工作区的新会话中接入 `verification/stacked/demo.json`。只读查看可导入[多层推理记录](<verification/stacked/demo.json>)。原有 `442c4422` 开头的[单层记录](<verification/transformer/demo.json>)仍可用。
2. 从底部输入向上阅读。依次点击 Encoder、EncoderLayer、MultiheadAttention 和 Scaled Dot-Product Attention 旁的加号，逐级查看结构。`3× 层` 表示三个同构层，`4× 头` 表示每个注意力模块有四个并行头。只有带 `ƒ` 的基本算子显示公式。用“收起一级”或减号返回。窗口高度较小时可点“全图”，滚轮缩放，拖动平移。
3. 选中模块后直接查看最右侧的引用预览。切到“源码”，拖选 Python 文本，或点击行号并按住 Shift 点击另一行。选择“加入对话草稿”会核实文件版本并向当前原生会话追加引用。可在输入框继续编辑，手动发送。切换会话后不共用临时选区。仅本地导入的数据可预览，不能直接写入会话。
4. “检查器”单独查看属性、张量、记录和扩展。仍可切换“依赖图”“轨迹”和“对照”。折叠组的虚线表示包含关系。基础算子的数学定义和实测调用分开展示。旧记录缺少的张量身份或算子参数可通过重新采集补足。

**气象样例**　打开工作台，在上方选择本项目的原会话，点“历史”，选择编号以 `12f1def2` 开头的记录，点“首次可见异常”。修复对照的编号以 `44fc3368` 开头。新会话没有原会话的授权和历史，使用“接入项目记录”，分别填入 `verification/live/fault.json` 和 `verification/live/fixed.json`。只查看时也可直接导入。两份记录仅使用自有合成输入，没有保存张量切片原值。

## 先看一次异常

在当前工作区根目录的 PowerShell 里运行以下命令。只需 Node.js，本机验证版本为 24.18.0。

```powershell
node scripts/record.mjs verification/release/weather-fault.json --call 13
node scripts/record.mjs verification/release/weather-fault.json --compare verification/release/weather-studio.json
```

第一条读取[气象故障记录](<verification/release/weather-fault.json>)中第 13 次模块调用。事件 24 的输入有 384 个有限元素，事件 25 的输出出现 1 个非数值（NaN）。该调用是[预报单元第二步的输出检查](<examples/weather/model.py#L45-L51>)。第二条与[关闭故障注入后的记录](<verification/release/weather-studio.json>)对照，两次输入和参数一致。这里演示的是模型观测，未验证天气预报精度。

省略 `--call` 可浏览前 100 次调用和第一次可见异常。[八组推理索引](<verification/release/index.json>)包含运行编号、调用事件、输入、参数和输出校验值。其他样例见[样例指南](<examples/README.md>)。

## 本地重新采集

仅对可信源码和解释器执行。以下使用本机已验证的 Conda 环境 `PINNS`，单进程、单线程、中央处理器（CPU）推理。其他机器应指定自己的解释器。入口需 Python 3.10 或兼容版本、PyTorch 和 NumPy。图像样例还需要 Torchvision 和 Pillow。脚本不代装依赖。

```powershell
$python = "$env:USERPROFILE\miniconda3\envs\PINNS\python.exe"
node scripts/check-models.mjs $python
```

这会为每次验证创建新批次，不覆盖旧记录。需要单独调用时，先静态预检，只在核对过文件和预算后使用 `--run`。样例项目目录之外须有可用的新文件名。

```powershell
$python = "$env:USERPROFILE\miniconda3\envs\PINNS\python.exe"
$argsStudio = @('--project', 'examples/weather', '--config', 'studio.json')
$line = & $python -I -B -S plugin/python/studio_runner.py @argsStudio --preflight
if ($LASTEXITCODE -ne 0) { throw $line }
$preview = ($line -replace '^DLSTUDIO_V1 ', '') | ConvertFrom-Json
$preview | Format-List
```

```powershell
$out = "verification/weather-$([guid]::NewGuid()).json"
& $python -I -B plugin/python/studio_runner.py @argsStudio --run --expect-digest $preview.launchDigest --output $out
if ($LASTEXITCODE -eq 0) { node scripts/record.mjs $out }
```

命令行运行项目代码，具备当前进程已有的文件和网络权限，`-I -B` 只隔离部分 Python 启动行为。它不提供操作系统沙箱，不能用于不可信代码。命令行会把记录写到标准输出，含私有切片的诊断不得直接粘贴到会话。原始数据不应放在允许写入的实验目录中。

## 接入自己的项目

使用[示例配置](<examples/weather/studio.json>)和[对应模型工厂](<examples/weather/model.py#L54-L66>)作为参考。配置和入口使用项目内相对路径，解释器在项目外。`model.factory` 接收 `config` 字典并返回模型。`input.factory` 接收同一配置的独立副本，返回带 `args` 和 `kwargs` 的对象或二元组。入口文件需要能独立导入，没有命令行启动或训练副作用。原模型构造签名不匹配时补一个薄适配层即可。

- 构造测试输入可用 `"input":{"tensors":[{"shape":[1,3,64,64],"dtype":"float32","fill":"randn"}]}`。命名输入再加 `name`。形状与类型应匹配模型。
- `weights` 可指向可信的本地参数字典。最多读取 256 MiB（二进制兆字节），使用 `weights_only=True` 校验参数的键、形状和类型。未提供时使用工厂构造的状态。超过摘要预算或自定义状态导出时会标出不可核实项。
- `capture.trace` 控制额外的 FX 符号追踪。它会重新构造独立模型并执行 Python 追踪。动态控制流失败时仍可查看真实执行路径。`partial` 表示证据不完整，查看 `warnings` 与 `graph.reason` 定位限制。
- 默认只记统计。定向切片例 `"capture":{"sliceBytes":1024,"slices":[{"module":"check","occurrence":2,"io":"outputs","index":0,"start":0,"count":16}]}`。调用次数从 1 开始，张量位置和展平偏移从 0 开始。可选切片预算按元素字节数计算，完整记录另受 32 MiB 限制。

## 工作台接入方式与边界

开发时若直接链接 `plugin/`，请保留该目录。迁移到另一台电脑或 DSH 配置时，需要启用兼容的完整插件才能调用平台工具。

1. **只读浏览**　导入诊断记录，点击“首次可见异常”。切换模块层级、实际传递与 FX 符号图。查看源码时可在本地手动选择对应文件，内容校验通过后显示关联行。导入的文件不能直接绑定 AI。
2. **复查**　在“对照”中固定当前记录，再导入另一份记录。按路径、模块类型和调用次序查看两版的输入输出，打开同一记录的不同调用可作节点间对照。回放不会重新运行推理。
3. **项目会话**　选择对应项目的 DSH 会话，填写解释器和配置路径。宿主使用只读约束执行预检，保护不完整时禁止执行配置诊断。经用户授权保存的记录写到该项目 `.dlstudio` 下，按会话和运行隔离，公开给会话的记录不保存切片原值。
4. **离线接入**　对已自行运行的可信项目，用以下命令生成单独的无切片副本，输出必须是新文件。再在项目根目录对应的会话中使用“接入项目记录”，填入 `diagnosis.json`。这一步要求运行时项目目录与会话根目录一致，其他机器上的记录只作只读导入。工作台记录含项目相对位置和统计，不应用作匿名报告。

```powershell
node scripts/record.mjs verification/release/weather-studio.json --strip examples/weather/diagnosis.json
```

5. **AI 协作**　选择实际调用，先查看脱敏预览再绑定。在原会话中请求使用 `dlstudio_context` 读取该选区。默认仅提供统计与证据编号。附加授权只支持当前采集或接入时确已完整保存、至多 128 个有限数值的根输入或一次输出。需同一原始文件进行本地预览核对、用户单独确认，限下一次读取，有效期至采集或接入后五分钟。无原值、无切片副本、失效或跨会话均不能补取。不要把包含敏感原值的文件放进通用工具可读取的工作区。已进入会话的内容无法通过撤销收回。
6. **领域声明**　在“扩展”导入[独立气象维度声明](<examples/weather/domain.json>)，为当前样例项目启用。仅在根输入和输出形状匹配时显示维度说明。样例使用合成归一化场，不能据此解释隐藏通道。当前仅支持声明式元信息和维度查看，不加载任意扩展脚本。

## 开发与验证

```powershell
node scripts/build.mjs
node scripts/build.mjs --check
$tests = @(Get-ChildItem -LiteralPath tests -File | Where-Object { $_.Name -match '\.test\.(mjs|js)$' } | Select-Object -ExpandProperty FullName)
node --test --test-isolation=none @tests
$python = "$env:USERPROFILE\miniconda3\envs\PINNS\python.exe"
& $python -I -B -S tests/test_static.py -v
& $python -I -B -S tests/test_portable.py -v
& $python -I -B -S tests/test_construct.py -v
& $python -I -B -S tests/test_flow.py -v
& $python -I -B -S tests/test_ports.py -v
& $python -I -B tests/test_signature.py -v
& $python -I -B tests/test_recommend.py -v
& $python -I -B tests/test_optional_flow.py -v
& $python -I -B tests/test_quick.py -v
& $python -I -B tests/test_stacked.py -v
& $python -I -B tests/test_transformer.py -v
& $python -I -B tests/test_probe.py -v
& $python -I -B tests/test_runner.py -v
& $python -I -B tests/test_examples.py --probe -v
```

运行 `python scripts/package.py --release` 构建 GitHub Release 安装包并校验归档内容。省略 `--release` 时按本地开发版清单打包。
