# 实验项目标准 v1

从一个实验臂出发，应能回答三个问题。它选了哪些组件？原程序怎样构造它们？实际运行用的是哪些值？前两项从声明、配置和源码查，最后一项查对应运行的冻结与生效记录。缺证据的地方保留未知。

## 从最少的信息开始

1. 在算法仓库根目录维护一份 UTF-8 的 `实验项目.json`。先看[最小项目](../examples/minimal/实验项目.json)。只有模型和合成输入时，登记一个诊断预设即可，`experiments` 留空。保留已有程序、配置和目录。
2. 有现成研究计划时，参照[已有项目的接入过程](../examples/migration/README.md)和[完整声明](../examples/migration/实验项目.json)。先查原命令与构造函数，确认选择能传到程序。对比同一种子下原入口与对照臂，再核对处理臂唯一预定的差异。
3. 只有数据产品时，先按[迁移清单](migration.md)核对资料。把引用写在使用它的算法仓库。一个存储根可以包含多个产品，同名变量可能有不同的网格、单位、时间或缺测定义。

项目可独立于工作台使用。读取和检查索引不会改动程序。要让新的选择生效，项目本身须在构造入口消费选择，或由已有计划和配置解析器处理。只补引用、需要改入口和会改变计算结果的工作分别说明。

## 索引及关联

| 字段 | 约定 |
| --- | --- |
| `schema_version`、`project_id` | 版本为整数 `1`。项目编号稳定，目录更名仍沿用原编号。复制示例建立独立项目时分配新编号 |
| `components` | 组件数组。每项有唯一 `id`、`kind`、中文 `name`，以及 `entry` 指向实现。未接入的组件可暂缺 |
| `profiles` | 可单独分析的预设数组。每项有 `id`、`purpose`、`config` 和 `select`。用途可为 `diagnostic`、`baseline`、`training`、`benchmark`、`evaluation` |
| `experiments` | 实验计划数组。可内联，或通过 `plan` 引用仓库已有的 JSON 计划。在索引补上原计划没有的字段，已有值冲突时停止核对 |
| `records` | 可选。`runs` 和 `evaluations` 仅保存可追溯的轻量索引。模拟记录设置 `simulated` 为 `true`，不能据此判定真实结果 |

路径都相对于项目根，以 `/` 分隔。项目、组件、预设和各级记录标识用 1 至 96 位字母、数字、中文、下划线、点或连字符，首位不用点和连字符。外部位置用逻辑标识，机器路径单独映射。敏感信息和业务原值不进索引。已有目录和 Git 规则见[项目布局](project-layout.md)。

## 从原配置取值

`entry` 用 `{"file":"src/model.py","symbol":"build_model"}` 指向项目内实现，或用 `{"external":"torch.optim.SGD"}` 标识外部实现，另记录依赖版本。`select` 从组件类别映射到组件编号，每类选一个组合，多个损失项在选中的损失组件内声明。

```json
{
  "id": "default",
  "purpose": "baseline",
  "config": "config.json",
  "bindings": {"loss": "loss"},
  "select": {"data": "series", "model": "forecast", "loss": "standard", "optimizer": "sgd", "trainer": "build"}
}
```

预设的 `bindings` 可选。示例要求原 JSON 的 `loss` 与预设的 `select.loss` 相符。组件可用 `params_from` 从预设原配置取值。`{"weights":"weights.standard"}` 按对象字段逐级取原权重数组，不在索引中再填同一组数。字段名以点分隔，不执行插值、数组下标或表达式。按实际程序记录构造默认值、预设、臂选择、启动与命令行、数据派生、恢复策略的先后关系。在样例中，批次特征数覆盖预设宽度，处理臂覆盖损失选择，重复运行单独指定种子。

复杂 YAML、TOML 只核对文件及摘要。需要核验已有解析结果时，在臂上引用 `resolved` 对应的小型 JSON。记录 `resolver` 及版本、`values`、`experiment_id`、`revision`、`arm_id`、原配置字节的 `config_sha256` 和完整有序的 `cli_overrides`。检查器比对身份、摘要和覆盖列表，解析逻辑、环境和运行时最终值另查原程序及回执。没有可信解析结果时保留未知。禁止为了读取配置执行项目，禁止把本机诊断缩放写成正式训练尺寸。

## 组件最少要说明什么

| `kind` | 组件内容与检查重点 |
| --- | --- |
| `data` | `product_id`、字符串 `version`、`variable`、`axes`、`shape`、`dtype`、`units`、`split`、`window`、`mask`、`normalization`。用 `contract` 引用已有小型 JSON 说明，另登记清单标识与摘要。`frames` 和 `samples` 分别为帧数和有效样本数，未知时省略。`batch` 说明批次字段，`derived` 说明派生参数，`bindings` 说明批次到前向的对应关系 |
| `model` | `inputs` 与 `outputs` 是端口名列表。`tensors` 按端口记录物理含义、形状、类型、固定轴、可缩放轴及约束。原始输入、处理后的条件通道、训练目标和加噪后的模型输入分别说明。可选 `slots` 记录可定位的模块 |
| `loss` | `terms` 按顺序给出 `output`、`target`、`reduction`，权重可逐项填 `weight` 或统一用 `params_from.weights` 引用数组。补充预测及目标变换、掩码、归约维度、空掩码处理和动态权重来源。训练损失与评价指标分开 |
| `optimizer` | `groups` 各项用唯一 `name`、`selector` 和可选 `lr` 说明选择规则及覆盖，`frozen` 描述冻结范围。两者可由 `params_from` 引用。按参数对象身份验证漏分、重叠与冻结，条件组注明何时启用 |
| `scheduler`、`trainer`、`evaluation` | 分别说明学习率调度与时机、构造和执行入口、初始化与恢复、种子和预算、评价协议和产物位置。扩散时间调度单独列在模型或损失过程里 |

多源数据要按产品和版本逐源核对。对不同网格的输入记录格点中心、轴顺序和增减方向、对齐算子、位移、边界与掩码传播，不能用尺寸比例推断坐标映射。区分文件名时间、观测时刻、累计区间、可用时刻和预测目标。记录每个划分的窗口是否允许跨月、筛选依据是否使用目标值。缺测填零、实测零和归一化后的零含义不同。全量资料质量统计不能直接替代训练集归一化因子。适用时用 `contract` 保存这些细节，索引引用摘要，不搬运分片。

## 从画布位置追到模块

`slots` 中的 `path` 是相对当前模型入口的实例路径。`constructor` 指向构造符号，`implementation` 指明当前实现。记录 `inputs`、`outputs`、`layout`、`shape`、`constraints` 和配置键来源。按需记录同一实例的 `shared_paths` 和特定输入下的 `calls`。候选 `candidates` 用 `id` 区分，逐项给端口及限制。只登记关心的位置。

选中 `blocks.0` 时先核对模型版本、构造循环下标和调用位置。样例里的两个块来自同一行，直接改构造类会同时改两层。`shared` 的两次调用共享一份权重。只改一路需要另行设计。双路模块换成单路模块还会破坏后继解包。提议中指出要改的行、候选来源、权重兼容性、下游损失和参数组。保留原对照，获批后用同输入重验。旧图仍绑定旧版本。

## 从实验到证据

- `experiment_id` 和正整数 `revision` 确定计划版本。`registration` 为 `prospective` 时才列出正式登记的臂。`draft`、`template` 跳过，`retrospective`、`archived` 供旧记录追溯。`kind` 为 `performance`、`diagnostic` 或 `infrastructure`。仅第一类按研究对照比较效果。研究计划登记 `question` 或 `hypothesis`、`control`、`gates`、`budget`、数据与协议引用。见[实验设计](experiment-design.md)。
- `arms` 的 `arm_id` 在版本内唯一。以 `profile` 选预设，用 `select` 覆盖不同的组件。原计划也可以直接用 `config` 引用已有配置。多个预设同路径时显式选预设。共享配置的不同臂始终按实验、版本和臂共同定位。`cli_overrides` 保留原顺序。`changes` 列出相对于对照不同的组件类别、`config` 或 `cli_overrides`。还需核对实际值变化，尤其是种子、数据和预算。
- 换种子或重试都给新 `run_id`，回指 `experiment_id`、`revision`、`arm_id`。保存 `seed`、完整 `commit`、`freeze` 和 `effective_config` 的项目内 JSON 引用。评价用 `eval_id`、`run_id` 关联具体产物与协议。旧记录的缺项保留未知。冻结绑定运行前版本，后续记录追加在新版本，不能拿当前索引回填历史。见[冻结要求](freeze-and-run.md)。

## 检查结果怎么读

```sh
python -I -B -S "<技能目录>/scripts/check_project.py" "<项目根目录>" --json
```

去掉 `--json` 看中文摘要。脚本只需 Python 标准库，可脱离工作台使用。不写文件、不导入项目、不启动训练、不读取样本或权重。未登记时先走[只读盘点](migration.md)。单份声明或配置最多 256 KiB，总计 8 MiB，最多引用 128 份文件，JSON 深度不超过 32。超限请引用轻量摘要。路径必须是项目内非隐藏的普通文件，不经过链接。

退出码 `0` 与 `status=static` 说明已检查声明结构和引用。`notes` 列出尚需查证的内容，最多 100 条。命令行每类至多显示 24 项，JSON 列出全部登记项。退出码 `2` 与 `status=invalid` 表示先处理指出的结构或引用错误，再次检查。检查器不验证任意源码符号、物理坐标、实际参数对象、旧权重或训练正确性。无运行证据时只报告静态结论。
