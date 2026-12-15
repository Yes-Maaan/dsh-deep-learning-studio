# Deep Learning Studio {{version}}

DeepSeek Harness 的深度学习工作台。通过本地 Python 源码生成模型结构图、追踪张量形状，也可以对可信的 PyTorch 项目执行单次前向诊断。

## 本版更新

- 在详细数据流中查看损失公式、权重、可选项和优化器参数，点击公式定位到计算行。
- 为模块输入和输出设置断点，步入或步过子模块，查看实际张量形状。前向失败时可将诊断交给当前会话排查。
- 支持按实验配置绘图，在同一项目和 Git 版本下复用核验通过的实测记录。画布可拖动、对齐和自动整理。
- 随包提供 `/dlstudio-model-graph` 和 `/algorithm-development`，用于生成模型图解、初始化或检查实验工程。

## 安装与升级

要求 DSH `{{engine}}`。仍使用 `0.3.0-rc.1` 的用户请保留插件 `0.8.4`，升级宿主后再更新插件。同一配置已链接 `@local/deep-learning-studio` 时，迁移前请先解除该链接，避免重复注册。

在「添加插件」中填写 `dsh-deep-learning-studio`。使用终端时，先启动一次桌面应用，然后完全退出，执行以下命令。

```sh
dsh plugin --profile desktop add dsh-deep-learning-studio@{{version}}
```

也可从 GitHub Release 直接安装同一版本。

```sh
dsh plugin --profile desktop add https://github.com/Yes-Maaan/dsh-deep-learning-studio/releases/download/v{{version}}/dsh-deep-learning-studio-{{version}}.tgz
```

安装后重新打开 DSH，在模型项目的会话标题栏选择「平台模式」。独立 Web 版可将 `--profile desktop` 换为 `--profile web`。

静态分析需要可用的 Python 解释器。前向诊断会执行项目代码，只应对可信项目使用。

[使用指南和示例](https://github.com/Yes-Maaan/dsh-deep-learning-studio)
