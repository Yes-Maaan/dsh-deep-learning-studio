# Deep Learning Studio

DeepSeek Harness 的深度学习工作台。通过本地 Python 源码生成模型结构图、追踪张量形状，也可以对可信的 PyTorch 项目执行单次前向诊断。

适配 DSH `0.3.0-rc.1`。在 web 配置中安装后重新打开 DSH，在模型项目的会话标题栏选择「平台模式」。若同一配置已链接 `@local/deep-learning-studio`，请先解除该链接，避免重复注册。

```sh
dsh plugin --profile web add dsh-deep-learning-studio
```

静态分析需要可用的 Python 解释器。前向诊断会执行项目代码，只应对可信项目使用。

[使用指南和示例](https://github.com/Yes-Maaan/dsh-deep-learning-studio)
