import { lstatSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { check, Notice } from './storage.js'

const model = `"""四维合成输入的两类分类器，输出未经归一化的分数。"""

import torch
from torch import nn


class StarterClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 8)
        self.activation = nn.ReLU()
        self.output = nn.Linear(8, 2)

    def forward(self, x):
        features = self.hidden(x)
        features = self.activation(features)
        return self.output(features)


def build_model(config):
    return StarterClassifier().eval()


def build_input(config):
    x = torch.tensor([[1., 2., 3., 4.]])
    return {"args": [x], "kwargs": {}}
`

const smoke = `import unittest

import torch

from src.model import build_input, build_model


class ModelTest(unittest.TestCase):
    def test_forward(self):
        torch.manual_seed(17)
        model = build_model({})
        inputs = build_input({})
        with torch.inference_mode():
            scores = model(*inputs["args"], **inputs["kwargs"])
        self.assertEqual(tuple(scores.shape), (1, 2))
        self.assertTrue(torch.isfinite(scores).all().item())
`

function templates(name) {
  return {
    'README.md': `# ${name}

从 src/model.py 查看 StarterClassifier 的静态结构。示例用一个四维合成样本生成两个分类分数，权重随机初始化。尚未训练、评估或登记基线。

在已安装 PyTorch 的可信环境中，从项目根目录手动运行 \`python -m unittest discover -s 测试\`，检查输出形状和有限性。需要推理诊断时，选择 configs/studio.json 并先核对预检结果。

开始实验前，明确研究问题、起点、数据划分、评价协议和预算。在实验资料中登记方案与运行证据，在报告中引用记录。工作分支可用 实验/中文主题 或 修复/中文主题。首次提交前检查忽略规则和待提交文件。

用 /algorithm-development 检查本地开发和远程实验分工。项目指令由技能先核对并展示拟议改动，另行获得本人批准后才写入。项目模板不含该批准，也不会连接服务器。
`,
    '.gitignore': `.local/
.dlstudio/
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.env
.env.*
.vscode/
.idea/
*.log
*.pt
*.pth
*.ckpt
*.safetensors
*.onnx
基线/权重/
`,
    'src/model.py': model,
    'configs/studio.json': JSON.stringify({
      version: 1,
      model: { file: 'src/model.py', factory: 'build_model' },
      input: { file: 'src/model.py', factory: 'build_input' },
      config: {}, seed: 17, device: 'cpu',
    }, null, 2) + '\n',
    '测试/test_model.py': smoke,
    '基线/登记.md': '# 基线登记\n\n尚无基线。登记起点、实际运行提交、配置、数据版本、评价协议、run_id、eval_id、门槛结论与晋升批准依据。\n\n仅对通过评价且已明确获批晋升的基线，按回传授权保存选定权重及最小加载配置。核验 SHA-256 并验证严格加载。每个版本在基线/权重/下独立归档，不覆盖旧版，不纳入 Git。登记表仅写引用、摘要与验证结果。\n',
    '评估/协议.md': '# 评价协议\n\n正式评价前约定样本划分、预处理、指标公式、量纲、聚合方式、对照组和判定门槛。合成样本仅用于冒烟测试。\n',
    '数据资料/清单.md': '# 数据清单\n\n尚未接入数据。在此登记来源、授权范围、版本、摘要及外部路径映射。原始数据保持只读，凭据留在仓库外。\n',
    '工具/说明.md': '# 公共工具\n\n存放可复用的检查和转换脚本。临时探针与排查日志放在 .local/诊断/。\n',
    '实验资料/说明.md': '# 实验资料\n\n按研究问题组织计划、冻结记录和决策。用 experiment_id、arm_id、run_id 和 eval_id 关联实验、实验臂、运行与评价。源码、配置、脚本、文档和 Git 仅在本地维护。远程作业使用本地验证并冻结、按清单上传的运行副本。\n\n本地总表、离线曲线和报告可按授权引用回传的轻量结构化清单、指标、检查点索引、分片统计、评分与回执。完整日志、预测场、中间及续训检查点保留在远端。其他非权重产物回传需另行批准，基线权重见基线登记。\n',
    '报告/实验/说明.md': '# 单项实验\n\n按中文实验名分目录保存总结与定稿图，链接对应的运行记录和原始证据。\n',
    '报告/对比/说明.md': '# 跨实验对比\n\n列出实验编号、共同起点、控制变量、协议差异与可比范围。\n',
    '报告/工程/说明.md': '# 工程维护\n\n记录维护范围、版本、复现步骤、验证结果和遗留问题。\n',
    '历史/说明.md': '# 历史归档\n\n实验关闭后登记原因、原提交号和必要的代码摘录。\n',
  }
}

function directory(target, previous) {
  const info = lstatSync(target, { bigint: true })
  check(info.isDirectory() && realpathSync(target) === target && (!previous ||
    (info.dev === previous.dev && info.ino === previous.ino && info.birthtimeNs === previous.birthtimeNs)),
  '目录已变化或含链接，已停止创建。')
  return info
}

function exists(dir, file) {
  return !!lstatSync(path.join(dir, file), { throwIfNoEntry: false })
}

function checkParent(root) {
  check(typeof root === 'string' && path.isAbsolute(root) && root !== path.parse(root).root &&
    !/^[\\/]{2}/.test(root) && root === path.resolve(root), '请选择有效的本地父目录。')
  for (let dir = root; ; dir = path.dirname(dir)) {
    directory(dir)
    check(!exists(dir, '.git') && !(exists(dir, 'HEAD') && exists(dir, 'objects') && exists(dir, 'refs')),
      '父目录位于已有 Git 仓库内，请在仓库外选择父目录。')
    if (dir === path.dirname(dir)) break
  }
}

async function initGit(ctx, root, target, verify, signal) {
  const timeout = AbortSignal.timeout(15000)
  const stop = signal ? AbortSignal.any([signal, timeout]) : timeout
  const exe = await ctx.subprocess.resolveExecutable('git', undefined, stop)
  const rel = path.relative(root, exe)
  check(path.isAbsolute(exe) && !/^[\\/]{2}/.test(exe) && /^git(?:\.exe)?$/i.test(path.basename(exe)) &&
    (path.isAbsolute(rel) || rel.startsWith(`..${path.sep}`)) && realpathSync(exe) === exe && lstatSync(exe).isFile(),
  '需使用父目录外的本机 Git。')
  // Never inherit repository redirects, tracing destinations or injected Git configuration.
  const env = Object.fromEntries(Object.keys(process.env).filter(key => /^GIT_/i.test(key)).map(key => [key, undefined]))
  Object.assign(env, { GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: process.platform === 'win32' ? 'NUL' : '/dev/null',
    GIT_CONFIG_COUNT: '0', GIT_TERMINAL_PROMPT: '0' })
  checkParent(root)
  verify()
  check(!exists(target, '.git'), '检测到新增的 .git，已停止建仓。')
  const handle = ctx.subprocess.spawn({
    argv: [exe, '--git-dir=.git', '--work-tree=.', '-c', 'core.hooksPath=/dev/null', 'init', '--template=', '--initial-branch=main'],
    cwd: target, signal: stop, graceMs: 1000, env,
    stdio: { stdin: 'ignore', stdout: { maxBytes: 4096 }, stderr: { maxBytes: 4096 } },
  })
  let result
  try { result = await handle.done } finally {
    handle.terminate()
    check(await handle.waitForExit(AbortSignal.timeout(5000)), '尚未确认 Git 进程退出。')
  }
  verify()
  check(result.exitCode === 0 && result.signal === null, '本机 Git 初始化失败，请检查权限和 Git 版本。')
  const repo = path.join(target, '.git')
  directory(repo)
  const head = path.join(repo, 'HEAD')
  const info = lstatSync(head)
  check(info.isFile() && info.nlink === 1 && info.size < 128 && readFileSync(head, 'utf8').trim() === 'ref: refs/heads/main',
    '未能确认 Git 初始分支为 main。')
}

export async function createStudioProject(ctx, binding, name, signal) {
  const { root, guard, mode } = binding
  check(['workspace-write', 'danger-full-access'].includes(mode), '当前会话没有项目创建权限。')
  check(typeof name === 'string' && /^[\p{L}\p{N}][\p{L}\p{N} ._-]{0,79}$/u.test(name) && !/[. ]$/.test(name) &&
    !/^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]) *(?:\.|$)/i.test(name),
  '项目名须以字母、汉字或数字开头，最多 80 字符，可含空格、点、下划线和短横线。请避开设备名及末尾的点或空格。')
  function active() {
    signal?.throwIfAborted()
    guard()
  }
  active()
  try { checkParent(root) } catch (err) {
    if (err instanceof Notice) throw err
    throw new Notice('无法确认父目录和仓库边界，请检查路径和权限。')
  }
  const target = path.join(root, name)
  check(path.dirname(target) === root, '新项目必须是父目录的直接子目录。')
  active()
  try { mkdirSync(target, { mode: 0o700 }) } catch (err) {
    throw new Notice(err.code === 'EEXIST' ? '同名文件或目录已存在，请更换项目名。' : '无法创建项目目录，请检查路径和权限。')
  }
  const files = []
  const dirs = new Map()
  function verify() {
    active()
    directory(target, dirs.get(target))
  }
  try {
    dirs.set(target, directory(target))
    for (const [file, content] of Object.entries(templates(name))) {
      verify()
      let parent = target
      for (const part of file.split('/').slice(0, -1)) {
        parent = path.join(parent, part)
        if (!dirs.has(parent)) mkdirSync(parent, { mode: 0o700 })
        dirs.set(parent, directory(parent, dirs.get(parent)))
      }
      writeFileSync(path.join(target, file), content, { flag: 'wx', mode: 0o600 })
      files.push(file)
    }
  } catch (err) {
    const reason = err instanceof Notice ? err.message : '请检查路径、重名和写入权限。'
    throw new Notice(`已保留目录 ${target}，完成 ${files.length} 个模板文件，未初始化 Git。${reason}`)
  }
  const warnings = []
  try { await initGit(ctx, root, target, verify, signal) } catch (err) {
    const reason = err instanceof Notice ? err.message : '请检查本机 Git 是否可用及目录权限。'
    warnings.push(`已保留 ${files.length} 个模板文件，未确认 Git 初始化完成。${reason}`)
  }
  try { verify() } catch {
    throw new Notice(`已在 ${target} 完成 ${files.length} 个模板文件。${warnings.length ? 'Git 初始化状态待核对。' : '已初始化 Git。'}会话或目录已变化，请重新核对目标。`)
  }
  return { path: target, name, git: !warnings.length, files, warnings }
}
