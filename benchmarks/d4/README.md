# D4 · 两个绿灯和一条失败的原始断言

[返回首页](../../README.md) · [评测设计](../results/README.md) · [演示脚本](replay.py)

**目标**　修复 python-dotenv 的 `get_cli_string`，使显式空值不会丢失、包含空格的路径不会拆成多个参数，同时保留省略参数时的行为。D4 是本项目的样本编号。

## 产品演示

[从工单审批到 PR 预览（MP4，2 分 40 秒）](D4.mp4) · [动态预览](D4-preview.gif) · [中文字幕（SRT）](D4.srt)

这段导览用一张工单介绍 CodeVerdict 如何决定代码能否交付。审批命令按 P-101 工单重现。运行部分使用已有候选补丁，结合离线 pytest 输出和历史实跑记录重新排版，配有中文合成旁白和字幕。画面中的进度栏为演示标注。原实验没有从零生成首版补丁，也没有创建远端 PR。

| 时间 | 操作与判断 |
|---|---|
| 00:14 | 用 /tickets 检查任务范围 |
| 00:28 | 用 /acceptance 确认文件、符号和独立 pytest 节点 |
| 00:40 | 批准工单并启动流程，记录基线已有失败 |
| 01:17 | 用原测试检查源码，发现确定回归 |
| 01:30 | 将失败证据交给 Codex，自动返修并复验 |
| 02:11 | 核对候选提交与已验证提交，生成 PR 预览 |

## 本地回放

在 CodeVerdict 根目录、已激活的 Python 3.11+ 虚拟环境下运行。需要 Git 2.23+。如已有包含 [d6c0b96](https://github.com/theskumar/python-dotenv/commit/d6c0b9638349a7dd605d60ee555ff60421c1a594) 的本地 python-dotenv 副本，可跳过克隆命令并替换路径。首次安装和克隆需要联网。

```bash
python -m pip install -e ".[dev]" click
git clone https://github.com/theskumar/python-dotenv.git ../python-dotenv
python benchmarks/d4/replay.py --repo ../python-dotenv
```

回放只读取本地仓库，在临时副本提交两个独立候选，不下载模型、不执行开发 Agent、不推送。脚本校验[补丁哈希、验收文件与 Git 树](manifest.json)。为便于快速演示，仅收集基线的 `test_utils.py` 和独立验收。预期输出节选如下。

```text
BASE      upstream PASS    acceptance FAIL
INITIAL   branch PASS      acceptance PASS    frozen BLOCK
tests/test_utils.py::test_to_cli_string
...
REPAIRED  branch PASS      acceptance PASS    frozen PASS
Replay verified. No agent, push or pull request.
```

程序退出码为 0 表示两次判定均与预期一致。每份补丁都从同一个基线应用，切勿把第二份叠加到第一份上。

## 读懂失败证据

1. **检查新需求。** [外部验收](acceptance.txt) 用 `shlex.split` 验证空值和路径如何拆分。基线无法通过，两个候选都能通过。
2. **看首版的测试变化。** [初始补丁](initial.patch) 让带空格的值使用单引号，同时将原测试中的精确字符串比较改成参数列表比较。两种写法对 POSIX 参数解析等价。
3. **恢复原检查。** [正式隔离门禁](../../backend/app/services/frozen_pytest.py) 在基线副本中只还原候选的 `src/dotenv/__init__.py`，保留原版 `tests/test_utils.py`。原测试要求返回字符串保留双引号。

```diff
- dotenv set SECRET "a b"
+ dotenv set SECRET 'a b'
```

4. **复核返修。** 历史实跑将提交号、节点与断言差异传给 Codex。[返修补丁](repaired.patch) 恢复普通带空格值的双引号格式，保留原断言，并增加空值、省略参数、带空格路径和特殊字符测试。离线脚本重放已保存的结果。

## 历史全量实跑

下表来自 17 份同补丁对照中的 D4，包含模型返修和全量测试。演示命令只复核关键机制，不会产生下面的全套计数和耗时。

| 证据 | 首版 | 返修版 |
|---|---|---|
| 外部验收 | 通过 | 通过 |
| 基线原有通过项 | 保留 125/126 | 保留 126/126 |
| 新增失败 | `test_to_cli_string` | 0 |
| 模型 QA / 单审 | 确定回归后直接退修 | PASS / APPROVED |
| 交付 | 拦截 | 本地模拟交付 |

审批后 109.2 秒，自动返修 1 轮。Windows 基线另有 15 个已知失败，按节点排除。这个案例展示了如何发现**既有测试约束被放宽**。若产品明确要求改变字符串格式，应先更新审批依据，避免将预期的行为变化误判为回归。

补丁含 python-dotenv 的上游代码片段，见[上游许可](LICENSE.python-dotenv)。人工注入实验中的 D4 另测 `-q` 参数丢失，不重复计入本例。
