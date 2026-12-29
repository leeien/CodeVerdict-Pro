# CodeVerdict

**从自然语言需求到可评审的 Pull Request。** CodeVerdict 在终端里组织需求审批、代码定位、Agent 开发、测试和评审。遇到回归时，它把失败的测试节点和断言差异交回开发 Agent，返修后重新验证。

[English](README.en.md) · [D4 离线演示](benchmarks/d4/README.md) · [架构与时序](docs/architecture.md) · [评测与数据](benchmarks/results/README.md) · [配置指南](docs/configuration.md)

[![CodeVerdict 产品演示，从工单审批到 PR 预览](benchmarks/d4/D4-preview.gif)](benchmarks/d4/D4.mp4)

[观看产品演示 · 从工单审批到 PR 预览（2 分 40 秒）](benchmarks/d4/D4.mp4) · [下载字幕](benchmarks/d4/D4.srt) · [复现步骤](benchmarks/d4/README.md)

## Agent 把测试也改了，怎么确认原来的行为还在？

在 python-dotenv 的一次修复中，Codex 正确处理了空字符串和带空格的路径。新需求验收通过，开发分支上的测试也通过了。但它还把原来要求双引号的测试改成了只比较解析后的参数。

```diff
- dotenv set SECRET "a b"
+ dotenv set SECRET 'a b'
```

两条命令的参数相同，调用方拿到的字符串却变了。CodeVerdict 在干净的基线副本里只应用生产源码改动，保留原测试。它定位到 `tests/test_utils.py::test_to_cli_string`，将断言差异交给 Codex。**1 轮返修后，原有通过项从 125/126 恢复到 126/126**，模型 QA 与单审通过。该次固定补丁回放从审批到本地模拟交付用时 109 秒。

[查看首版补丁](benchmarks/d4/initial.patch) · [查看返修补丁](benchmarks/d4/repaired.patch) · [在本地复现](benchmarks/d4/README.md)

## 工作流程

```mermaid
flowchart TD
    A["需求与仓库"] --> B["PM 草拟工单与验收标准"]
    B --> C["人工确认验收并批准"]
    K["代码图 · 语义检索 · 关键词搜索"] -.-> P
    C --> P["Planner 定位文件与符号"]
    P --> F["固定基线提交与已确认的 pytest 用例"]
    F --> D["Dev 在独立分支生成候选提交"]
    D --> T["运行分支测试，另用原测试验证源码改动"]
    T -->|新增失败| E["失败节点 · 断言差异 · 评审意见"]
    E -->|限次返修| D
    T -->|通过| Q["模型 QA 与代码评审"]
    Q -->|需修改| E
    Q -->|批准| V["核验提交 SHA"]
    V --> R["本地模拟交付或创建 PR"]
    classDef gate fill:#dff5ed,stroke:#13745d,color:#0a4135
    classDef repair fill:#fff1db,stroke:#b86811,color:#663507
    class F,T,V gate
    class E repair
```

上图展示常规 Python 路径。小修复可以走[快路径](docs/architecture.md#verified-fast-path)，评审可选单审或多角色评审。验证不完整、超出预算或返修轮数耗尽时，流程停止交付。

| 工程问题 | 设计与实现 |
|---|---|
| 怎样减少重复查找？ | [Planner](backend/app/services/planner.py) 根据代码图、符号和检索结果制定计划。定位充分时可提前结束检索。 |
| 谁决定验收条件？ | [工单审批](backend/app/core/tasks.py) 支持在开发前确认源码、符号、外部 pytest 节点和测试摘要。 |
| 怎样防止改断言掩盖回归？ | [隔离门禁](backend/app/services/frozen_pytest.py) 比较基线与候选的测试节点，识别新增失败、原通过项消失或被跳过。 |
| 如何确保发出的就是审过的代码？ | [流程编排](backend/app/services/orchestrator.py) 保留每轮验证记录，交付前核验分支、工作区和已验证的提交。 |

## 实测结果

在 Rich、Click、python-dotenv 上分别测量交付能力、同补丁评审和隔离检查。三组实验回答不同问题，样本有复用。

| 评测 | 对照 | 结果 |
|---|---|---|
| [从需求到交付](benchmarks/results/README.md#delivery) | 原生 Codex 与接入新门禁前的完整流程 | 原生解决 16/17，流程解决 14/17。双方共同解决的 13 项平均耗时为 85.9 秒和 319.1 秒。 |
| [同补丁回放](benchmarks/results/README.md#replay) | 固定 17 份原生补丁，比较门禁接入前后 | 解决数从 14 增至 15，冻结评分下错误放行从 1/15 降至 0/15。 |
| [离线回归注入](benchmarks/results/README.md#injected) | 10 份人工注入回归与 10 份配对合格补丁 | 常规测试检出 6/10，隔离门禁检出 10/10，合格对照误拦 0/10。额外耗时中位数 6.25 秒。 |

**结论与边界**　这批样本中，直接调用 Codex 更快，端到端解决数也更多。隔离检查的收益集中在已有测试覆盖、但候选补丁改动了断言的场景。补充复查仍发现未覆盖的兼容性问题。所有交付均为本地模拟，未创建远程 PR。

## 快速开始

需要 Python 3.11+ 和 Git。在项目根目录的虚拟环境中执行以下命令。

```bash
python -m pip install -e ".[dev]" click
codeverdict doctor
```

**先体验离线门禁**　准备包含指定提交的本地 python-dotenv 仓库后，执行以下命令。演示使用两份固定补丁，无需模型密钥。[准备仓库与预期输出](benchmarks/d4/README.md)

```bash
python benchmarks/d4/replay.py --repo ../python-dotenv
```

**运行完整流程**　登录选用的开发 CLI，或配置兼容的模型 API。可将 [.env.example](.env.example) 复制为 `.env`，在交互终端中用 `/settings` 和 `/models` 检查各阶段配置。首次试用建议保留以下设置。

```dotenv
DEMO_MODE=true
OPEN_REAL_PR=false
```

启动 `codeverdict`，逐步执行下列交互操作，按提示澄清需求，在批准前检查工单。

```text
/kb add https://github.com/pallets/click
Add a --dry-run flag to the CLI runner
/tickets
/approve all
/run
/review
```

开发 Agent 和测试会执行仓库代码。Git 副本隔离的是文件变更，处理不可信仓库时仍需受限运行环境。

## 开发与验证

```bash
python -m pytest tests/test_frozen_pytest.py tests/test_fast_path.py
python -m pytest
ruff check backend/app tests
```

[英文安装与命令手册](README.en.md) · [检索设计](docs/knowledge-base.md) · [Rich 端到端基准](benchmarks/e2e/README.md) · [贡献指南](CONTRIBUTING.md) · [MIT 许可](LICENSE)
