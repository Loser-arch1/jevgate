# jevgate

面向 AI Agent 的决策网关。项目支持本地工具选择、评分和输出校验，按校准后的置信度升级到 System 2，并提供本地 Web Demo 和可复现的评测套件。

**主要实验结果**：在 432 条留出测试样本上，混合网关准确率为 **94.91%**，相对全量调用离线 System 2 Mock 估算节省 **78.61%** Token。温度缩放后的 System 1 测试集 ECE 从 2.57% 上升到 5.80%。[完整结果与误差分析](docs/RESEARCH_REPORT.md)

## 打开 Web Demo

在 macOS 或 Linux 上使用 Python 3.11 或更高版本。从项目根目录运行以下命令。安装依赖后，演示可离线运行，无需 API Key。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r app/requirements.txt
PYTHONPATH=src .venv/bin/python -m uvicorn app.demo:app --host 127.0.0.1 --port 8765
```

打开 [本地演示页](http://127.0.0.1:8765)，试用账户查询、模糊请求和凭证校验示例。页面展示 System 1 的概率分布、阈值、是否升级、端到端推理延迟及本次模拟 Token 节省。演示沿用评测训练和校准集，候选工具为账户、银行卡、旅行和日历。英文示例覆盖模型训练场景。System 2 使用离线 Mock，输出用于展示判断过程，页面不会调用实际工具。

接口接收 JSON 请求，便于从命令行检验同一路径。可以在另一个终端运行以下命令。

```bash
curl -sS http://127.0.0.1:8765/api/decisions \
  -H 'Content-Type: application/json' \
  -d '{"kind":"choice","text":"Please show my current account balance."}'
```

- [演示 API 定义](http://127.0.0.1:8765/openapi.json)
- [简历表述、演示讲稿与面试问答](docs/INTERVIEW_GUIDE.md)

## 在本地运行

以下命令适用于 macOS 和 Linux，请在包含本 README 的项目根目录运行。命令行示例只使用 Python 标准库，无需联网、下载模型或配置 API Key。

```bash
python3 --version
python3 -m venv .venv
PYTHONPATH=src .venv/bin/python -m jevgate --version
PYTHONPATH=src .venv/bin/python -m jevgate --help
```

版本命令应输出 `jevgate 0.1.0`，帮助命令应列出 `--help` 和 `--version`。`.venv` 为后续依赖提供独立环境，`PYTHONPATH=src` 让 Python 直接从源码目录载入包。

运行本地示例和单元测试。

```bash
PYTHONPATH=src .venv/bin/python examples/local_decisions.py
PYTHONPATH=src .venv/bin/python examples/hybrid_gateway.py
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

示例包含两次校验。Agent 两次都声称报销了 240 元，第一次凭证金额为 240 元，第二次为 220 元。查看 `verify_supported` 和 `verify_unsupported` 的 `value`，应分别为 `true` 和 `false`。

## 从一次工具选择理解设计

假设用户说「整理上个月的报销记录」。Agent 可以查内部知识库，也可以查询报销系统。

| 原语 | Agent 要问什么 | 示例输出（假设值） |
| --- | --- | --- |
| `Choice` | 这次该调用哪个工具？ | 报销系统 0.85，知识库 0.15 |
| `Score` | 这份汇总有多完整？ | 完整度 0.72（满分 1） |
| `Verify` | 汇总里的金额有来源数据支持吗？ | 通过 0.30，不通过 0.70 |

System 1 先做结构化判断。以工具选择为例，0.85 是它对首选工具给出的置信度。网关会先用已标注样本校准这类分数，再按当前任务的阈值决定是否升级。比如校准后的分数为 0.85，阈值为 0.80，就直接返回；如果分数为 0.60，就请 System 2 复核。Verifier 可以校验另一个步骤产生的输出，例如根据报销明细核对汇总金额。所有示例数字仅用于讲解。

## 本地后端怎么判断

`LocalDiscriminativeBackend` 用带标签的样本训练朴素贝叶斯分类器。它记录各标签下常见的英文单词和中文相邻字对，校验时还会检查证据中出现了声明里的哪些词和数字。相同金额可能对应不同凭证，词和数字的匹配只能提供线索。[校验失败案例](docs/RESEARCH_REPORT.md#典型失败案例)

`Choice`、`Score` 和 `Verify` 共享 `DecisionBackend` 接口。后端为每个候选标签返回一个原始分数，原语将分数转成总和为 1 的概率分布。返回值同时包含原始分数、置信度和实际测得的毫秒延迟。调用本地后端时，每个候选标签都要有对应的训练样本。

`Score` 的值是锚点的概率加权平均。例如，0 分和 1 分的概率分别为 0.25 和 0.75，连续评分就是 0.75。它的置信度是最高的单个锚点概率。

## 网关怎么决定是否升级

`TemperatureScaler.fit` 用独立的带标签校准集拟合一个正数 `T`。计算概率前，把原始分数除以 `T`。`T > 1` 会让分布更平缓，`0 < T < 1` 会让分布更集中。选择 `T` 时，代码最小化真实标签的平均负对数似然。实验用独立测试集评估校准效果。

`DecisionGateway` 支持为 Choice、Score 和 Verify 分别配置温度和阈值，也可为具体请求覆盖阈值。System 1 的校准置信度低于阈值时调用 System 2。达到阈值时直接返回 System 1。结果保留两层判断和端到端延迟。示例中，「整理报销记录和报销申请」留在本地，「报销政策」升级到 Mock。

`LLMJudgeBackend(mock_backend=...)` 用传入的本地后端模拟 System 2。要接真实服务，可传入 `model`、指向兼容服务的 `base_url`（例如以 `/v1` 结尾）和服务需要的 `api_key`。服务应支持 Chat Completions 的 JSON 对象响应。模型回报的概率在本阶段未做校准，兼容请求和响应使用模拟 HTTP 测试验证。兜底调用失败时，错误会传回给调用方。

## 复现实验

先安装绘图依赖，再从项目根目录运行实验。数据已经随项目提供，实验采用离线 System 2 Mock，全程无需 API Key。

```bash
.venv/bin/python -m pip install -r benchmarks/requirements.txt
PYTHONPATH=src .venv/bin/python -m benchmarks.run_experiments
```

脚本在 432 条留出样本上对比纯 System 2 Mock、向量相似度、未校准的本地模型和混合网关，生成指标、逐条预测、三张图和十个失败案例。Mock 包含可读的证据解析规则。Token 开销为模型化估算，延迟测量覆盖本地执行路径。

- [研究报告](docs/RESEARCH_REPORT.md)
- [数据来源、许可与切分](benchmarks/data/README.md)

## 项目结构

| 位置 | 内容 |
| --- | --- |
| [src/jevgate/](src/jevgate/) | 决策原语、可插拔后端、温度缩放与升级网关 |
| [app/](app/) | FastAPI 接口与 Web 演示 |
| [benchmarks/](benchmarks/) | 数据集、实验脚本、逐条预测和图表 |
| [examples/](examples/) | 本地推理和混合网关的最小示例 |
| [docs/](docs/) | 研究报告与面试指南 |
| [tests/](tests/) | 原语、网关、评测与 API 测试 |

## 参考设计

- Jev / System One 启发了结构化选择和打分接口。[TypeSafe 官方 Python SDK](https://github.com/typesafe-ai/typesafe-sdk-python)
- RouteLLM 启发了用不同路由阈值衡量成本和质量之间的取舍。[LMSYS RouteLLM](https://github.com/lm-sys/RouteLLM)
- Semantic Router 启发了向量相似度基线。[Aurelio Labs Semantic Router](https://github.com/aurelio-labs/semantic-router)
- 温度缩放使用单个参数调整模型概率。[Guo 等人的置信度校准论文](https://arxiv.org/abs/1706.04599)
