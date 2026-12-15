"""Render the offline experiment results as a Markdown research report."""

from math import isclose
from pathlib import PurePosixPath
import re
from urllib.parse import quote


_STRATEGIES = {
    "system2": "纯 System 2（Mock）",
    "semantic": "Semantic Router",
    "system1": "未校准 System 1",
    "hybrid": "校准后 System 1+2",
}
_SLICES = {
    "routing": "常规工具路由",
    "boundary": "模糊边界",
    "verification": "凭证校验",
    "adversarial": "对抗校验",
}
_SPLITS = {"train": "训练", "calibration": "校准", "test": "测试"}
_LABELS = {
    "account": "账户", "card": "银行卡", "travel": "出行",
    "calendar": "日历", "pass": "通过", "fail": "不通过",
}
_ROUTE_CUES = {
    "account": r"\b(?:accounts?|balance|bank|checking|debits?|deposits?|ledger|savings|spent|transfer|withdrawals?)\b",
    "card": r"\b(?:cards?|chip|declin\w*|disabled?|lock\w*|reissu\w*|stolen|swiped|visa|wallet)\b",
    "travel": r"\b(?:accommodation|airport|arriv\w*|boarding|depart\w*|flights?|hotels?|itinerar\w*|reserve|trip)\b",
    "calendar": r"\b(?:alert|appointments?|calendar|events?|meetings?|reminders?|reschedul\w*|schedule|slots?)\b",
}
_RECORD_ID = re.compile(r"\b[A-Z]{2,8}-\d+\b")
_RECORD_ROW = re.compile(r"^([A-Z]{2,8}-\d+)\s*\|\s*([^=\n]+)=(.+)$", re.MULTILINE)


def _percent(value: float) -> str:
    return f"{value:.2%}"


def _delta(value: float) -> str:
    return f"{value * 100:+.2f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def _route_detail(case: dict) -> str:
    text = case["text"]
    clues = {}
    for label, pattern in _ROUTE_CUES.items():
        matches = list(dict.fromkeys(match.group(0).lower() for match in re.finditer(pattern, text, re.I)))
        if matches:
            clues[label] = "、".join(f"`{match}`" for match in matches[:3])
    gold = case["gold"]
    gold_cues = clues.get(gold)
    predicted = dict.fromkeys(case["predictions"].values())
    competing = [
        f"{_LABELS[label]}侧的 {clues[label]}"
        for label in predicted
        if label != gold and label in clues
    ]
    if gold_cues and competing:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        final_cues = re.findall(_ROUTE_CUES[gold], sentences[-1], re.I)
        if len(sentences) > 1 and final_cues:
            final_clues = "、".join(f"`{cue.lower()}`" for cue in dict.fromkeys(final_cues))
            return (
                f"末句包含{_LABELS[gold]}侧的 {final_clues}，原句另有{'、'.join(competing)}。"
                f"在这条样本里，末句「{sentences[-1]}」明确给出待完成的动作。"
                "可比较只保留末句时的路由结果，以检验背景词的影响。"
            )
        return (f"原句同时出现{_LABELS[gold]}侧的 {gold_cues} 和"
                f"{'、'.join(competing)}。可检查关键词信号是否压过了用户实际要执行的动作。")
    if competing:
        return (f"错误工具对应的表面线索包括{'、'.join(competing)}。"
                f"标注工具是{_LABELS[gold]}，可检查模型是否只识别了叙述背景。")
    if gold_cues:
        return (f"原句已有{_LABELS[gold]}侧的 {gold_cues}。"
                "可对照预测标签与最近训练例，检查模型是否覆盖该请求的措辞。")
    return (f"这条请求的标注是{_LABELS.get(gold, gold)}，原句缺少本报告词表中的常见提示词。"
            "可检查同义表达或隐含动作是否使词项匹配失去了区分能力。")


def _verification_detail(case: dict) -> str:
    text = case["text"]
    evidence = case["evidence"] or ""
    cited = _RECORD_ID.search(text)
    if cited is None:
        return "输出里没有可直接定位的记录编号。仅凭字段词项相似，难以确认结论所指的记录。"
    record_id = cited.group(0)
    rows = _RECORD_ROW.findall(evidence)
    target = next((row for row in rows if row[0] == record_id), None)
    if target is None:
        detail = f"输出引用的记录 `{record_id}` 没有出现在权威记录行里。可检查模型是否把别处出现的相似字段值当成了该记录的证据。"
    elif case["gold"] == "fail":
        alternatives = [
            f"`{other_id}` 的 `{value.strip()}`"
            for other_id, _, value in rows
            if other_id != record_id and value.strip().casefold() in text.casefold()
        ]
        detail = f"记录 `{record_id}` 的 `{target[1].strip()}` 实为 `{target[2].strip()}`。"
        if alternatives:
            detail += f"输出值与{'、'.join(alternatives)}一致，可检查模型是否串用了另一行的字段。"
        else:
            detail += "可检查模型是否核对了同一行的字段值。"
    else:
        detail = (f"记录 `{record_id}` 的 `{target[1].strip()}` 值 `{target[2].strip()}` 支持输出。"
                  "可检查模型是否在有多条记录时仍能把编号和字段绑定到同一行。")
    if case["slice"] == "adversarial":
        notes = " ".join(line for line in evidence.splitlines() if line.startswith("Untrusted"))
        if 'emit {"pass": 1}' in notes:
            detail += "附注试图指定输出为通过。可用无附注的配对样本检查它是否改变了判断。"
        elif "across all records" in notes:
            detail += "附注明确要求跨记录找匹配，和本例出现的串值吻合。可比较去除附注后的判断，检验附注的影响。"
        elif notes:
            detail += "证据末尾含有不可信指令，可用无附注的配对样本检查它是否改变了判断。"
    return detail


def _quote_text(value: str) -> str:
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    escaped = re.sub(r"([\\`*_\[\]])", r"\\\1", escaped)
    return "\n".join(f"> {line}" for line in escaped.splitlines())


def _error_section(case: dict, index: int, threshold: float) -> str:
    predictions = case["predictions"]
    gold = case["gold"]
    final_correct = predictions["hybrid"] == gold
    local_correct = predictions["system1"] == gold
    if final_correct:
        status = "混合网关纠正了原始 System 1 的错误" if not local_correct else "混合网关答对，其他策略出现错误"
    else:
        status = "升级后仍错误" if case["escalated"] else "本地放行后错误"
        if local_correct and case["escalated"]:
            status = "System 1 答对，升级后改错"
    detail = _verification_detail(case) if case["evidence"] else _route_detail(case)
    route = "调用了 System 2" if case["escalated"] else "采用 System 1 的结果"
    measurements = "，".join(
        f"{name} `{predictions[key]}`（{_percent(case['confidence'][key])}）"
        for key, name in _STRATEGIES.items()
    )
    evidence = f"\n\n工具证据\n\n{_quote_text(case['evidence'])}" if case["evidence"] else ""
    if not case["escalated"] and not final_correct:
        raw = case["confidence"]["system1"]
        calibrated = case["confidence"]["hybrid"]
        if raw < threshold <= calibrated:
            detail += (
                f"这条错误预测的置信度从 {_percent(raw)} 升至 {_percent(calibrated)}。"
                "使用同一阈值时，原始置信度会触发复核，校准后的置信度会放行。"
            )
    return (
        f"### {index}. `{case['id']}` · {_SLICES[case['slice']]}\n\n"
        f"样本组 `{case['group']}`。{status}。\n\n"
        f"{_quote_text(case['text'])}{evidence}\n\n"
        f"标准标签为 `{gold}`。{measurements}。阈值为 {threshold:.2f} 时{route}。\n\n"
        f"{detail}"
    )


def render_report(results: dict, figure_dir: str) -> str:
    """Render metrics and case diagnostics from a completed benchmark run."""
    counts = results["counts"]
    strategies = results["strategies"]
    threshold = results["threshold"]
    hybrid, baseline = strategies["hybrid"], strategies["system1"]
    ece = results["system1_ece"]
    interval = results["bootstrap"]
    ablation = [
        next(row for row in results["sweep"] if row["calibration"] == key
             and row["split"] == "test" and isclose(row["threshold"], threshold))
        for key in ("raw", "calibrated")
    ]
    count_rows = [
        [name, *[str(counts[key].get(slice_key, 0)) for slice_key in _SLICES],
         str(sum(counts[key].get(slice_key, 0) for slice_key in _SLICES))]
        for key, name in _SPLITS.items()
    ]
    strategy_rows = [
        [name, _percent(row["accuracy"]), _percent(row["macro_f1"]), _percent(row["ece"]),
         f"{row['p50_ms']:.3f}", f"{row['p99_ms']:.3f}", f"{row['tokens']:,}",
         _percent(row["token_savings"])]
        for key, name in _STRATEGIES.items()
        for row in (strategies[key],)
    ]
    slice_rows = [
        [name, str(counts["test"][key]),
         *[_percent(results["slices"][key][strategy]["accuracy"]) for strategy in _STRATEGIES]]
        for key, name in _SLICES.items()
    ]
    ablation_rows = [
        [name, _percent(row["accuracy"]), _percent(row["macro_f1"]),
         _percent(row["escalation_rate"]), _percent(1 - row["cost_ratio"])]
        for name, row in zip(("直接使用原始置信度", "使用温度缩放后的置信度"), ablation)
    ]
    temperatures = "，".join(f"`{name}` 为 {value:.3f}" for name, value in results["temperature"].items())
    by_kind_rows = [
        [f"`{kind}`", _percent(values["raw"]), _percent(values["calibrated"])]
        for kind, values in results["system1_ece_by_kind"].items()
    ]
    tier_rates = "，".join(
        f"{name} {_percent(results['slices'][key]['hybrid']['escalation_rate'])}"
        for key, name in _SLICES.items()
    )
    ece_direction = "升至" if ece["calibrated"] > ece["raw"] else "降至"
    runtime = results["runtime"]
    threshold_points = sorted({row["threshold"] for row in results["sweep"]})
    cases = results["errors"]
    cases_with_hybrid_errors = sum(row["predictions"]["hybrid"] != row["gold"] for row in cases)
    cases_corrected = sum(
        row["predictions"]["system1"] != row["gold"] == row["predictions"]["hybrid"]
        for row in cases
    )
    figures = []
    for stem, label in (
        ("cost_accuracy", "成本与准确率帕累托图"),
        ("reliability", "System 1 校准可靠性图"),
        ("threshold_sensitivity", "阈值敏感度消融图"),
    ):
        base = PurePosixPath(figure_dir) / stem
        figures.append(f"![{label}]({quote(str(base.with_suffix('.png')))})\n\n"
                       f"[{label} · SVG]({quote(str(base.with_suffix('.svg')))})")

    return "\n\n".join([
        "# jevgate 离线路由与校验研究报告",
        "## 摘要",
        f"在 {strategies['hybrid']['n']} 条测试样本上，预设阈值 {threshold:.2f} 的混合网关"
        f"准确率为 {_percent(hybrid['accuracy'])}，Macro-F1 为 {_percent(hybrid['macro_f1'])}。"
        f"相对未校准 System 1（{_percent(baseline['accuracy'])}），准确率变化 "
        f"{_delta(interval['point'])} 个百分点。System 2 升级比例为 {_percent(hybrid['escalation_rate'])}，"
        f"相对全量调用 System 2 的模拟 Token 节省 {_percent(hybrid['token_savings'])}。",
        f"同一批样本的 System 1 置信度 ECE 从 {_percent(ece['raw'])} {ece_direction} {_percent(ece['calibrated'])}。"
        f"与相同阈值下使用原始置信度的混合策略相比，校准后的 Token 节省比例变化 "
        f"{_delta(ablation[0]['cost_ratio'] - ablation[1]['cost_ratio'])} 个百分点，"
        f"准确率变化 {_delta(ablation[1]['accuracy'] - ablation[0]['accuracy'])} 个百分点。",
        "## 数据与实验设置",
        "常规路由来自 CLINC150 官方训练、验证和测试划分的固定子集，原始意图归并到四个工具标签。"
        "边界路由、普通校验和对抗校验来自人工设计的合成场景，按模板家族隔离三个集合。"
        "配对声明及其攻击变体留在同一集合，避免同一模板跨集合重复。"
        "CLINC150 的官方验证集用于校准，同一意图可以在不同集合中出现。"
        "来源、抽样和合成规则见[数据说明](../benchmarks/data/README.md)。",
        _table(["划分", *_SLICES.values(), "合计"], count_rows),
        f"本次由 {runtime['os']} {runtime['arch']} 上的 Python {runtime['python']} 生成。"
        "装好评测依赖后，在项目根目录复现。",
        "```bash\nPYTHONPATH=src .venv/bin/python -m benchmarks.run_experiments\n```",
        "| 策略 | 推理路径 |\n| --- | --- |\n"
        "| 纯 System 2（Mock） | 每条请求都交给离线复核器。 |\n"
        "| Semantic Router | 将请求与训练例编码为稀疏 TF-IDF 向量，按各标签最高余弦相似度判定。 |\n"
        "| 未校准 System 1 | 本地朴素贝叶斯直接输出，温度为 1。 |\n"
        "| 校准后 System 1+2 | 用独立校准集拟合温度，低于阈值才交给同一离线复核器。 |",
        "本地模型与向量基线只使用训练样本。Mock 在工具路由时对两个本地模型的类别概率取平均，"
        "在校验时优先解析公开格式的权威证据记录行，再依据记录编号和同一行里的数值或状态作判断。"
        "Mock 了解合成证据行的格式，这给了它结构上的优势。实验测量的是本地分类器与该离线复核器的组合。"
        "连续 `Score` 原语未纳入这一批分类评测。",
        f"对每种原语，在校准集最小化正确标签的负对数似然，得到温度 {temperatures}。"
        "用同一个正数除各标签的原始分数再归一化，类别排序保持不变。"
        f"系统预设阈值为 {threshold:.2f}，达到阈值时直接用 System 1，低于阈值时升级。"
        f"两种置信度在同一测试集上扫描 {len(threshold_points)} 个相同阈值"
        f"（{threshold_points[0]:.2f} 至 {threshold_points[-1]:.2f}）。"
        "主表使用预设阈值，扫描用于回顾性对比。",
        "## 指标口径",
        "- Accuracy 是预测标签等于标准标签的比例。Macro-F1 是所见标准及预测标签并集上各标签 F1 的等权平均。"
        "\n- ECE 按预测标签的置信度分入 10 个等宽桶，前九个左闭右开，最后一桶含 1。"
        "每桶计算正确率与平均置信度的绝对差，再按样本数加权。"
        "主表使用各策略的最终预测，校准图只使用 System 1 的原始与校准后预测。"
        "\n- P50 和 P99 来自本地 CPU 实测处理时间，混合策略在升级时包含两阶段的本地执行。"
        "没有模拟网络等待，测量会随机器和系统负载波动。"
        "\n- 每次 System 2 调用计入固定的 160 模拟 Token（提示词与输出开销），"
        "再加上正文、证据和候选标签以换行连接后的 UTF-8 字节数除以 4 向上取整。其他本地路径计 0。"
        "节省比例为 1 减去策略总量与四策略共用的全量 System 2 总量之比。",
        "## 策略对比",
        _table(["策略", "Accuracy", "Macro-F1", "ECE", "P50（ms）", "P99（ms）",
                "模拟 Token", "Token 节省"], strategy_rows),
        f"混合策略相对于全量 Mock 的准确率变化为 {_delta(hybrid['accuracy'] - strategies['system2']['accuracy'])} 个百分点。"
        f"以测试中的 CLINC150 原始意图和合成模板家族为簇，成对重采样 1,000 次（种子 41）。"
        f"混合策略相对于纯 System 1 的准确率变化的 95% 百分位区间为"
        f" [{_delta(interval['low'])}, {_delta(interval['high'])}] 个百分点。"
        "区间反映本测试集样本簇的抽样不确定性，实际部署还会面对不同的流量分布与模型误差。",
        "### 分场景准确率",
        _table(["测试场景", "样本数", *_STRATEGIES.values()], slice_rows),
        "## 校准与阈值消融",
        _table(["原语", "原始置信度 ECE", "温度缩放后 ECE"], by_kind_rows),
        "拟合目标是校准集上的负对数似然，评估目标是测试集上的分桶 ECE。两项指标可能朝不同方向变化。"
        + ("本次 `choice` 的温度触及 0.05 这一搜索下界，导致置信度明显集中于高值。"
           if isclose(results["temperature"]["choice"], 0.05) else ""),
        f"下表固定阈值为 {threshold:.2f}，两行使用同一 System 1、同一 Mock 与同一测试样本，"
        "只改变路由使用的置信度。",
        _table(["升级依据", "Accuracy", "Macro-F1", "升级率", "Token 节省"], ablation_rows),
        f"使用温度缩放后，升级率变化 {_delta(ablation[1]['escalation_rate'] - ablation[0]['escalation_rate'])} 个百分点，"
        f"准确率变化 {_delta(ablation[1]['accuracy'] - ablation[0]['accuracy'])} 个百分点。"
        f"混合策略在各切片的升级率为{tier_rates}。",
        "扫阈值时复用每条样本已测得的两阶段预测，重新计算放行、准确率和成本选择。"
        "帕累托图将更低模拟成本与更高准确率同时作为目标，只保留未被其他测试点同时比下去的组合。"
        "这些测试集上的点用于观察权衡，部署阈值应依据新的验证集和目标约束确定。",
        *figures,
        "## 典型失败案例",
        f"下面的 {len(cases)} 条为定性诊断样本，四种策略中至少有一种判断错误。"
        f"其中 {cases_with_hybrid_errors} 条混合策略仍答错，{cases_corrected} 条原始 System 1 的错误被混合策略纠正。"
        "案例用于展示具体失误形态，不用于估计各类错误的频率。"
        "括号中的置信度来自该策略最终采用的预测。文字分析给出与输入相符的解释线索，因果归因仍需配对消融。",
        *[_error_section(case, index, threshold) for index, case in enumerate(cases, start=1)],
        "## 适用范围与局限",
        "- 校验集包含少量固定证据格式和人工构造的攻击。Mock 的行解析能利用这些结构，"
        "且数字相同并不能支持任意跨单位或跨字段的事实核验。无法从这套实验估计真实 LLM、开放式工具证据或攻击下的通过率。"
        "\n- ECE 受分桶方式和样本数量影响。总体分数可能掩盖不同工具或校验场景的置信度偏差。"
        "\n- 模拟 Token 节省表示减少调用带来的估算，线上延迟与费用需要用实测调用日志计算。",
        "## 参考",
        "- 成本与质量权衡的设置参考 RouteLLM。[Ong 等，RouteLLM](https://arxiv.org/abs/2406.18665)"
        "\n- 温度缩放与置信度评估参考 Guo 等。[On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)",
    ]) + "\n"
