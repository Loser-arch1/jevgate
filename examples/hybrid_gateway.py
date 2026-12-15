"""Show one local decision and one offline System 2 escalation."""

from dataclasses import asdict
import json

from jevgate.backends import LocalDiscriminativeBackend, TrainingExample
from jevgate.calibration import CalibrationExample, TemperatureScaler
from jevgate.gateway import DecisionGateway, ThresholdPolicy
from jevgate.judge import LLMJudgeBackend
from jevgate.primitives import Choice, DecisionKind


def main() -> None:
    kind = DecisionKind.CHOICE
    options = ("expenses", "knowledge")
    fast = LocalDiscriminativeBackend([
        TrainingExample(kind, "报销 报销 记录 申请 报销", "expenses"),
        TrainingExample(kind, "政策 政策 手册 规定 政策", "knowledge"),
    ])
    raw_choice = Choice(fast)
    # These labeled examples are separate from training and from the two demo requests.
    calibration_rows = [
        ("历史报销", "expenses"),
        ("报销流程", "expenses"),
        ("公司政策", "knowledge"),
        ("报销制度", "knowledge"),
    ]
    scaler = TemperatureScaler.fit(
        CalibrationExample(raw_choice.decide(text, options).logits, gold)
        for text, gold in calibration_rows
    )

    mock = LocalDiscriminativeBackend([
        TrainingExample(kind, "报销记录 费用明细 账目", "expenses"),
        TrainingExample(kind, "报销政策 规则 员工手册", "knowledge"),
    ])
    gateway = DecisionGateway(
        fast,
        LLMJudgeBackend(mock_backend=mock),
        policy=ThresholdPolicy(default=0.8),
        scalers={kind: scaler},
    )
    print(f"Fitted temperature: {scaler.temperature:.3f}")
    for request in ("整理报销记录和报销申请", "报销政策"):
        routed = gateway.choice(request, options)
        print(json.dumps({
            "request": request,
            "raw_confidence": max(TemperatureScaler().probabilities(routed.system1.logits).values()),
            "escalated": routed.escalated,
            "final_tool": routed.decision.value,
            **asdict(routed),
        }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
