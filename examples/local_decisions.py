"""Train the local backend on a few examples and run three agent decisions."""

from dataclasses import asdict
import json

from jevgate.backends import LocalDiscriminativeBackend, TrainingExample
from jevgate.primitives import Choice, DecisionKind, Score, Verify


def main() -> None:
    backend = LocalDiscriminativeBackend([
        TrainingExample(DecisionKind.CHOICE, "查我的报销记录和报销进度", "expenses"),
        TrainingExample(DecisionKind.CHOICE, "查公司的政策和员工手册", "knowledge"),
        TrainingExample(DecisionKind.SCORE, "汇总缺少明细，金额不完整", "0.0"),
        TrainingExample(DecisionKind.SCORE, "汇总包含完整明细、金额和凭证", "1.0"),
        TrainingExample(DecisionKind.VERIFY, "本次报销170元", "pass", "凭证记录报销170元"),
        TrainingExample(DecisionKind.VERIFY, "本次报销190元", "fail", "凭证记录报销180元"),
    ])

    verifier = Verify(backend)
    results = {
        "choice": Choice(backend).decide("整理上个月的报销记录", ("expenses", "knowledge")),
        "score": Score(backend).decide("汇总包含明细和凭证"),
        "verify_supported": verifier.decide("本次报销240元", evidence="凭证记录报销240元"),
        "verify_unsupported": verifier.decide("本次报销240元", evidence="凭证记录报销220元"),
    }
    print(json.dumps({name: asdict(result) for name, result in results.items()}, indent=2))


if __name__ == "__main__":
    main()
