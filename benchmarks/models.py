"""Fit the shared offline models for the benchmark and the demo."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from benchmarks.dataset import Case, ROUTE_LABELS
from benchmarks.mock_judge import OfflineJudge
from jevgate.backends import LocalDiscriminativeBackend, SemanticRouterBackend, TrainingExample
from jevgate.calibration import CalibrationExample, TemperatureScaler
from jevgate.gateway import DecisionGateway, ThresholdPolicy
from jevgate.judge import LLMJudgeBackend
from jevgate.primitives import Choice, DecisionBackend, DecisionKind, DecisionResult, Verify


DEFAULT_THRESHOLD = 0.8


def predict_case(backend: DecisionBackend, case: Case) -> DecisionResult[str] | DecisionResult[bool]:
    if case.kind == DecisionKind.CHOICE:
        return Choice(backend).decide(case.text, ROUTE_LABELS)
    return Verify(backend).decide(case.text, evidence=case.evidence or "")


@dataclass(frozen=True)
class OfflineModels:
    local: LocalDiscriminativeBackend
    semantic: SemanticRouterBackend
    judge: LLMJudgeBackend
    scalers: dict[DecisionKind, TemperatureScaler]

    def gateway(self) -> DecisionGateway:
        return DecisionGateway(
            self.local, self.judge,
            policy=ThresholdPolicy(default=DEFAULT_THRESHOLD), scalers=self.scalers,
        )


def fit_offline_models(cases: Iterable[Case]) -> OfflineModels:
    cases = tuple(cases)
    training = [
        TrainingExample(case.kind, case.text, case.gold, case.evidence)
        for case in cases if case.split == "train"
    ]
    local = LocalDiscriminativeBackend(training)
    semantic = SemanticRouterBackend(training)
    judge = LLMJudgeBackend(mock_backend=OfflineJudge(local, semantic))

    calibration_rows: dict[DecisionKind, list[CalibrationExample]] = defaultdict(list)
    for case in cases:
        if case.split == "calibration":
            calibration_rows[case.kind].append(CalibrationExample(predict_case(local, case).logits, case.gold))
    scalers = {kind: TemperatureScaler.fit(examples) for kind, examples in calibration_rows.items()}
    return OfflineModels(local, semantic, judge, scalers)
