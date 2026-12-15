"""Backend-independent interfaces for typed agent decisions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import fsum, isfinite
from time import perf_counter
from typing import Generic, Protocol, TypeVar

from jevgate.calibration import TemperatureScaler


DEFAULT_SCORE_ANCHORS = (0.0, 1.0)
_IDENTITY_SCALER = TemperatureScaler()


class DecisionKind(str, Enum):
    CHOICE = "choice"
    SCORE = "score"
    VERIFY = "verify"


@dataclass(frozen=True)
class DecisionRequest:
    kind: DecisionKind
    text: str
    labels: tuple[str, ...]
    evidence: str | None = None


class DecisionBackend(Protocol):
    def predict_logits(self, request: DecisionRequest) -> Mapping[str, float]:
        """Return one finite raw score per requested label."""
        ...


Value = TypeVar("Value")


@dataclass(frozen=True)
class DecisionResult(Generic[Value]):
    value: Value
    probabilities: dict[str, float]
    confidence: float
    latency_ms: float
    logits: dict[str, float]


def _predict(
    backend: DecisionBackend, request: DecisionRequest, scaler: TemperatureScaler
) -> tuple[dict[str, float], dict[str, float]]:
    if not request.text.strip():
        raise ValueError("Decision text must not be empty.")
    predictions = backend.predict_logits(request)
    if predictions.keys() != set(request.labels):
        raise ValueError("Backend must return a logit for exactly each requested label.")
    logits = {label: predictions[label] for label in request.labels}
    return logits, scaler.probabilities(logits)


class Choice:
    """Pick one label from the caller's candidate set."""

    def __init__(self, backend: DecisionBackend, *, scaler: TemperatureScaler = _IDENTITY_SCALER) -> None:
        self.backend = backend
        self.scaler = scaler

    def decide(self, text: str, options: Sequence[str]) -> DecisionResult[str]:
        start = perf_counter()
        if isinstance(options, str):
            raise ValueError("Options must be a sequence of labels.")
        labels = tuple(options)
        if len(labels) < 2 or any(not label.strip() for label in labels):
            raise ValueError("Choice requires at least two non-empty labels.")
        if len(set(labels)) != len(labels):
            raise ValueError("Choice labels must be distinct.")

        request = DecisionRequest(DecisionKind.CHOICE, text, labels)
        logits, probabilities = _predict(self.backend, request, self.scaler)
        winner = max(labels, key=logits.__getitem__)
        return DecisionResult(
            winner, probabilities, probabilities[winner], (perf_counter() - start) * 1000, logits
        )


class Score:
    """Return the weighted mean of score anchors and confidence in the top anchor."""

    def __init__(self, backend: DecisionBackend, *, scaler: TemperatureScaler = _IDENTITY_SCALER) -> None:
        self.backend = backend
        self.scaler = scaler

    def decide(self, text: str, anchors: Sequence[float] = DEFAULT_SCORE_ANCHORS) -> DecisionResult[float]:
        start = perf_counter()
        values = tuple(float(anchor) for anchor in anchors)
        if len(values) < 2 or any(not isfinite(value) for value in values):
            raise ValueError("Score requires at least two finite anchors.")
        if any(low >= high for low, high in zip(values, values[1:])):
            raise ValueError("Score anchors must be strictly increasing.")

        labels = tuple(str(value) for value in values)
        request = DecisionRequest(DecisionKind.SCORE, text, labels)
        logits, probabilities = _predict(self.backend, request, self.scaler)
        value = fsum(anchor * probability for anchor, probability in zip(values, probabilities.values()))
        return DecisionResult(
            value, probabilities, max(probabilities.values()), (perf_counter() - start) * 1000, logits
        )


class Verify:
    """Check a candidate output against supplied evidence or a policy."""

    def __init__(self, backend: DecisionBackend, *, scaler: TemperatureScaler = _IDENTITY_SCALER) -> None:
        self.backend = backend
        self.scaler = scaler

    def decide(self, text: str, *, evidence: str) -> DecisionResult[bool]:
        start = perf_counter()
        if not evidence.strip():
            raise ValueError("Verify requires non-empty evidence.")

        request = DecisionRequest(DecisionKind.VERIFY, text, ("fail", "pass"), evidence)
        logits, probabilities = _predict(self.backend, request, self.scaler)
        passed = logits["pass"] > logits["fail"]
        return DecisionResult(
            passed, probabilities, max(probabilities.values()), (perf_counter() - start) * 1000, logits
        )
