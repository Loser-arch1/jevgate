"""Confidence-based routing between a fast model and a fallback judge."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from types import MappingProxyType
from typing import Generic, TypeVar

from jevgate.calibration import TemperatureScaler
from jevgate.primitives import (
    DEFAULT_SCORE_ANCHORS,
    Choice,
    DecisionBackend,
    DecisionKind,
    DecisionResult,
    Score,
    Verify,
)


def _validate_threshold(value: float) -> None:
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Threshold must be finite and within [0, 1].")


class ThresholdPolicy:
    """Use a per-kind threshold unless the caller overrides it for a request."""

    def __init__(
        self, *, default: float = 0.8, per_kind: Mapping[DecisionKind, float] | None = None
    ) -> None:
        _validate_threshold(default)
        thresholds = dict(per_kind or {})
        for threshold in thresholds.values():
            _validate_threshold(threshold)
        self.default = default
        self.per_kind: Mapping[DecisionKind, float] = MappingProxyType(thresholds)

    def resolve(self, kind: DecisionKind, override: float | None = None) -> float:
        if override is not None:
            _validate_threshold(override)
            return override
        return self.per_kind.get(kind, self.default)


Value = TypeVar("Value")


@dataclass(frozen=True)
class GatewayResult(Generic[Value]):
    system1: DecisionResult[Value]
    system2: DecisionResult[Value] | None
    threshold: float
    latency_ms: float

    @property
    def escalated(self) -> bool:
        return self.system2 is not None

    @property
    def decision(self) -> DecisionResult[Value]:
        return self.system2 if self.system2 is not None else self.system1


class DecisionGateway:
    def __init__(
        self,
        system1: DecisionBackend,
        system2: DecisionBackend,
        *,
        policy: ThresholdPolicy | None = None,
        scalers: Mapping[DecisionKind, TemperatureScaler] | None = None,
    ) -> None:
        self.system1 = system1
        self.system2 = system2
        self.policy = policy if policy is not None else ThresholdPolicy()
        self._scalers = dict(scalers or {})
        self._identity = TemperatureScaler()

    def choice(
        self, text: str, options: Sequence[str], *, threshold: float | None = None
    ) -> GatewayResult[str]:
        return self._route(
            DecisionKind.CHOICE, threshold,
            lambda backend, scaler: Choice(backend, scaler=scaler).decide(text, options),
        )

    def score(
        self, text: str, anchors: Sequence[float] = DEFAULT_SCORE_ANCHORS, *, threshold: float | None = None
    ) -> GatewayResult[float]:
        return self._route(
            DecisionKind.SCORE, threshold,
            lambda backend, scaler: Score(backend, scaler=scaler).decide(text, anchors),
        )

    def verify(self, text: str, *, evidence: str, threshold: float | None = None) -> GatewayResult[bool]:
        return self._route(
            DecisionKind.VERIFY, threshold,
            lambda backend, scaler: Verify(backend, scaler=scaler).decide(text, evidence=evidence),
        )

    def _route(
        self,
        kind: DecisionKind,
        override: float | None,
        decide: Callable[[DecisionBackend, TemperatureScaler], DecisionResult[Value]],
    ) -> GatewayResult[Value]:
        start = perf_counter()
        threshold = self.policy.resolve(kind, override)
        fast = decide(self.system1, self._scalers.get(kind, self._identity))
        slow = None
        if fast.confidence < threshold:
            slow = decide(self.system2, self._identity)
        return GatewayResult(fast, slow, threshold, (perf_counter() - start) * 1000)
