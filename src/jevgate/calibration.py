"""Fit one temperature on labeled calibration data."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import exp, fsum, isfinite, isinf, log


@dataclass(frozen=True)
class CalibrationExample:
    logits: Mapping[str, float]
    label: str


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be positive and finite.")

    def probabilities(self, logits: Mapping[str, float]) -> dict[str, float]:
        offsets = _scaled_offsets(logits, _maximum_logit(logits), self.temperature)
        weights = {label: exp(value) for label, value in offsets.items()}
        total = fsum(weights.values())
        return {label: weight / total for label, weight in weights.items()}

    @classmethod
    def fit(cls, examples: Iterable[CalibrationExample]) -> "TemperatureScaler":
        """Minimize mean negative log likelihood on a separate labeled split."""
        rows = []
        for example in examples:
            if example.label not in example.logits:
                raise ValueError("Calibration label must occur in its row's logits.")
            logits = dict(example.logits)
            rows.append((logits, _maximum_logit(logits), example.label))
        if not rows:
            raise ValueError("At least one labeled calibration example is required.")

        def loss(inverse_temperature: float) -> float:
            temperature = 1 / inverse_temperature
            losses = []
            for logits, maximum, label in rows:
                scaled = _scaled_offsets(logits, maximum, temperature)
                log_total = log(fsum(exp(value) for value in scaled.values()))
                losses.append((log_total - scaled[label]) / len(rows))
            return fsum(losses)

        # NLL is convex in inverse temperature. Bound T to [0.05, 20].
        low, high = 0.05, 20.0
        for _ in range(60):
            left = low + (high - low) / 3
            right = high - (high - low) / 3
            if loss(left) <= loss(right):
                high = right
            else:
                low = left
        fitted = (low + high) / 2
        baseline_loss = loss(1.0)
        if baseline_loss <= loss(fitted) + 1e-12:
            return cls()
        return cls(1 / fitted)


def _maximum_logit(logits: Mapping[str, float]) -> float:
    if len(logits) < 2 or any(not isfinite(value) for value in logits.values()):
        raise ValueError("At least two finite logits are required.")
    return max(logits.values())


def _scaled_offsets(
    logits: Mapping[str, float], maximum: float, temperature: float
) -> dict[str, float]:
    scaled = {}
    for label, value in logits.items():
        offset = value - maximum
        if isinf(offset) and temperature > 1:
            # Very large opposite-signed logits can overflow before division.
            scaled[label] = value / temperature - maximum / temperature
        else:
            scaled[label] = offset / temperature
    return scaled
