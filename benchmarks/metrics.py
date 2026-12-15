"""Metrics shared by the main comparison and threshold sweeps."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True, slots=True)
class Observation:
    gold: str
    label: str
    confidence: float
    latency_ms: float = 0.0
    cost_tokens: int = 0
    escalated: bool = False


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered or not 0 <= fraction <= 1:
        raise ValueError("A quantile needs at least one observation and fraction in [0, 1].")
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def reliability(
    rows: Sequence[Observation], n_bins: int = 10
) -> tuple[float, list[dict[str, float | int]]]:
    if not rows or n_bins < 1:
        raise ValueError("Reliability needs at least one observation and one bin.")
    bins: list[list[Observation]] = [[] for _ in range(n_bins)]
    for row in rows:
        if not 0 <= row.confidence <= 1:
            raise ValueError("Confidence must lie in [0, 1].")
        index = min(int(row.confidence * n_bins), n_bins - 1)
        bins[index].append(row)

    points = []
    ece = 0.0
    for index, bucket in enumerate(bins):
        count = len(bucket)
        if count:
            accuracy = sum(row.gold == row.label for row in bucket) / count
            confidence = fsum(row.confidence for row in bucket) / count
            ece += count / len(rows) * abs(accuracy - confidence)
            points.append({
                "lower": index / n_bins, "upper": (index + 1) / n_bins,
                "confidence": confidence, "accuracy": accuracy, "count": count,
            })
    return ece, points


def accuracy_and_f1(rows: Sequence[Observation]) -> tuple[float, float]:
    if not rows:
        raise ValueError("Accuracy and F1 need at least one observation.")
    gold = Counter(row.gold for row in rows)
    predicted = Counter(row.label for row in rows)
    correct = Counter(row.gold for row in rows if row.gold == row.label)
    labels = sorted(gold.keys() | predicted.keys())
    return (
        correct.total() / len(rows),
        fsum(2 * correct[label] / (gold[label] + predicted[label]) for label in labels) / len(labels),
    )


def describe(rows: Sequence[Observation], baseline_tokens: int) -> dict[str, float | int]:
    if baseline_tokens <= 0:
        raise ValueError("Baseline token cost must be positive.")
    accuracy, macro_f1 = accuracy_and_f1(rows)
    latencies = [row.latency_ms for row in rows]
    tokens = sum(row.cost_tokens for row in rows)
    ratio = tokens / baseline_tokens
    return {
        "n": len(rows),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "p50_ms": percentile(latencies, 0.5),
        "p99_ms": percentile(latencies, 0.99),
        "tokens": tokens,
        "cost_ratio": ratio,
        "token_savings": 1 - ratio,
        "ece": reliability(rows)[0],
        "escalation_rate": sum(row.escalated for row in rows) / len(rows),
    }
