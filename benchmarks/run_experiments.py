"""Reproduce the four-strategy comparison, ablations, figures and report."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
import json
from os.path import relpath
from pathlib import Path
import platform
import random
from typing import Any

from benchmarks.dataset import Case, ROUTE_LABELS, VERIFY_LABELS, load_cases
from benchmarks.metrics import Observation, accuracy_and_f1, describe, percentile, reliability
from benchmarks.models import DEFAULT_THRESHOLD, fit_offline_models, predict_case
from jevgate.costs import estimate_system2_tokens
from jevgate.gateway import DecisionGateway
from jevgate.primitives import DecisionBackend, DecisionKind, DecisionResult


_ROOT = Path(__file__).resolve().parent.parent
_THRESHOLDS = tuple(index / 20 for index in range(21))
_STRATEGIES = ("system2", "semantic", "system1", "hybrid")
_CASE_QUOTAS = {"routing": 2, "boundary": 3, "verification": 2, "adversarial": 3}


@dataclass(frozen=True)
class EvaluatedCase:
    case: Case
    predictions: dict[str, Observation]
    calibrated_system1: Observation
    system2_tokens: int


def _observe(case: Case, result: DecisionResult[Any], **overrides: Any) -> Observation:
    if case.kind == DecisionKind.VERIFY:
        label = "pass" if result.value else "fail"
    else:
        label = str(result.value)
    return replace(Observation(case.gold, label, result.confidence, result.latency_ms), **overrides)


def _evaluate(
    cases: Sequence[Case],
    local: DecisionBackend,
    semantic: DecisionBackend,
    judge: DecisionBackend,
    gateway: DecisionGateway,
) -> list[EvaluatedCase]:
    evaluated = []
    for case in cases:
        labels = ROUTE_LABELS if case.kind == DecisionKind.CHOICE else VERIFY_LABELS
        cost = estimate_system2_tokens(case.text, labels, case.evidence)
        raw = _observe(case, predict_case(local, case))
        vector = _observe(case, predict_case(semantic, case))
        slow = _observe(case, predict_case(judge, case), cost_tokens=cost)
        if case.kind == DecisionKind.CHOICE:
            routed = gateway.choice(case.text, ROUTE_LABELS)
        else:
            routed = gateway.verify(case.text, evidence=case.evidence or "")
        hybrid = _observe(
            case, routed.decision, latency_ms=routed.latency_ms,
            cost_tokens=cost if routed.escalated else 0, escalated=routed.escalated,
        )
        evaluated.append(EvaluatedCase(
            case,
            {"system1": raw, "semantic": vector, "system2": slow, "hybrid": hybrid},
            _observe(case, routed.system1),
            cost,
        ))
    return evaluated


def _sweep(rows: Sequence[EvaluatedCase]) -> list[dict]:
    baseline = sum(row.system2_tokens for row in rows)
    points = []
    for mode in ("raw", "calibrated"):
        for threshold in _THRESHOLDS:
            selections = []
            for row in rows:
                fast = row.predictions["system1"] if mode == "raw" else row.calibrated_system1
                if fast.confidence < threshold:
                    selections.append(replace(row.predictions["system2"], escalated=True))
                else:
                    selections.append(fast)
            accuracy, macro_f1 = accuracy_and_f1(selections)
            points.append({
                "calibration": mode, "threshold": threshold, "split": "test",
                "accuracy": accuracy, "macro_f1": macro_f1,
                "cost_ratio": sum(item.cost_tokens for item in selections) / baseline,
                "escalation_rate": sum(item.escalated for item in selections) / len(rows),
                "ece": reliability(selections)[0],
            })
    return points


def _comparison(rows: Sequence[EvaluatedCase]) -> dict:
    baseline = sum(row.system2_tokens for row in rows)
    return {
        strategy: describe([row.predictions[strategy] for row in rows], baseline)
        for strategy in _STRATEGIES
    }


def _bootstrap(rows: Sequence[EvaluatedCase]) -> dict[str, float]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        hybrid_correct = row.predictions["hybrid"].label == row.case.gold
        local_correct = row.predictions["system1"].label == row.case.gold
        groups[row.case.group].append(int(hybrid_correct) - int(local_correct))
    clusters = [(sum(deltas), len(deltas)) for deltas in groups.values()]
    rng = random.Random(41)
    distribution = []
    for _ in range(1000):
        sample = rng.choices(clusters, k=len(clusters))
        distribution.append(sum(delta for delta, _ in sample) / sum(count for _, count in sample))
    return {
        "point": sum(delta for delta, _ in clusters) / len(rows),
        "low": percentile(distribution, 0.025), "high": percentile(distribution, 0.975),
    }


def _failure_cases(rows: Sequence[EvaluatedCase]) -> list[dict]:
    failures = [row for row in rows if any(p.label != row.case.gold for p in row.predictions.values())]
    selected = []
    groups = set()
    for slice_name, count in _CASE_QUOTAS.items():
        candidates = sorted(
            (row for row in failures if row.case.slice == slice_name),
            key=lambda row: (
                row.predictions["hybrid"].label == row.case.gold,
                -max(p.confidence for p in row.predictions.values() if p.label != row.case.gold),
                row.case.id,
            ),
        )
        gold_labels: set[str] = set()
        for diversify in (True, False):
            for row in candidates:
                if not count:
                    break
                if row.case.group in groups or (diversify and row.case.gold in gold_labels):
                    continue
                selected.append(row)
                groups.add(row.case.group)
                gold_labels.add(row.case.gold)
                count -= 1
    used = {row.case.id for row in selected}
    selected = (selected + [row for row in failures if row.case.id not in used])[:10]
    return [{
        **asdict(row.case),
        "predictions": {name: item.label for name, item in row.predictions.items()},
        "confidence": {name: item.confidence for name, item in row.predictions.items()},
        "escalated": row.predictions["hybrid"].escalated,
    } for row in selected]


def run() -> tuple[dict, list[EvaluatedCase]]:
    cases = load_cases()
    cal = [case for case in cases if case.split == "calibration"]
    test = [case for case in cases if case.split == "test"]
    models = fit_offline_models(cases)
    gateway = models.gateway()

    # Warm the inference paths with calibration inputs before measuring the held-out test.
    warmup = [next(case for case in cal if case.kind == kind) for kind in models.scalers]
    _evaluate(warmup, models.local, models.semantic, models.judge, gateway)
    rows = _evaluate(test, models.local, models.semantic, models.judge, gateway)
    raw_ece, raw_bins = reliability([row.predictions["system1"] for row in rows])
    cal_ece, cal_bins = reliability([row.calibrated_system1 for row in rows])
    ece_by_kind = {}
    for kind in models.scalers:
        subset = [row for row in rows if row.case.kind == kind]
        ece_by_kind[kind.value] = {
            "raw": reliability([row.predictions["system1"] for row in subset])[0],
            "calibrated": reliability([row.calibrated_system1 for row in subset])[0],
        }
    return {
        "counts": {split: dict(Counter(case.slice for case in cases if case.split == split))
                   for split in ("train", "calibration", "test")},
        "temperature": {kind.value: scaler.temperature for kind, scaler in models.scalers.items()},
        "threshold": DEFAULT_THRESHOLD,
        "strategies": _comparison(rows),
        "slices": {name: _comparison([row for row in rows if row.case.slice == name])
                   for name in _CASE_QUOTAS},
        "system1_ece": {"raw": raw_ece, "calibrated": cal_ece},
        "system1_ece_by_kind": ece_by_kind,
        "reliability": {"raw": raw_bins, "calibrated": cal_bins},
        "sweep": _sweep(rows),
        "bootstrap": _bootstrap(rows),
        "errors": _failure_cases(rows),
        "runtime": {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version()},
    }, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_ROOT / "benchmarks" / "results")
    parser.add_argument("--report", type=Path, default=_ROOT / "docs" / "RESEARCH_REPORT.md")
    args = parser.parse_args()
    results, rows = run()

    from benchmarks.plots import write_plots
    from benchmarks.report import render_report

    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    figures = args.output / "figures"
    write_plots(figures, results["strategies"], results["sweep"], results["reliability"])
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    figure_dir = Path(relpath(figures.resolve(), args.report.parent.resolve())).as_posix()
    args.report.write_text(render_report(results, figure_dir), encoding="utf-8")

    print(f"Evaluated {len(rows)} held-out cases")
    for name, metric in results["strategies"].items():
        print(
            f"{name:>8} accuracy={metric['accuracy']:.1%} macro-F1={metric['macro_f1']:.1%} "
            f"ECE={metric['ece']:.4f} token-savings={metric['token_savings']:.1%}"
        )
    print(f"Artifacts: {args.output}\nReport: {args.report}")


if __name__ == "__main__":
    main()
