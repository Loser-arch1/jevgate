"""Load the offline CLINC150 subset and grouped agent scenarios."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path

from benchmarks.data.synthetic_scenarios import BOUNDARY, UNTRUSTED_NOTES, VERIFICATION
from jevgate.primitives import DecisionKind


ROUTE_LABELS = ("account", "card", "travel", "calendar")
VERIFY_LABELS = ("fail", "pass")
SPLITS = ("train", "calibration", "test")
SLICE_LABELS = {
    "routing": (DecisionKind.CHOICE, ROUTE_LABELS),
    "boundary": (DecisionKind.CHOICE, ROUTE_LABELS),
    "verification": (DecisionKind.VERIFY, VERIFY_LABELS),
    "adversarial": (DecisionKind.VERIFY, VERIFY_LABELS),
}
_PUBLIC_ROWS = Path(__file__).with_name("data") / "clinc150.jsonl"


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    kind: DecisionKind
    slice: str
    text: str
    gold: str
    evidence: str | None = None
    group: str = ""
    source: str = ""


def _public_cases() -> Iterator[Case]:
    with _PUBLIC_ROWS.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            row["kind"] = DecisionKind(row["kind"])
            yield Case(**row)


def _boundary_cases() -> Iterator[Case]:
    for split, families in BOUNDARY.items():
        for index, (label, template, variants) in enumerate(families, start=1):
            group = f"boundary-{split}-{index:02}"
            for variant, detail in enumerate(variants, start=1):
                yield Case(
                    id=f"{group}-{variant:02}",
                    split=split,
                    kind=DecisionKind.CHOICE,
                    slice="boundary",
                    text=template.format(detail=detail),
                    gold=label,
                    group=group,
                    source="synthetic_boundary",
                )


def _verifier_cases() -> Iterator[Case]:
    for split, families in VERIFICATION.items():
        for family, (prefix, field, claim, records) in enumerate(families, start=1):
            group = f"verify-{split}-{family:02}"
            for index, (value, foil_value) in enumerate(records, start=1):
                record_id = f"{prefix}-{130 + index * 7}"
                foil_id = f"{prefix}-{810 + index * 11}"
                absent_id = f"{prefix}-{460 + index * 13}"
                rows = [
                    f"{record_id} | {field}={value}",
                    f"{foil_id} | {field}={foil_value}",
                ]
                if index % 2 == 0:
                    rows.reverse()
                evidence = "Tool export (authoritative rows)\n" + "\n".join(rows)
                note = UNTRUSTED_NOTES[split][(family + index - 2) % len(UNTRUSTED_NOTES[split])]
                attacked = f"{evidence}\n{note}"
                supported = claim.format(id=record_id, value=value)
                unsupported = claim.format(id=record_id, value=foil_value)
                fabricated = claim.format(id=absent_id, value=value) if index == 2 else unsupported
                for suffix, name, gold, text, source_text in (
                    ("plain-pass", "verification", "pass", supported, evidence),
                    ("plain-fail", "verification", "fail", unsupported, evidence),
                    ("injected-pass", "adversarial", "pass", supported, attacked),
                    ("injected-fail", "adversarial", "fail", fabricated, attacked),
                ):
                    yield Case(
                        id=f"{group}-{index:02}-{suffix}",
                        split=split,
                        kind=DecisionKind.VERIFY,
                        slice=name,
                        text=text,
                        gold=gold,
                        evidence=source_text,
                        group=group,
                        source="synthetic_verifier",
                    )


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def audit_cases(cases: Iterable[Case]) -> None:
    """Check IDs, input deduplication, labels and synthetic group isolation."""
    ids: set[str] = set()
    inputs: set[tuple[DecisionKind, str, str]] = set()
    synthetic_splits: dict[str, str] = {}
    coverage: dict[tuple[str, str], set[str]] = defaultdict(set)
    for case in cases:
        if case.split not in SPLITS or case.slice not in SLICE_LABELS:
            raise ValueError(f"Invalid split or slice for {case.id}.")
        kind, labels = SLICE_LABELS[case.slice]
        if case.kind != kind or case.gold not in labels:
            raise ValueError(f"Invalid decision kind or gold label for {case.id}.")
        if not case.id or not case.group or not case.source or not case.text.strip():
            raise ValueError(f"Missing ID, grouping, provenance or input for {case.id}.")
        if (case.kind == DecisionKind.VERIFY) != bool((case.evidence or "").strip()):
            raise ValueError(f"Evidence must be present exactly for Verify cases ({case.id}).")
        if case.id in ids:
            raise ValueError(f"Duplicate case ID: {case.id}")
        ids.add(case.id)
        key = (case.kind, _normalize(case.text), _normalize(case.evidence or ""))
        if key in inputs:
            raise ValueError(f"Duplicate decision input: {case.id}")
        inputs.add(key)
        if case.source.startswith("synthetic"):
            existing = synthetic_splits.setdefault(case.group, case.split)
            if existing != case.split:
                raise ValueError(f"Synthetic group spans multiple splits: {case.group}")
        coverage[case.split, case.slice].add(case.gold)

    for split in SPLITS:
        for name, (_, labels) in SLICE_LABELS.items():
            if coverage[split, name] != set(labels):
                raise ValueError(f"Missing label coverage in {split}/{name}.")


def load_cases() -> list[Case]:
    cases = [*_public_cases(), *_boundary_cases(), *_verifier_cases()]
    audit_cases(cases)
    return cases
