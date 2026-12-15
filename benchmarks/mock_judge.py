"""Offline System 2 surrogate for the benchmark's shared input schema."""

from decimal import Decimal
from math import log
import re

from jevgate.calibration import TemperatureScaler
from jevgate.primitives import DecisionBackend, DecisionKind, DecisionRequest


_ID = re.compile(r"\b[A-Z]{2,8}-\d+\b", re.IGNORECASE)
_RECORD = re.compile(r"^\s*([A-Z]{2,8}-\d+)\s*\|\s*[^=\n]+=(.+)$", re.IGNORECASE | re.MULTILINE)
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def record_evidence_supports(claim: str, evidence: str) -> bool | None:
    """Compare the claimed value with the cited record when the format is recognized."""
    matches = _RECORD.findall(evidence)
    ids = {item.casefold() for item in _ID.findall(claim)}
    if len(ids) != 1 or not matches:
        return None
    record_id = ids.pop()
    values = {value.strip().casefold() for item, value in matches if item.casefold() == record_id}
    if not values:
        return False
    if len(values) != 1:
        return None

    remaining = " ".join(_ID.sub("", claim).casefold().split())
    value = " ".join(values.pop().split())
    source_number = _NUMBER.match(value)
    if source_number:
        claims = list(_NUMBER.finditer(remaining))
        if len(claims) != 1:
            return None
        claim_number = claims[0]
        if Decimal(source_number[0].replace(",", "")) != Decimal(claim_number[0].replace(",", "")):
            return False
        unit = value[source_number.end():].strip()
        if unit:
            return re.match(r"\s*" + re.escape(unit) + r"(?!\w)", remaining[claim_number.end():]) is not None
        return True
    return re.search(r"\b" + re.escape(value) + r"\b", remaining) is not None


class OfflineJudge:
    """An explicit heuristic stand-in, trained only via its supplied component models."""

    def __init__(self, lexical: DecisionBackend, nearest: DecisionBackend) -> None:
        self._lexical = lexical
        self._nearest = nearest
        self._scaler = TemperatureScaler()

    def predict_logits(self, request: DecisionRequest) -> dict[str, float]:
        if request.kind == DecisionKind.VERIFY and request.evidence is not None:
            supported = record_evidence_supports(request.text, request.evidence)
            if supported is not None:
                winner = "pass" if supported else "fail"
                return {label: 3.0 if label == winner else 0.0 for label in request.labels}

        lexical = self._scaler.probabilities(self._lexical.predict_logits(request))
        nearest = self._scaler.probabilities(self._nearest.predict_logits(request))
        return {
            label: log(0.5 * lexical[label] + 0.5 * nearest[label])
            for label in request.labels
        }
