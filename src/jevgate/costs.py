"""A shared simulated System 2 token cost model for offline comparisons."""

from collections.abc import Sequence


def estimate_system2_tokens(text: str, labels: Sequence[str], evidence: str | None = None) -> int:
    """Add a fixed 160-token overhead to one token per four UTF-8 bytes, rounded up."""
    payload = "\n".join((text, evidence or "", *labels)).encode("utf-8")
    return 160 + (len(payload) + 3) // 4
