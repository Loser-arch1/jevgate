"""Select a stable, deduplicated subset of the pinned upstream CLINC150 file."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


SHA256 = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
INTENTS = {
    "account": ("balance", "transactions", "transfer"),
    "card": ("card_declined", "damaged_card", "report_lost_card"),
    "travel": ("book_flight", "book_hotel", "flight_status"),
    "calendar": ("calendar", "calendar_update", "schedule_meeting"),
}
SPLITS = (("test", "test", 24), ("val", "calibration", 10), ("train", "train", 24))


def select(upstream: Path) -> list[dict]:
    blob = upstream.read_bytes()
    if sha256(blob).hexdigest() != SHA256:
        raise ValueError("CLINC150 file does not match the documented upstream SHA-256.")
    data = json.loads(blob)
    rows = []
    seen_text = set()
    for original_split, split, count in SPLITS:
        for label, intents in INTENTS.items():
            for intent in intents:
                candidates = [
                    (index, text)
                    for index, (text, source_intent) in enumerate(data[original_split])
                    if source_intent == intent
                ]
                candidates.sort(key=lambda candidate: sha256(
                    f"jevgate-v1|{original_split}|{candidate[0]}".encode()
                ).digest())
                subset = []
                for index, text in candidates:
                    normalized = " ".join(text.casefold().split())
                    if normalized in seen_text:
                        continue
                    seen_text.add(normalized)
                    subset.append({
                        "id": f"clinc-{original_split}-{index:05d}",
                        "split": split,
                        "kind": "choice",
                        "slice": "routing",
                        "text": text,
                        "gold": label,
                        "group": f"clinc150:{intent}",
                        "source": "clinc150",
                    })
                    if len(subset) == count:
                        break
                if len(subset) != count:
                    raise ValueError(f"Insufficient distinct rows in {original_split}/{intent}.")
                rows.extend(subset)
    return sorted(rows, key=lambda row: row["id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Path to upstream data_full.json.")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("clinc150.jsonl"))
    args = parser.parse_args()
    rows = select(args.upstream)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} distinct CLINC150 rows to {args.output}")


if __name__ == "__main__":
    main()
