"""Export data/build/chunks.jsonl to CSV keeping only the fields whose value
is not identical in every record (read-only on the dataset).

Output: data/reports/chunks_review.csv  (utf-8-sig, all cells quoted)
Constant fields are listed on stdout so nothing is dropped silently.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "build" / "chunks.jsonl"
OUT = ROOT / "data" / "reports" / "chunks_review.csv"


def cell(value: object) -> str:
    """Flatten any JSON value into a single-line CSV cell."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, dict)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    return " ".join(text.split())


def main() -> int:
    recs = [json.loads(line) for line in CHUNKS.read_text("utf-8").splitlines() if line.strip()]
    keys = list(recs[0])

    const: list[str] = []
    for key in keys:
        if len({json.dumps(r.get(key), ensure_ascii=False, sort_keys=True) for r in recs}) == 1:
            const.append(key)
    varying = [k for k in keys if k not in const]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(varying)
        for rec in recs:
            w.writerow([cell(rec.get(k)) for k in varying])

    print(f"rows={len(recs)} cols_total={len(keys)} cols_written={len(varying)}")
    print(f"dropped_constant({len(const)})={';'.join(const)}")
    print(f"out={OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
