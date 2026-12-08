# -*- coding: utf-8 -*-
"""دودِ آزمونِ ماژول استخراج: خروجی در فایل UTF-8 (کنسول فارسی‌زبان نیست)."""
from __future__ import annotations

import io
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from manasek_rag.extract import extract_blocks, integrity_report  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
out = io.StringIO()

blocks = extract_blocks(ROOT / "Manasek Haj.xml")
print(f"count={len(blocks)}", file=out)
print("with_id=", sum(1 for b in blocks if b.has_id), file=out)
print("path depth:", Counter(len(b.path) for b in blocks), file=out)
print("Arb blocks:", sum(1 for b in blocks if b.ar_texts), "total Arb:", sum(len(b.ar_texts) for b in blocks), file=out)
print("footnote blocks:", sum(1 for b in blocks if b.footnote_texts), "total fn:", sum(len(b.footnote_texts) for b in blocks), file=out)
print("kinds:", Counter(r.kind for b in blocks for r in b.refs), file=out)
print("citations:", sum(len(b.citations) for b in blocks), file=out)
print("empty text:", sum(1 for b in blocks if not b.display_text), file=out)
print("xpath sample:", [b.xpath for b in blocks[:3]], file=out)
print("offset sanity:", all(b.char_start > 0 for b in blocks), all(b.char_end > b.char_start for b in blocks), file=out)
print("lines>1:", sum(1 for b in blocks if len(b.lines) > 1), file=out)

print("\n".join(integrity_report(ROOT / "Manasek Haj.xml", ROOT / "Manasek Haj.json")), file=out)

print("\n=== 6 نمونه کامل ===", file=out)
for b in blocks[:2] + blocks[550:552] + [blocks[i] for i in range(len(blocks)) if blocks[i].m_id in {"160", "1080"}][:2]:
    print("-" * 70, file=out)
    print("id:", b.m_id, "| path:", " > ".join(b.path), file=out)
    print("xpath:", b.xpath, b.char_start, b.char_end, file=out)
    print("lines:", len(b.lines), file=out)
    print("text:", b.display_text[:900], file=out)
    print("ar:", b.ar_texts[:2], file=out)
    print("refs:", [(r.target, r.surface, r.kind) for r in b.refs][:8], file=out)
    print("cites:", [(c.source, c.kind, c.raw[:60]) for c in b.citations], file=out)

(ROOT / "data" / "reports").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "reports" / "smoke_extract.txt").write_text(out.getvalue(), encoding="utf-8")
print("wrote data/reports/smoke_extract.txt", len(out.getvalue()))
