# -*- coding: utf-8 -*-
"""اکسل دور دوم: دقیقاً دو شیت.

  شیت «چانک‌ها» : هر ۴۸۵۷ چانک + **تمام** ستون‌های موجود در chunks.jsonl
                 (فیلدهای لیستی/دیکشنری به JSON تبدیل می‌شوند)
  شیت «سؤال‌ها» : هر ۳۱۲۷ چانک سؤال → به کدام چانک وصل است + نوع + سبک + سایر متادیتا

خروجی: data/reports/manasek_chunks_questions.xlsx
اجرا : .\\.venv\\Scripts\\python.exe -X utf8 scripts\\export_chunks_questions.py
"""
from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "data" / "build"
OUT = ROOT / "data" / "reports" / "manasek_chunks_questions.xlsx"

CELL_MAX = 32000
HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
HEAD_FONT = Font(color="FFFFFF", bold=True)

# ترجیح ترتیب ستون‌ها در شیت چانک‌ها (باقی به‌صورت خودکار اضافه می‌شوند)
LEAD = [
    "chunk_id", "chunk_kind", "doc_id", "internal_id", "issue_no", "title", "title_raw",
    "path_string", "depth", "lv1", "lv2", "lv3", "lv4", "lv5", "lv6",
    "question_text", "answer_text", "question_source", "question_style",
    "qa_needs_review", "header_text", "text_norm", "text_display", "arabic_text_normalized",
    "parent_chunk_id", "n_body_chars", "n_chars", "n_tokens", "n_lines", "n_tokens_body",
    "n_arabic_segments", "sibling_pos", "sibling_count", "doc_index", "source_file",
    "xpath", "char_start", "char_end", "normalize_config_version", "schema_version",
]
# این دو هرگز ستون نمی‌شوند (متن تکراری/بسیار بزرگ)
DROP = {"text_embed", "path_raw", "synthetic_questions"}


def load(name: str) -> list[dict]:
    p = BUILD / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def cell(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "بله" if v else ""
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    return str(v).replace("\r", "")[:CELL_MAX]


def style_sheet(ws, headers: list[str], widths: dict[str, int]) -> None:
    for i, h in enumerate(headers, start=1):
        c = ws.cell(row=1, column=i)
        c.fill, c.font = HEAD_FILL, HEAD_FONT
        c.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(i)].width = min(widths.get(h, 18), 80)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    for row in ws.iter_rows(min_row=2, max_row=min(ws.max_row, 60)):
        for c in row:
            c.alignment = Alignment(vertical="top", readingOrder=1)


def ordered_headers(rows: list[dict]) -> list[str]:
    keys: set[str] = set()
    for r in rows:
        keys |= set(r)
    keys -= DROP
    head = [k for k in LEAD if k in keys]
    rest = sorted(keys - set(head) - set(DROP))
    tail = sorted(k for k in keys if k in DROP and k != "text_embed")
    return head + rest + tail


def main() -> int:
    chunks = load("chunks.jsonl")
    qmeta = {r["internal_id"]: r for r in load("questions.jsonl")}
    by_cid = {c["chunk_id"]: c for c in chunks}

    wb = Workbook()
    ws = wb.active
    ws.title = "چانک‌ها"
    content = [c for c in chunks if c.get("chunk_kind") in ("issue", "qa")]
    headers = ordered_headers(content)
    ws.append(headers)
    for c in content:
        ws.append([cell(c.get(h)) for h in headers])
    style_sheet(ws, headers, {"text_norm": 80, "text_display": 80, "arabic_text_normalized": 60,
                              "question_text": 60, "answer_text": 80, "title": 45, "path_string": 45,
                              "header_text": 45, "synthetic_questions": 60, "chunk_id": 24,
                              "parent_chunk_id": 26, "xpath": 40, "citations": 50, "footnotes": 50})
    print("sheet چانک‌ها:", ws.max_row - 1, "rows,", len(headers), "cols")

    # ── شیت ۲: سؤال‌ها ────────────────────────────────────────────────────
    q2 = wb.create_sheet("سؤال‌ها")
    h2 = ["chunk_id", "متن سؤال", "نوع سؤال", "سبک", "چانک والد (chunk_id)",
          "نوع والد", "عنوان والد", "مسیر والد", "doc", "internal_id",
          "تأییدشده", "مدل تولید", "زمان تولید", "توکن", "parent_question_count"]
    q2.append(h2)
    qcount: dict[str, int] = {}
    for c in chunks:
        if c.get("chunk_kind") == "question" and c.get("parent_chunk_id"):
            qcount[c["parent_chunk_id"]] = qcount.get(c["parent_chunk_id"], 0) + 1
    n_syn = n_docx = 0
    for c in chunks:
        if c.get("chunk_kind") != "question":
            continue
        src = c.get("question_source") or ""
        n_docx += src == "docx"
        n_syn += src == "synthetic"
        m = qmeta.get(c.get("internal_id") or "", {})
        pid = c.get("parent_chunk_id") or ""
        p = by_cid.get(pid, {})
        q2.append([
            c["chunk_id"],
            cell(c.get("question_text") or c.get("title")),
            "سؤال خودِ فایل" if src == "docx" else "سؤال مصنوعی",
            c.get("question_style") or ("(اصل فایل)" if src == "docx" else ""),
            pid,
            {"issue": "مسأله", "qa": "سؤال‌وجواب", "parent": "بخش"}.get(p.get("chunk_kind"), ""),
            cell(p.get("title") or p.get("path_string")),
            cell(p.get("path_string")),
            c.get("doc_id"), c.get("internal_id"),
            cell(c.get("validated")), cell(m.get("model")), cell(m.get("generated_at")),
            c.get("n_tokens"), qcount.get(pid, ""),
        ])
    style_sheet(q2, h2, {"متن سؤال": 80, "عنوان والد": 45, "مسیر والد": 45, "chunk_id": 24,
                         "چانک والد (chunk_id)": 26, "doc": 22, "internal_id": 18, "مدل تولید": 22})
    print(f"sheet سؤال‌ها: {q2.max_row - 1} rows (docx={n_docx} synthetic={n_syn})")

    wb.save(OUT)
    print(f"SAVED {OUT} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
