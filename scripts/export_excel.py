# -*- coding: utf-8 -*-
"""ریختن تمام خروجی‌های تولیدشده در یک فایل اکسل (شیت‌های جدا).

خروجی: data/reports/manasek_all.xlsx
  راهنما        — شرح شیت‌ها و شمارها
  چانک‌ها       — هر ۴۸۵۷ چانک (همه kinds) با متن کامل
  پرسش‌وپاسخ    — ۵۸۴ چانک qa با پرسش/پاسخ جدا +フラگ بازبینی
  سؤال‌ها       — ۳۱۲۷ چانک سؤال + والد + منبع (docx|synthetic)
  سؤال-سبک     — ۵۷۳۰ سؤال تولیدی + سبک + validate
  والد‌ها       — ۱۹۴ والد (بخش‌ها)
  ارجاع‌ها      — یال‌های refs.jsonl + refs درون‌چانکی issue
  ارجاع-qa     — ۴۶ یال qa→کتاب (validated=false تا بازبینی)
  استناد-پانوشت — citations/footnotes چانک‌های issue

اجرا:  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\export_excel.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "data" / "build"
OUT = ROOT / "data" / "reports" / "manasek_all.xlsx"

CELL_MAX = 32000  # سقف اکسل ۳۲۷۶۷
HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
HEAD_FONT = Font(color="FFFFFF", bold=True)


def load(name: str) -> list[dict]:
    p = BUILD / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def s(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    txt = str(v).replace("\r", "")
    return txt[:CELL_MAX]


def add_sheet(wb: Workbook, title: str, headers: list[str], rows: list[list], widths: list[int]) -> None:
    ws = wb.create_sheet(title[:31])
    ws.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=c)
        cell.fill = HEAD_FILL
        cell.font = HEAD_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = min(widths[c - 1], 90)
    for r in rows:
        ws.append([s(x) for x in r])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{ws.max_row}"
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=False, readingOrder=1)
    print(f"sheet {title!r}: {len(rows)} rows")


def main() -> int:
    chunks = load("chunks.jsonl")
    parents = load("parents.jsonl")
    refs = load("refs.jsonl")
    questions = load("questions.jsonl")
    styles = load("questions_styles.jsonl")

    # نگاشت والد → عنوان/مسیر برای شیت سؤال‌ها
    by_cid = {c["chunk_id"]: c for c in chunks}

    def parent_desc(qc: dict) -> tuple[str, str]:
        pid = qc.get("parent_chunk_id") or ""
        p = by_cid.get(pid)
        if p:
            return pid, (p.get("title") or p.get("path_string") or "")[:200]
        return pid, ""

    wb = Workbook()
    wb.remove(wb.active)

    # ── ۱) چانک‌ها ────────────────────────────────────────────────────────
    rows = []
    for c in chunks:
        rows.append([
            c["chunk_id"], c.get("chunk_kind"), c.get("doc_id"), c.get("internal_id"),
            c.get("issue_no"), c.get("title"), c.get("path_string"),
            c.get("n_body_chars"), c.get("n_tokens"),
            "YES" if c.get("qa_needs_review") else "",
            c.get("question_source"), c.get("parent_chunk_id"),
            c.get("text_norm"), c.get("text_display"),
        ])
    add_sheet(wb, "چانک‌ها",
              ["chunk_id", "kind", "doc", "internal_id", "شماره‌مسأله", "عنوان", "مسیر",
               "حجم‌کاراکتر", "توکن", "بازبینی؟", "منبع‌سؤال", "والد", "متن (نرمال‌شده)", "متن (نمایش)"],
              rows, [22, 9, 22, 16, 12, 40, 40, 11, 9, 10, 12, 26, 90, 90])

    # ── ۲) پرسش‌وپاسخ ─────────────────────────────────────────────────────
    rows = []
    for c in chunks:
        if c.get("chunk_kind") != "qa":
            continue
        rows.append([
            c["chunk_id"], c.get("doc_id"), c.get("internal_id"),
            c.get("path_string"), c.get("title"),
            c.get("question_text"), c.get("answer_text"),
            ",".join(c.get("qa_needs_review") or []),
            len(c.get("refs") or []), c.get("n_body_chars"),
        ])
    add_sheet(wb, "پرسش‌وپاسخ",
              ["chunk_id", "منبع", "internal_id", "مسیر بخش", "عنوان سؤال",
               "پرسش", "پاسخ", "نیازمند‌بازبینی", "تعداد‌ارجاع", "حجم"],
              rows, [16, 22, 14, 34, 40, 70, 90, 18, 11, 9])

    # ── ۳) سؤال‌ها (چانک‌های question) ────────────────────────────────────
    rows = []
    for c in chunks:
        if c.get("chunk_kind") != "question":
            continue
        pid, ptitle = parent_desc(c)
        rows.append([
            c["chunk_id"], c.get("internal_id"), c.get("question_source"),
            c.get("question_text") or c.get("title"), pid, ptitle,
            c.get("question_style"),
            "OK" if c.get("validated") else "",
        ])
    add_sheet(wb, "سؤال‌ها",
              ["chunk_id", "internal_id", "منبع", "متن سؤال", "والد", "عنوان والد", "سبک", "تأیید"],
              rows, [24, 18, 11, 90, 24, 44, 14, 8])

    # ── ۴) سؤال-سبک (خام gen_questions) ──────────────────────────────────
    rows = []
    for q in styles:
        rows.append([
            q.get("chunk_id"), q.get("internal_id"), q.get("style"),
            q.get("question"), q.get("source"), q.get("model"),
            "OK" if q.get("validated") else "", q.get("generated_at"),
        ])
    add_sheet(wb, "سؤال-سبک",
              ["chunk_id", "internal_id", "سبک", "سؤال", "منبع", "مدل", "تأیید", "زمان"],
              rows, [22, 16, 16, 90, 11, 20, 8, 20])

    # ── ۵) والد‌ها ────────────────────────────────────────────────────────
    kind_by_parent: Counter = Counter()
    for c in chunks:
        if c.get("parent_chunk_id"):
            kind_by_parent[(c["parent_chunk_id"], c.get("chunk_kind"))] += 1
    rows = []
    for p in parents:
        pid = p["chunk_id"]
        rows.append([
            pid, p.get("doc_id"), p.get("title"), p.get("path_string"),
            p.get("n_children"),
            kind_by_parent.get((pid, "issue"), 0),
            kind_by_parent.get((pid, "qa"), 0),
            kind_by_parent.get((pid, "question"), 0),
            p.get("summary"), "; ".join((p.get("child_titles") or [])[:12]),
        ])
    add_sheet(wb, "والد‌ها",
              ["chunk_id", "doc", "عنوان", "مسیر", "کل‌فرزند", "مسأله", "qa", "سؤال",
               "خلاصه", "عنوان فرزندان (نمونه)"],
              rows, [26, 22, 34, 40, 9, 8, 6, 7, 60, 80])

    # ── ۶) ارجاع‌ها (یال‌ها + درون‌چانکی) ─────────────────────────────────
    rows = []
    for e in refs:
        if str(e.get("kind", "")).startswith("qa_"):
            continue
        rows.append([
            "refs.jsonl", e.get("kind"), e.get("from_chunk"), e.get("from_issue_no"),
            e.get("surface"), e.get("target_issue_no"),
            "هست" if e.get("target_exists") else "نیست", e.get("context"),
        ])
    for c in chunks:
        for r in c.get("refs") or []:
            rows.append([
                f"داخل {c['chunk_id']}", r.get("kind"), c["chunk_id"], c.get("issue_no"),
                r.get("surface"), r.get("target_issue_no") or r.get("target"),
                "", (r.get("context") or "")[:200],
            ])
    add_sheet(wb, "ارجاع‌ها",
              ["مبدأ", "نوع", "از", "شماره‌مسأله‌مبدأ", "متن‌ارجاع", "مقصده", "وجود؟", "زمینه"],
              rows, [26, 12, 22, 12, 20, 12, 8, 70])

    # ── ۷) ارجاع qa ──────────────────────────────────────────────────────
    rows = []
    for e in refs:
        if not str(e.get("kind", "")).startswith("qa_"):
            continue
        src = by_cid.get(e.get("from_chunk") or "", {})
        rows.append([
            e.get("kind"), e.get("from_chunk"), src.get("title"),
            e.get("surface"), e.get("target_issue_no"),
            "هست" if e.get("target_exists") else "نیست",
            "NO — ممکن است شماره‌صفحۀ چاپی باشد", e.get("context"),
        ])
    add_sheet(wb, "ارجاع-qa",
              ["نوع", "از", "عنوان سؤال‌وجواب", "متن", "مقصده", "مقصود‌موجود؟", "تأیید", "زمینه"],
              rows, [15, 18, 40, 14, 10, 12, 30, 70])

    # ── ۸) استناد و پانوشت ───────────────────────────────────────────────
    rows = []
    for c in chunks:
        for kind, key in (("استناد", "citations"), ("پانوشت", "footnotes")):
            for it in c.get(key) or []:
                if isinstance(it, dict):
                    rows.append([kind, c["chunk_id"], c.get("issue_no"),
                                 it.get("kind") or it.get("type") or "",
                                 it.get("text") or it.get("source") or json.dumps(it, ensure_ascii=False)[:500]])
                else:
                    rows.append([kind, c["chunk_id"], c.get("issue_no"), "", str(it)])
    add_sheet(wb, "استناد-پانوشت",
              ["نوع", "chunk_id", "شماره‌مسأله", "زیرنوع", "متن"],
              rows, [10, 22, 12, 14, 100])

    # ── ۰) راهنما ────────────────────────────────────────────────────────
    kinds = Counter(c.get("chunk_kind") for c in chunks)
    docs = Counter(c.get("doc_id") for c in chunks if c.get("chunk_kind") == "qa")
    info = [
        ["ورک‌بوک کامل خروجی‌ها", "تولید: 2026-12-10"],
        ["جمع چانک‌ها", f"{len(chunks)} = issue {kinds['issue']} + qa {kinds['qa']} + question {kinds['question']} + parent {kinds['parent']}"],
        ["سؤالات (جمع)", f"{kinds['question']} چانک سؤال = 584 داکیومنت + {len(questions)} مصنوعی"],
        ["سؤال خام تولیدی", f"{len(styles)} خط questions_styles.jsonl"],
        ["والدها", f"{len(parents)}"],
        ["ارجاع‌ها", f"{len(refs)} یال + refs درون‌چانکی"],
        ["qa از", "; ".join(f"{k}: {v}" for k, v in docs.items())],
        ["شیت‌ها", "چانک‌ها | پرسش‌وپاسخ | سؤال‌ها | سؤال-سبک | والد‌ها | ارجاع‌ها | ارجاع-qa | استناد-پانوشت"],
    ]
    add_sheet(wb, "راهنما", ["مورد", "توضیح"], info, [24, 110])
    order = ["راهنما"] + [n for n in wb.sheetnames if n != "راهنما"]
    wb._sheets = [wb[n] for n in order]  # noqa: SLF001 - openpyxl reorder

    wb.save(OUT)
    print(f"SAVED {OUT} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
