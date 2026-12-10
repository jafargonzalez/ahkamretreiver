# -*- coding: utf-8 -*-
"""پردۀ بازبینی پرسش‌وپاسخ‌های docx و پرسش‌های ایندکس‌شدۀ جدید.

فقط می‌خواند؛ هیچ فایلی در `data/build/` نمی‌نویسد. خروجی زیر
`data/reports/review/` (CSV با BOM برای Excel):

    qa_review.csv            هر ۵۸۴ سؤال‌وجواب + پرچم‌های بازبینی
    qa_needs_review.csv      فقط موارد دارای qa_needs_review
    qa_refs_review.csv       یال‌های qa→کتاب (شمارۀ مقصد + بافت + validated)
    questions_new_review.csv پرسش‌های ایندکس‌شدۀ جدید (docx + مصنوعی) + والد
    QA_REVIEW.md             خلاصۀ قابل‌خواندن برای بازبین انسانی

کنسول cp1252 است ⇒ فقط شمارندۀ ASCII چاپ می‌شود.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "data" / "build"
OUT = ROOT / "data" / "reports" / "review"

REASONS = {
    "answer_unmarked": "پاسخ با «ج:» شروع نمی‌شود (ممکن است پاسخِ ادامه‌دار یا اشتباه جدا شده باشد)",
    "question_not_marked": "متن پرسش با «؟» تمام نمی‌شود",
    "missing_question": "پرسش پیدا نشد؛ پاراگراف به‌عنوان پاسخ گرفته شد",
    "missing_answer": "پاسخ پیدا نشد",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    recs = read_jsonl(BUILD / "chunks.jsonl")
    by_kind: dict[str, list[dict]] = {}
    for r in recs:
        by_kind.setdefault(r.get("chunk_kind", "?"), []).append(r)
    qa = by_kind.get("qa", [])
    qq = by_kind.get("question", [])
    issues = {r["chunk_id"]: r for r in by_kind.get("issue", [])}
    qa_by_id = {r["chunk_id"]: r for r in qa}

    qa_rows = [{
        "chunk_id": r["chunk_id"],
        "doc": r.get("doc_label"),
        "path": r.get("path_string"),
        "title": r.get("title"),
        "question": r.get("question_text"),
        "answer": r.get("answer_text"),
        "needs_review": "|".join(r.get("qa_needs_review") or []),
        "n_refs": len(r.get("refs") or []),
    } for r in qa]
    write_csv(OUT / "qa_review.csv", qa_rows)

    nr_rows = [{**row, "reasons_human": "; ".join(
        REASONS.get(t, t) for t in row["needs_review"].split("|") if t)}
        for row in qa_rows if row["needs_review"]]
    write_csv(OUT / "qa_needs_review.csv", nr_rows)

    refs_rows = []
    for r in qa:
        for ref in r.get("refs") or []:
            refs_rows.append({
                "from_qa": r["chunk_id"],
                "qa_title": r.get("title"),
                "ref_kind": ref.get("kind"),
                "target_issue_no": ref.get("target"),
                "surface": ref.get("surface"),
                "validated": ref.get("validated"),
                "target_exists": bool(ref.get("target")) and ref["target"] in {
                    str(i.get("issue_no")) for i in issues.values() if i.get("issue_no")},
            })
    write_csv(OUT / "qa_refs_review.csv", refs_rows)

    q_rows = [{
        "chunk_id": r["chunk_id"],
        "question": r.get("question_text"),
        "source": r.get("question_source"),
        "style": r.get("question_style"),
        "parent": r.get("parent_chunk_id"),
        "parent_kind": (qa_by_id.get(r["parent_chunk_id"]) or issues.get(r["parent_chunk_id"])
                        or {}).get("chunk_kind"),
        "parent_title": (qa_by_id.get(r["parent_chunk_id"]) or issues.get(r["parent_chunk_id"])
                         or {}).get("title"),
    } for r in qq]
    write_csv(OUT / "questions_new_review.csv", q_rows)

    nr_c = Counter(t for r in qa for t in (r.get("qa_needs_review") or []))
    src_c = Counter(r.get("question_source") for r in qq)
    md = [
        "# بازبین پرسش‌وپاسخ‌های جدید (docx) و پرسش‌های ایندکس‌شده",
        "",
        f"- بلوک‌های سؤال‌وجواب: **{len(qa)}** "
        f"({dict(Counter(r['doc_id'] for r in qa))})",
        f"- پرسش‌های ایندکس‌شدۀ جدید: **{len(qq)}** ({dict(src_c)})",
        f"- qa دارای needs_review: **{len(nr_rows)}** → `qa_needs_review.csv`",
        f"- یال qa→کتاب: **{len(refs_rows)}** → `qa_refs_review.csv`",
        "  (شماره‌های `[92]`/`39 مناسک` ممکن است صفحۀ چاپی باشند؛ "
        "همه `validated=false` تا تأیید انسان)",
        "",
        "## دلایل بازبین",
    ] + [f"- `{k}`: {v} — {REASONS.get(k, '')}" for k, v in nr_c.most_common()] + [
        "",
        "## فایل‌ها",
        "- `qa_review.csv` — کل سؤال‌وجواب‌ها",
        "- `qa_needs_review.csv` — فقط موارد مشکوک",
        "- `qa_refs_review.csv` — ارجاع‌های عددی به کتاب اصلی",
        "- `questions_new_review.csv` — پرسش‌های ایندکس‌شده + والدشان",
    ]
    (OUT / "QA_REVIEW.md").write_text("\n".join(md), encoding="utf-8")

    print(f"qa={len(qa)} nr={len(nr_rows)} refs={len(refs_rows)} "
          f"questions={len(qq)} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
