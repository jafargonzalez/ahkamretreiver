# -*- coding: utf-8 -*-
"""سه پردۀ بازبینی که کاربر درخواست کرد — **فقط خواندن، بدون تغییر داده**.

این اسکریپت هیچ فایلی در `data/build/` نمی‌نویسد و هیچ مقدار پیشنهادی را تأیید
نمی‌کند. خروجی‌ها زیر `data/reports/review/` می‌نشینند:

    questions_review.csv        هر ۲۰۸ پرسش + متن مسأله + وضعیت اعتبارسنجی
    needs_review_all.csv        هر رکورد دارای needs_review با دلیل و مقدارِ
                                استخراج‌شده و متن مسأله
    needs_review_no_verdict.csv جدا: مسأله‌هایی که هیچ verdict نگرفتند
    needs_review_verdict_amb.csv جدا: مسأله‌هایی که verdict مبهم/چندتا دارند
    needs_review_report.txt     شمارش به تفکیک علت و ترکیب علل
    citations_no_source.csv     استندهای source=null
    citations_no_source.txt     همان‌ها + محل دقیق در XML (خط/ستون)
    REVIEW.md                   خلاصۀReadable برای بازبین Human

CSVها با BOM (utf-8-sig) نوشته می‌شوند تا در Excel فارسی درست دیده شوند.
کنسول cp1252 است ⇒ فقط شمارندۀ ASCII چاپ می‌شود.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "data" / "build"
OUT = ROOT / "data" / "reports" / "review"
XML_PATH = ROOT / "Manasek Haj.xml"

HEADER_RE = re.compile(r"^\[[^\n]*\]\n")


# ------------------------------------------------------------------ inputs ----

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def body_of(rec: dict) -> str:
    """متن خودِ مسأله، بدون هدرِ مسیر موضوعی (بروکرِ تأیید Human)."""
    return HEADER_RE.sub("", rec["text_display"], count=1)


# ------------------------------------------------------------ xml locations ----

def xml_locator():
    """بازگشت تابعی که «محل دقیق» یک رشته در فایل XML را می‌دهد."""
    raw = XML_PATH.read_text(encoding="utf-8", errors="replace")
    # آفست شروع هر خط (۱-مبنایی) برای تبدیل کاراکتر → خط/ستون
    starts = [0]
    for i, ch in enumerate(raw):
        if ch == "\n":
            starts.append(i + 1)

    def line_col(pos: int) -> tuple[int, int]:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1, pos - starts[lo] + 1

    def _locate(head: str, lo: int, hi: int) -> int:
        """جست‌وجوی مقاوم به فاصله و تگ (متنِ استخراج‌شده تخت شده و تگ‌ها حذف شده‌اند)."""
        span_lo, span_hi = (lo, hi) if hi > lo else (0, len(raw))
        pos = raw.find(head, span_lo, span_hi)
        if pos == -1:
            gap = r"(?:\s|<[^>]*>)*"
            pat = gap.join(re.escape(t) for t in head.split())
            m = re.search(pat, raw[span_lo:span_hi])
            pos = span_lo + m.start() if m else -1
        return pos

    def find(text: str, lo: int, hi: int) -> dict:
        needle = (text or "").strip()
        head = " ".join(needle.split())[:24] if len(needle) >= 12 else needle
        pos = _locate(head, lo, hi)
        status = "found_inside_M" if pos != -1 else "not_found"
        if pos == -1:
            pos = _locate(head, -1, -1)          # جست‌وجو در کل فایل
            status = "found_outside_M" if pos != -1 else "not_found"
        if pos == -1:
            return {"status": status, "line": None, "col": None, "context": ""}
        ln, col = line_col(pos)
        return {"status": status, "line": ln, "col": col,
                "context": re.sub(r"\s+", " ", raw[max(0, pos - 60):pos + len(head) + 60]).strip()}

    return find


# ----------------------------------------------------------- ۱) questions ----

def export_questions(chunks: list[dict], questions: list[dict]) -> dict:
    by_id = {r["internal_id"]: r for r in chunks}
    styles = Counter()
    rows = []
    for q in questions:
        rec = by_id.get(q["internal_id"], {})
        rows.append({
            "internal_id": q["internal_id"],
            "issue_no": "" if rec.get("issue_no") is None else rec.get("issue_no", ""),
            "chunk_id": rec.get("chunk_id", ""),
            "issue_title": rec.get("title", ""),
            "path_string": rec.get("path_string", ""),
            "issue_body": body_of(rec) if rec else "",
            "question_style": q.get("style", ""),
            "question": q.get("question", ""),
            "validated": str(q.get("validated", False)).lower(),
            "question_source": q.get("source", ""),
            "model": q.get("model", ""),
            "generated_at": q.get("generated_at", ""),
            "reviewer": "",       # بازبین Human — عمداً خالی
            "review_note": "",    # تأیید / رد / اصلاح — عمداً خالی
        })
        styles[q.get("style", "?")] += 1
    write_csv(OUT / "questions_review.csv", rows)
    issues = {r["internal_id"] for r in rows}
    missing = sorted({q["internal_id"] for q in questions} - set(by_id))
    return {"rows": len(rows), "issues": len(issues), "styles": dict(styles),
            "validated_true": sum(1 for r in rows if r["validated"] == "true"),
            "unknown_ids": missing,
            "empty_body": sum(1 for r in rows if not r["issue_body"].strip())}


# ------------------------------------------------------- ۲) needs_review ----

REASON_LABEL = {
    "topic_from_text_only": "موضوع فقط از متن حدس زده شده (در مسیر موضوعی نیست)",
    "no_verdict_matched": "هیچ حکمی از متن استخراج نشد",
    "verdict_ambiguous": "چند حکم / حکم مبهم استخراج شد",
    "cross_ref_without_number": "ارجاع متنی بدون شمارۀ صریح",
    "self_issue_number_in_text": "شمارۀ مسأله داخل متن ذکر شده (تنها یادداشت)",
    "self_issue_number_mismatch": "شمارۀ داخل متن با شمارۀ رسمیِ XML نمی‌خواند",
    "no_topic_from_path_or_text": "هیچ موضوعی از مسیر یا متن گرفته نشد",
}
# عللی که واقعاً «بازبینی لازم» هستند؛ بقیه فقط یادداشت‌اند
ACTIONABLE = {"no_verdict_matched", "verdict_ambiguous", "topic_from_text_only",
              "cross_ref_without_number", "self_issue_number_mismatch",
              "no_topic_from_path_or_text"}


def split_reason(raw: str) -> tuple[str, str]:
    """'topic_from_text_only:ramy,time' → ('topic_from_text_only', 'ramy,time')"""
    key, _, rest = raw.partition(":")
    return key, rest


def export_needs_review(chunks: list[dict]) -> dict:
    per_reason: Counter[str] = Counter()
    combos: Counter[str] = Counter()
    buckets: Counter[str] = Counter()
    rows_all: list[dict] = []
    rows_no_verdict: list[dict] = []
    rows_ambiguous: list[dict] = []
    only_note = 0

    for r in chunks:
        s = r["suggested"]
        raws = s.get("needs_review") or []
        if not raws:
            continue
        reasons, details = [], []
        for raw in raws:
            key, rest = split_reason(raw)
            per_reason[key] += 1
            reasons.append(key)
            label = REASON_LABEL.get(key, key)
            details.append(f"{label}{': ' + rest if rest else ''}")
        combos[" + ".join(sorted(reasons))] += 1
        if all(k not in ACTIONABLE for k in reasons):
            only_note += 1
        bucket = ("A_no_verdict" if "no_verdict_matched" in reasons else
                  "B_verdict_ambiguous" if "verdict_ambiguous" in reasons else
                  "C_verdict_ok_other_flag")
        buckets[bucket] += 1
        row = {
            "internal_id": r["internal_id"],
            "issue_no": "" if r["issue_no"] is None else r["issue_no"],
            "chunk_id": r["chunk_id"],
            "issue_title": r["title"],
            "path_string": r["path_string"],
            "verdict_bucket": bucket,
            "needs_review_raw": " | ".join(raws),
            "reason_kinds": " | ".join(sorted(set(reasons))),
            "why": " | ".join(details),
            "no_verdict": "yes" if "no_verdict_matched" in reasons else "",
            "verdict_ambiguous": "yes" if "verdict_ambiguous" in reasons else "",
            "note_only": "" if any(k in ACTIONABLE for k in reasons) else "yes",
            # ---- مقادیر استخراج‌شده (پیشنهادی، تأییدنشده) ----
            "extracted_verdicts": ", ".join(s.get("verdicts") or []),
            "extracted_topics": ", ".join(s.get("rituals") or []),
            "topic_from_text_only": next((d.split(": ", 1)[1] for d in details
                                          if d.startswith(REASON_LABEL["topic_from_text_only"])), ""),
            "condition_markers": ", ".join(s.get("condition_markers") or []),
            "relative_refs": ", ".join(s.get("relative_refs") or []),
            "self_issue_no_in_text": "" if s.get("self_issue_no_in_text") is None
            else s.get("self_issue_no_in_text"),
            "official_issue_no": "" if r["issue_no"] is None else r["issue_no"],
            "body_chars": r["n_body_chars"],
            "issue_body": body_of(r),
        }
        rows_all.append(row)
        if "no_verdict_matched" in reasons:
            rows_no_verdict.append(row)
        if "verdict_ambiguous" in reasons:
            rows_ambiguous.append(row)

    write_csv(OUT / "needs_review_all.csv", rows_all)
    write_csv(OUT / "needs_review_no_verdict.csv", rows_no_verdict)
    write_csv(OUT / "needs_review_verdict_amb.csv", rows_ambiguous)

    lines = ["گزارش needs_review — تفکیک به علّت (دیتاست دست‌نخورده)", "=" * 78]
    lines.append(f"رکوردهای دارای needs_review : {len(rows_all)} / {len(chunks)}")
    lines.append("")
    lines.append("دستۀ الف/ب/ج (فیلترِ ستون verdict_bucket در needs_review_all.csv):")
    for k in ("A_no_verdict", "B_verdict_ambiguous", "C_verdict_ok_other_flag"):
        lines.append(f"    {buckets.get(k, 0):5d}  {k}")
    lines.append("")
    lines.append(f"  فقط یادداشت (بدون کار لازم) : {only_note}")
    lines.append("")
    lines.append("شمارش به تفکیک علت (یک رکورد می‌تواند چند علت داشته باشد):")
    for k, n in per_reason.most_common():
        lines.append(f"    {n:5d}  {k}  —  {REASON_LABEL.get(k, '')}")
    lines.append("")
    lines.append("ترکیب علّت‌ها (per record):")
    for combo, n in combos.most_common(20):
        lines.append(f"    {n:5d}  {combo}")
    lines.append("")
    lines.append("توضیح: «نبود verdict» خطا نیست. بسیاری از مسأله‌ها توصیفی/تاریخی/تکراری هستند")
    lines.append("و حکمی ندارند؛ این فهرست فقط برای بازبین Human است و چیزی را تغییر نمی‌دهد،")
    lines.append("و برای هیچ مسأله‌ای حکمِ تازه‌ای ساخته نشده است.")
    lines.append("ستون note_only=yes یعنی فقط «یادداشت» دارد (مثلاً شمارۀ خودش در متن ذکر شده) "
                 f"و کاری لازم نیست — در این دیتاست {only_note} مورد چنین است.")
    (OUT / "needs_review_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rows": len(rows_all), "per_reason": per_reason, "combos": combos,
            "buckets": buckets, "no_verdict": len(rows_no_verdict), "ambiguous": len(rows_ambiguous),
            "note_only": only_note,
            "both": sum(1 for r in rows_all if r["no_verdict"] and r["verdict_ambiguous"])}


# --------------------------------------------------- ۳) citations w/o source ----

def export_citations(chunks: list[dict]) -> dict:
    find = xml_locator()
    rows = []
    total_cit = 0
    with_cit = 0
    for r in chunks:
        if not r.get("citations"):
            continue
        with_cit += 1
        for i, c in enumerate(r["citations"]):
            total_cit += 1
            if c.get("source"):
                continue
            loc = find(c.get("raw") or "", r["char_start"], r["char_end"])
            rows.append({
                "internal_id": r["internal_id"],
                "issue_no": "" if r["issue_no"] is None else r["issue_no"],
                "chunk_id": r["chunk_id"],
                "issue_title": r["title"],
                "path_string": r["path_string"],
                "citation_index": i,
                "citation_raw": c.get("raw") or "",
                "parsed_volume": c.get("volume") or "",
                "parsed_page": c.get("page") or "",
                "parsed_item": c.get("item") or "",
                "parsed_kind": c.get("kind") or "",
                "suggested_source": "",          # عمداً خالی: حدس نمی‌زنیم
                "source_status": "unresolved",
                "m_xpath": r["xpath"],
                "m_char_start": r["char_start"],
                "m_char_end": r["char_end"],
                "citation_xml_line": loc["line"] or "",
                "citation_xml_col": loc["col"] or "",
                "xml_search_status": loc["status"],
                "xml_context": loc["context"],
                "footnote_text": " | ".join(r.get("footnotes") or []),
            })
    rows.sort(key=lambda x: (x["issue_no"] == "", str(x["issue_no"]), x["citation_index"]))
    write_csv(OUT / "citations_no_source.csv", rows)

    lines = ["استنادها با source=null — هیچ منبعی حدس زده نشده است", "=" * 78]
    lines.append(f"رکوردهای دارای citation : {with_cit}   مجموع citation ها : {total_cit}")
    lines.append(f"citation با source=null : {len(rows)}")
    for n, row in enumerate(rows, 1):
        lines += [
            "",
            f"[{n}] مسئلۀ {row['issue_no'] or '—'}  ({row['internal_id']})  «{row['issue_title']}»",
            f"    path        : {row['path_string']}",
            f"    xpath <M>   : {row['m_xpath']}   chars {row['m_char_start']}..{row['m_char_end']}",
            f"    citation #{row['citation_index']} (داخل پاورقی همین <M>)",
            f"    raw         : {row['citation_raw']}",
            f"    parsed      : vol={row['parsed_volume'] or '—'} page={row['parsed_page'] or '—'} "
            f"item={row['parsed_item'] or '—'} kind={row['parsed_kind']}",
            f"    XML line    : {row['citation_xml_line'] or '?'} col {row['citation_xml_col'] or '?'}"
            f"   ({row['xml_search_status']})",
            f"    XML context : …{row['xml_context']}…",
        ]
    lines += [
        "",
        "هیچ مقداری در ستون suggested_source گذاشته نشد؛ تکمیل با تأیید Human انجام می‌شود.",
        "معنی xml_search_status: found_inside_M = متن داخل همان <M> پیدا شد؛ "
        "found_outside_M = متن پاورقی به دلیلِ تکراری بودن ID پاورقی از بلوکِ دیگری آمده "
        "(باید دستی بررسی شود)؛ not_found = در XML یافت نشد.",
    ]
    (OUT / "citations_no_source.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    st = Counter(r["xml_search_status"] for r in rows)
    return {"rows": len(rows), "total": total_cit, "with_cit": with_cit,
            "not_found": st.get("not_found", 0), "outside": st.get("found_outside_M", 0)}


# --------------------------------------------------------------------- io ----

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_ALL,
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: re.sub(r"[\r\n]+", " ", str(v)) if isinstance(v, str) else v
                        for k, v in r.items()})


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = read_jsonl(BUILD / "chunks.jsonl")
    questions = read_jsonl(BUILD / "questions.jsonl")

    q = export_questions(chunks, questions)
    n = export_needs_review(chunks)
    c = export_citations(chunks)

    md = ["# سه پردۀ بازبینی (بدون تغییر در داده‌های تأییدشده)", "",
          "فایل‌ها: `data/reports/review/` — CSVها `utf-8-sig` هستند (Excel).", "",
          "## ۱. پرسش‌ها — `questions_review.csv`",
          f"- ردیف: **{q['rows']}** پرسش روی **{q['issues']}** مسأله، "
          f"سبک‌ها: `{q['styles']}`",
          f"- `validated=true`: **{q['validated_true']}** (هیچ پرسشی تأیید نشده است)",
          "- ستون‌ها: شناسه، شمارۀ رسمی، عنوان و مسیر مسأله، متن کامل مسأله، سبک، "
          "متن پرسش، وضعیت اعتبارسنجی، model/timestamp، و دو ستون خالی "
          "`reviewer` / `review_note` برای علامت‌زدنِ شما.",
          "", "## ۲. needs_review — `needs_review_*.csv`",
          f"- رکوردها: **{n['rows']}**؛ فقط‌یادداشت: **{n['note_only']}**",
          "- دستۀ ستون `verdict_bucket`: "
          + " · ".join(f"`{k}` = **{v}**" for k, v in sorted(n["buckets"].items())),
          f"- بدون verdict: **{n['no_verdict']}** · verdict مبهم: **{n['ambiguous']}** "
          "(دو فهرست جدا: `needs_review_no_verdict.csv` و `needs_review_verdict_amb.csv`)",
          "- شمارش کامل علل و ترکیبشان در `needs_review_report.txt`؛ هر ردیف "
          "«علت + متن مسأله + مقدار استخراج‌شده» (`extracted_verdicts` / `extracted_topics`) دارد.",
          "- نبود verdict خطا حساب نشده و برای هیچ مسأله‌ای حکمی ساخته نشده است.",
          "", "## ۳. استنادها — `citations_no_source.{csv,txt}`",
          f"- {c['rows']} از {c['total']} استناد `source=null` دارند؛ "
          "هرکدام با متن کامل، شمارۀ مسأله، شناسه، xpath و **شمارۀ خط/ستون در XML**.",
          f"- رشته‌ای که در XML پیدا نشد: {c['not_found']}",
          "- ستون `suggested_source` عمداً خالی است (هیچ منبعی حدس زده نشده)."]
    (OUT / "REVIEW.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"QUESTIONS rows={q['rows']} issues={q['issues']} validated_true={q['validated_true']} "
          f"unknown_ids={len(q['unknown_ids'])} empty_body={q['empty_body']}")
    print(f"NEEDS_REVIEW rows={n['rows']} no_verdict={n['no_verdict']} ambiguous={n['ambiguous']} "
          f"note_only={n['note_only']} "
          + " ".join(f"{k}={v}" for k, v in sorted(n["buckets"].items())))
    print("REASONS " + " ".join(f"{k}={v}" for k, v in n["per_reason"].most_common()))
    print(f"CITATIONS null_source={c['rows']} total={c['total']} with_cit={c['with_cit']} "
          f"xml_inside={c['rows'] - c['not_found'] - c['outside']} "
          f"xml_outside_M={c['outside']} xml_not_found={c['not_found']}")
    print(f"OUT {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
