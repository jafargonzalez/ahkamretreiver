# -*- coding: utf-8 -*-
"""نمونۀ طراحی سؤال چندسبکی (per-chunk multi-style) — مرحلۀ آزمایشی روی ۳۰ چانک.

ایده: برای هر چانک، مدل باید پرسش را در چند «سبک بیان» مختلف طرح کند.
سبک‌ها:

  formal      رسمی و کتابی            — نثر معیار، مثل نامه به دفتر استفتا
  colloquial  عامیانه و محاوره‌ای      — زبان روزمرۀ یک زائر در چت
  incomplete  ناقص و بریده‌بریده       — کوئری تنبلانه، بی‌سر و ته، بدون فعل
  keyword     کلیدواژه‌ای              — چند واژۀ فقهی جدا با فاصله
  scenario    موقعیت‌مند               — یک مثال مشخص با جزئیات، بعد پرسش

ورودی: data/build/chunks.jsonl (کل ۱۱۴۶ چانک) — با --sample از CSV نمونۀ
۳۰ چانکی قبلی استفاده می‌شود.
خروجی:
  * CSV  (utf-8-sig، برای Excel و بازبینی انسانی)
  * JSONL هم‌قالب questions.jsonl (برای الحاق به build.py با --questions)

اجرا روی کل دیتا (تأییدشدۀ کاربر، ۱۴۰۵/۰۹):
    .\\.venv\\Scripts\\python.exe scripts\\gen_question_styles.py --all ^
        --csv-out data\\reports\\review\\questions_styles_all.csv ^
        --out data\\build\\questions_styles.jsonl --resume --log data\\build\\styles_log.txt

اجرای نمونۀ ۳۰ چانکی:
    .\\.venv\\Scripts\\python.exe scripts\\gen_question_styles.py --sample 30
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_questions as gq  # noqa: E402  (ask/parse_questions + gateway config)

ROOT = Path(__file__).resolve().parent.parent
IN_CSV = ROOT / "data" / "reports" / "review" / "questions_review.csv"
OUT_CSV = ROOT / "data" / "reports" / "review" / "questions_styles_sample.csv"

MAX_BODY_CHARS = 2600
MIN_BODY_CHARS = 120

STYLES = {
    "formal": (
        "رسمی و کتابی: پرسشی که یک مخاطب جدّی با نثر معیار و مؤدبانه می‌نویسد "
        "(مثل نامه به دفتر پاسخ به استفتا)."
    ),
    "colloquial": (
        "عامیانه و محاوره‌ای: همان مفهوم به زبان شکسته و روزمرۀ یک زائر در چت "
        "(«اگه ... بشه چیکار کنم؟»)."
    ),
    "incomplete": (
        "ناقص و بریده‌بریده: کوئری تنبلانۀ کاربر؛ بدون فعل، بی‌سر و ته، "
        "گاهی فقط دو-سه کلمه که منظور را می‌رساند (مثل چیزی که تایپ می‌شود). "
        "سؤال کامل نساز؛ عمداً ناقص بگذار."
    ),
    "keyword": (
        "کلیدواژه‌ای: چند کلیدواژه و اصطلاح فقهی که کاربر احتمالاً سرچ می‌کند "
        "(یک رشته، با فاصلۀ معمولی، بدون علامت سؤال)."
    ),
    "scenario": (
        "موقعیت‌مند: یک مثال/موقعیت مشخص با جزئیات واقعی (زمان، مکان، حالت شخص)، "
        "بعد پرسش کوتاه درباره حکم آن موقعیت."
    ),
}
STYLE_ORDER = list(STYLES)


def parse_styled(raw: str) -> list[dict]:
    """JSON مدل را می‌خواند و جفت (style, question) را بیرون می‌کشد.

    برخلاف `gen_questions.parse_questions` اینجا سقف ۴تایی نداریم و سبک حفظ می‌شود.
    """
    from manasek_rag.normalize import structural_clean
    txt = raw.strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            items = obj.get("questions") if isinstance(obj, dict) else obj
            out = []
            for it in items or []:
                if isinstance(it, str):
                    it = {"style": "simple", "question": it}
                q = structural_clean(str(it.get("question", "")))
                if len(q) >= 3:      # کوئری‌های ناقص می‌توانند خیلی کوتاه باشند
                    out.append({"style": str(it.get("style", "simple")).strip(),
                                "question": q})
            if out:
                return out
        except Exception:
            pass
    return []


PROMPT = """برای متن زیر (بخشی از یک کتاب مناسک حج) دقیقاً {n} پرسش بساز؛ برای هر یک از این {n} سبک بیان، دقیقاً یک پرسش:

{style_lines}

قوانین:
- فقط فارسی؛ هیچ حکم جدیدی از خودت استخراج نکن و چیزی که در متن نیست اضافه نکن.
- اسم مرجع یا کتاب را نیاور.
- هر پرسش باید مستقل فهمیده شود؛ به «متن بالا» ارجاع نده.
- سبک‌ها باید واقعاً از هم متفاوت باشند؛ ترجمۀ هم‌یعنیِ یک جمله نساز.
- خروجی فقط JSON، بدون توضیح و بدون markdown.

فهرست سبک‌ها را در فیلد "style" با همین مقادیر انگلیسی بگذار، به همین ترتیب:
{{"questions": [{{"style": "...", "question": "..."}}]}}

بخش «{path}»:

{body}

JSON را برگردان."""


def load_chunks_csv(path: Path) -> list[dict]:
    """یک رکورد به‌ازای هر chunk_id از CSV بازبینی (بدنه‌های یکسان‌اند)."""
    by_chunk: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["chunk_id"]
            if cid in by_chunk:
                continue
            by_chunk[cid] = {
                "chunk_id": cid,
                "internal_id": row["internal_id"],
                "issue_no": row.get("issue_no", ""),
                "issue_title": row.get("issue_title", ""),
                "path_string": row.get("path_string", ""),
                "issue_body": row.get("issue_body", ""),
            }
    return list(by_chunk.values())


HEADER_RE = re.compile(r"^\[[^\]\n]{1,120}\]\s*")


def load_chunks_jsonl(path: Path) -> list[dict]:
    """چانک‌های build را می‌خواند؛ body = متن نمایش بدون هدرِ براکتی."""
    out = []
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            body = HEADER_RE.sub("", r.get("text_display", ""), count=1)
            out.append({
                "chunk_id": r["chunk_id"],
                "internal_id": r["internal_id"],
                "issue_no": r.get("issue_no") or "",
                "issue_title": r.get("title", ""),
                "path_string": r.get("path_string", ""),
                "issue_body": body,
                "n_body_chars": r.get("n_body_chars", len(body)),
            })
    return out


def pick(chunks: list[dict], limit: int) -> list[dict]:
    """پراکیدن یکنواخت روی کل کتاب؛ چانک‌های خیلی کوتاه رد می‌شوند."""
    usable = [c for c in chunks if len(c["issue_body"]) >= MIN_BODY_CHARS]
    step = max(1, len(usable) // max(1, limit))
    sel = usable[::step][:limit]
    if len(sel) < limit:                       # کم‌آوری را با بقیه پر کن
        chosen = {c["chunk_id"] for c in sel}
        sel += [c for c in usable if c["chunk_id"] not in chosen][: limit - len(sel)]
    return sel



def order_items(items: list[dict]) -> list[tuple[str, str]]:
    """پرسش‌ها را به ترتیب STYLE_ORDER می‌چیند؛ سبک تکراری با پسوند شمارنده."""
    main: list[tuple[str, str]] = []
    extras: list[tuple[str, str]] = []
    seen_style: set[str] = set()
    for k, it in enumerate(items):
        style = it["style"]
        q = it["question"]
        base = style.split("#")[0]
        if base not in STYLES:
            extras.append((style, q))
            continue
        out_style = f"{style}#{k}" if style in seen_style else style
        seen_style.add(style)
        main.append((out_style, q))
    main.sort(key=lambda p: STYLE_ORDER.index(p[0].split("#")[0]))
    return main + extras


def gen_one(c: dict, style_lines: str) -> list[tuple[str, str]]:
    """یک چانک → فهرست (style, question). خطا را بیرون throw می‌کند."""
    body = c["issue_body"][:MAX_BODY_CHARS]
    prompt = PROMPT.format(n=len(STYLE_ORDER), style_lines=style_lines,
                           path=c["path_string"] or "مناسک حج", body=body)
    raw = gq.ask(prompt)
    return order_items(parse_styled(raw))


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--all", action="store_true",
                     help="کل chunks.jsonl (همهِ چانک‌های build)")
    src.add_argument("--sample", type=int, metavar="N",
                     help=f"N چانک پراکنده از {IN_CSV.name} (نمونۀ بازبینی)")
    ap.add_argument("--chunks", default=str(ROOT / "data" / "build" / "chunks.jsonl"))
    ap.add_argument("--out", default=None,
                    help="JSONL هم‌قالب questions.jsonl؛ پیش‌فرض کنار CSV")
    ap.add_argument("--csv-out", default=str(OUT_CSV))
    ap.add_argument("--model", default=None,
                    help="پوشش مدل؛ پیش‌فرض LLM_MODEL از gen_questions")
    ap.add_argument("--workers", type=int, default=4,
                    help="فراخوانی همزمان (gateway داخلی؛ بیش از ۶ توصیه نمی‌شود)")
    ap.add_argument("--resume", action="store_true",
                    help="چانک‌هایی که در JSONL خروجی دارند رد کن")
    ap.add_argument("--log", default=None, help="لاگ پیشرفت (کنسول cp1252 است)")
    args = ap.parse_args()

    if args.model:
        gq.MODEL = args.model
    model = gq.MODEL

    if args.all:
        chunks = load_chunks_jsonl(Path(args.chunks))
    else:
        chunks = pick(load_chunks_csv(IN_CSV), args.sample)

    out_jsonl = Path(args.out) if args.out else \
        ROOT / "data" / "build" / "questions_styles.jsonl"
    done: set[str] = set()
    if args.resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["chunk_id"])
            except Exception:
                pass
        chunks = [c for c in chunks if c["chunk_id"] not in done]

    style_lines = "\n".join(f"- {s}: {desc}" for s, desc in STYLES.items())
    out_csv = Path(args.csv_out)
    log_fh = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(msg: str) -> None:
        if log_fh:
            log_fh.write(msg + "\n")
            log_fh.flush()
        print(msg.encode("ascii", "replace").decode("ascii"))

    fields = ["chunk_id", "internal_id", "issue_no", "issue_title", "path_string",
              "body_chars", "question_style", "question", "question_source",
              "model", "generated_at", "validated", "reviewer", "review_note"]
    # CSV از JSONل بازسازی می‌شود تا resume بدون duplication بماند
    jfh = out_jsonl.open("a" if args.resume else "w", encoding="utf-8", newline="\n")
    lock = threading.Lock()
    state = {"done": 0, "q": 0, "err": 0, "empty": 0}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total = len(chunks)

    def work(c: dict) -> None:
        try:
            items = gen_one(c, style_lines)
        except Exception as exc:                # شبکه/۵۰۴ → رد کن، متوقف نشو
            with lock:
                state["done"] += 1
                state["err"] += 1
                log(f"progress {state['done']}/{total} q={state['q']}"
                    f" err={state['err']} chunk={c['chunk_id']}"
                    f" error={type(exc).__name__}")
            return
        if not items:
            with lock:
                state["done"] += 1
                state["empty"] += 1
                log(f"progress {state['done']}/{total} q={state['q']}"
                    f" err={state['err']} chunk={c['chunk_id']} EMPTY_RETRY")
            try:                                # یک بار تلاش مجدد
                items = gen_one(c, style_lines)
            except Exception:
                items = []
        with lock:
            for style, q in items:
                jfh.write(json.dumps({
                    "chunk_id": c["chunk_id"], "internal_id": c["internal_id"],
                    "question": q, "style": style, "source": "synthetic",
                    "model": model, "generated_at": stamp, "validated": False,
                }, ensure_ascii=False) + "\n")
            jfh.flush()
            state["done"] += 1
            state["q"] += len(items)
            if state["done"] % 25 == 0 or state["done"] == total:
                log(f"progress {state['done']}/{total} q={state['q']}"
                    f" err={state['err']} empty={state['empty']}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, chunks))
    jfh.close()

    # ---- CSV بازبینی از کل JSONL (نسخۀ resume‌شده هم درست ساخته می‌شود) ----
    meta = {c["chunk_id"]: c for c in load_chunks_jsonl(Path(args.chunks))}
    for c in load_chunks_csv(IN_CSV):
        meta.setdefault(c["chunk_id"], c)
    rows = 0
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, quoting=csv.QUOTE_ALL)
        w.writeheader()
        seen: set[tuple[str, str]] = set()
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            key = (q["chunk_id"], q["question"].casefold())
            if key in seen:
                continue
            seen.add(key)
            m = meta.get(q["chunk_id"], {})
            w.writerow({
                "chunk_id": q["chunk_id"], "internal_id": q.get("internal_id", ""),
                "issue_no": m.get("issue_no", ""), "issue_title": m.get("issue_title", ""),
                "path_string": m.get("path_string", ""), "body_chars": "",
                "question_style": q.get("style", ""), "question": q["question"],
                "question_source": q.get("source", "synthetic"),
                "model": q.get("model", ""), "generated_at": q.get("generated_at", ""),
                "validated": "false", "reviewer": "", "review_note": "",
            })
            rows += 1

    log(f"DONE processed={state['done']} new_questions={state['q']}"
        f" errors={state['err']} empty={state['empty']} csv_rows={rows}"
        f" -> {out_csv} + {out_jsonl}")
    if log_fh:
        log_fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
