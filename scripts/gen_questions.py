# -*- coding: utf-8 -*-
"""مرحلۀ ۳: پرسش‌های مصنوعی (per-question multi-query) — **فقط با تأیید کاربر**.

سیاست (مطابق توافق):
  * حداکثر ۵۰ مسأله تا تأیید خروجی؛ برای کل ۱۱۴۶ مسأله **اجرا نمی‌شود**.
  * پرسش‌ها هرگز با متن اصلی ادغام نمی‌شوند؛ فقط در فیلد جداگانۀ
    `synthetic_questions[]` نوشته می‌شوند (build.py آن را الحاق می‌کند).
  * هر پرسش با `source: "synthetic"` + نام مدل + تاریخ ذخیره می‌شود تا
    در بازبینی انسانی قابل ردیابی باشد.
  * خروجیِ مدل هیچ‌وقت داخل `text_display` نمی‌رود؛ متن کتاب دست‌نخورده می‌ماند.

پیکربندی gateway از environment خوانده می‌شود (مقدار پیش‌فرض = gateway داخلی):
    LLM_BASE_URL   پیش‌فرض http://172.16.22.60:20128/v1
    LLM_API_KEY    کلید
    LLM_MODEL      پیش‌فرض noor-agents-priority

`enable_thinking: False` لازم است: با thinking روشن، مدل >۱۰۰۰ توکن استدلال
تولید می‌کند و درخواست‌های بزرگ ۵۰۴ می‌گیرند.

نمونۀ اجرا (فقط ۵۰ مسأله):
    .\\.venv\\Scripts\\python.exe scripts\\gen_questions.py --limit 50
    .\\.venv\\Scripts\\python.exe manasek_rag\\build.py --questions data/build/questions.jsonl

کنسول این سیستم cp1252 است؛ متن فارسی چاپ نمی‌شود، فقط شمارنده.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manasek_rag.chunk import HEADER_SEP  # noqa: E402
from manasek_rag.extract import extract_blocks  # noqa: E402
from manasek_rag.normalize import structural_clean  # noqa: E402

# هیچ‌وقت کلید را همین‌جا هارد نکنید؛ از env بخوانید:
#   $env:LLM_BASE_URL / $env:LLM_API_KEY / $env:LLM_MODEL
def _load_dotenv() -> None:
    """خواندن `.env` ریشۀ پروژه (بدون وابستگی؛ مقدارها هیچ‌جا چاپ نمی‌شوند).

    نام‌های پذیرفته‌شده (case-insensitive، خط تیره = زیرخط):
    `LLM_API_KEY` یا `api_key`/`API_KEY`؛ `LLM_BASE_URL` یا `base_url`؛
    `LLM_MODEL` یا `model`. متغیرهای از پیش ست‌شدۀ محیط اولویت دارند.
    """
    p = ROOT / ".env"
    if not p.exists():
        return
    aliases = {
        "API_KEY": "LLM_API_KEY", "APIKEY": "LLM_API_KEY", "KEY": "LLM_API_KEY",
        "BASE_URL": "LLM_BASE_URL", "URL": "LLM_BASE_URL", "ENDPOINT": "LLM_BASE_URL",
        "MODEL": "LLM_MODEL", "MODEL_NAME": "LLM_MODEL",
    }
    for ln in p.read_text(encoding="utf-8-sig").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        k = k.strip().upper().replace("-", "_")
        v = v.strip().strip('"').strip("'")
        if not v:
            continue
        os.environ.setdefault(aliases.get(k, k), v)


_load_dotenv()

BASE_URL = os.environ.get("LLM_BASE_URL", "http://172.16.22.60:20128/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "noor-agents-priority")

OUT = ROOT / "data" / "build" / "questions.jsonl"
MAX_BODY_CHARS = 2600          # سقف متن مسأله که به مدل داده می‌شود
MIN_BODY_CHARS = 80            # مسأله‌های خیلی کوتاه پرسش‌پذیر نیستند
N_PER_ISSUE = 4

SYSTEM = (
    "تو یک دستیار فقهی فارسی‌زبانی. برای یک «مسأله» از کتاب مناسک حج، "
    "پرسش‌هایی می‌سازی که یک مخاطب واقعی ممکن است بپرسد. "
    "قوانین: (۱) فقط فارسی روان و محاوره‌ایِ مؤدبانه؛ (۲) هیچ حکم جدیدی از خودت "
    "نتویج و چیزی که در متن نیست اضافه نکن؛ (۳) اسم مرجع یا کتاب را نیاور؛ "
    "(۴) هر پرسش باید مستقل و بدون ارجاب به «متن بالا» فهمیده شود؛ "
    "(۵) خروجی فقط JSON است، بدون توضیح اضافی و بدون markdown."
)

PROMPT = """برای مسألۀ زیر دقیقاً {n} پرسش بساز و فقط این JSON را برگردان:
{{"questions": [{{"style": "...", "question": "..."}}]}}

سبک‌ها (دقیقاً یکی از این چهار مقدار، به همین ترتیب):
- simple      : پرسش کوتاه و مستقیم
- colloquial  : همان مفهوم به زبان محاورۀ روزمرۀ یک زائر
- scenario    : یک مثال/موقعیت مشخص با جزئیات، بعد پرسش
- keyword     : چند کلیدواژه و اصطلاح فقهی که کاربر احتمالاً سرچ می‌کند (یک رشته، با فاصلۀ معمولی)

مسأله از بخش «{path}» است:

{body}

JSON را برگردان."""


def ask(prompt: str, *, temperature: float = 0.7, max_tokens: int = 700,
        retries: int = 3) -> str:
    """یک فراخوانی chat؛ متن خام پاسخ را برمی‌گرداند (نه parsed)."""
    r = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}",
                 "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,          # < 400 خطر خالی‌شدن content
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120,
    )
    if r.status_code != 200:
        raise RuntimeError(f"http {r.status_code}: {r.text[:160]}")
    msg = r.json()["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning") or "").strip()


def parse_questions(raw: str) -> list[dict]:
    """JSON را از پاسخ بیرون می‌کشد؛ اگر مدل توضیح اضافی داده باشد هم کار می‌کند."""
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
                if len(q) >= 8:
                    out.append({"style": str(it.get("style", "simple")),
                                "question": q})
            if out:
                return out[:N_PER_ISSUE]
        except Exception:
            pass
    # fallback: سطرهای شماره‌گذاری‌شده
    out = []
    for ln in txt.splitlines():
        ln = re.sub(r"^[\s\-•*\d().،]+", "", ln).strip()
        ln = structural_clean(ln)
        if len(ln) >= 12 and ln.endswith(("؟", "?", ".")):
            out.append({"style": "simple", "question": ln})
    return out[:N_PER_ISSUE]


def internal_ids(blocks: list) -> dict[str, str]:
    """xpath → internal_id، با همان قاعدۀ `build.py` (شمارشِ ترتیبیِ بی‌IDها)."""
    seq = 0
    out: dict[str, str] = {}
    for b in blocks:
        if not b.has_id:
            seq += 1
        out[b.xpath] = b.m_id or f"nid-{seq}"
    return out


# ------------------------------------------------------------------ qa ------

QA_PROMPT = """برای پرسش‌وپاسخِ زیر دقیقاً {n} پرسشِ بازنویسی‌شده بساز و فقط این JSON را برگردان:
{{"questions": [{{"style": "...", "question": "..."}}]}}

سبک‌ها (دقیقاً یکی از این چهار مقدار، به همین ترتیب):
- simple      : پرسش کوتاه و مستقیم
- colloquial  : همان مفهوم به زبان محاورۀ روزمرۀ یک زائر
- scenario    : یک مثال/موقعیت مشخص با جزئیات، بعد پرسش
- keyword     : چند کلیدواژه و اصطلاح فقهی که کاربر احتمالاً سرچ می‌کند (یک رشته، با فاصلۀ معمولی)

موضوع: {path}

پرسش اصلی:
{question}

فتوا:
{answer}

JSON را برگردان."""


def gen_qa_questions(args) -> None:
    """پرسش مصنوعی برای چانک‌های qa (docx). internal_id = «<doc_key>-<ord>».

    خروجی در همان questions.jsonl نوشته می‌شود؛ build.py این‌ها را هم مثل
    پرسش‌های مسأله‌ها به چانک kind=question تبدیل می‌کند (لفظی + عصبی + dense).
    """
    from manasek_rag.extract_docx import extract_all

    blocks = extract_all(ROOT)
    out_path = Path(args.out)
    done: set[str] = set()
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["internal_id"])
            except Exception:
                pass
    if done:
        blocks = [b for b in blocks if f"{b.doc_key}-{b.ord_in_doc}" not in done]
    if args.limit:
        blocks = blocks[:args.limit]

    seq = n_q = n_err = 0
    seen_q: set[str] = set()
    mode = "a" if (args.resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
        for b in blocks:
            seq += 1
            body = (b.answer or b.question)[:MAX_BODY_CHARS]
            path = HEADER_SEP.join(b.path) or b.doc_label
            prompt = QA_PROMPT.format(n=N_PER_ISSUE, path=path,
                                      question=b.question[:600], answer=body)
            try:
                raw = ask(prompt)
                items = parse_questions(raw)
            except Exception:            # شبکه/۵۰۴ → رد کن، متوقف نشو
                n_err += 1
                items = []
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for it in items:
                key = it["question"].casefold()
                if key in seen_q or key == (b.question or "").casefold():
                    continue
                seen_q.add(key)
                n_q += 1
                fh.write(json.dumps({
                    "internal_id": f"{b.doc_key}-{b.ord_in_doc}",
                    "issue_no": None,
                    "question": it["question"],
                    "style": it["style"],
                    "source": "synthetic",
                    "model": MODEL,
                    "generated_at": stamp,
                    "validated": False,
                }, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"qa progress blocks={seq} questions={n_q} errors={n_err}", flush=True)
            time.sleep(args.sleep)
    print(f"QA DONE blocks={seq} questions={n_q} errors={n_err} -> {out_path}")


def pick(blocks: list, limit: int, spread: bool = True) -> list:
    """مسأله‌های نماینده: بدنه‌به‌اندازه، پراشدۀ موضوعی، شامل هر سه مسألۀ بی‌ID.

    `limit <= 0` یعنی **همه** مسأله‌های بابدنۀ کافی (پوشش کامل؛ تأیید شدۀ کاربر).
    """
    cand = [b for b in blocks if MIN_BODY_CHARS <= len(b.display_text)]
    if limit <= 0:
        return cand
    if not spread:
        return cand[:limit]
    step = max(1, len(cand) // max(1, limit))
    sel = cand[::step][:limit]
    picked = {b.xpath for b in sel}
    # بی‌IDها را حتماً نگه می‌داریم (شناسۀ مصنوعی‌شان تست می‌شود)
    for b in blocks:
        if not b.has_id and b.xpath not in picked and len(sel) < limit + 3:
            sel.append(b)
            picked.add(b.xpath)
    return sel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50,
                    help="چند مسأله (پیش‌فرض ۵۰ — بیشتر از این تا تأیید کاربر نکنید)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--resume", action="store_true",
                    help="مسأله‌هایی که قبلاً پرسش دارند رد کن")
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--source", choices=["issues", "qa", "both"], default="issues",
                    help="issues=مسأله‌های XML؛ qa=سؤال‌وجواب‌های docx؛ both=هر دو")
    args = ap.parse_args()

    if args.source in ("qa", "both"):
        gen_qa_questions(args)
        if args.source == "qa":
            return 0

    blocks = extract_blocks(str(ROOT / "Manasek Haj.xml"))
    done: set[str] = set()
    out_path = Path(args.out)
    if args.resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["internal_id"])
            except Exception:
                pass

    iid_of = internal_ids(blocks)
    chosen = pick(blocks, args.limit)
    if done:
        chosen = [b for b in chosen if iid_of[b.xpath] not in done]

    seq = 0
    n_q = 0
    n_err = 0
    seen_q: set[str] = set()
    mode = "a" if (args.resume and out_path.exists()) else "w"
    with out_path.open(mode, encoding="utf-8", newline="\n") as fh:
        for b in chosen:
            seq += 1
            iid = iid_of[b.xpath]
            body = structural_clean(b.display_text)[:MAX_BODY_CHARS]
            path = HEADER_SEP.join(b.path[1:]) or BOOK_PATH_FALLBACK
            prompt = PROMPT.format(n=N_PER_ISSUE, path=path, body=body)
            try:
                raw = ask(prompt)
                items = parse_questions(raw)
            except Exception as exc:            # شبکه/۵۰۴ → رد کن، متوقف نشو
                n_err += 1
                items = []
                raw = f"ERROR {type(exc).__name__}: {exc}"
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for it in items:
                key = it["question"].casefold()
                if key in seen_q:               # تکرارِ مدل را نگه نمی‌داریم
                    continue
                seen_q.add(key)
                n_q += 1
                fh.write(json.dumps({
                    "internal_id": iid,
                    "issue_no": b.m_id,
                    "question": it["question"],
                    "style": it["style"],
                    "source": "synthetic",
                    "model": MODEL,
                    "generated_at": stamp,
                    "validated": False,
                }, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"progress issues={seq} questions={n_q} errors={n_err}")
            time.sleep(args.sleep)

    print(f"DONE issues={seq} questions={n_q} errors={n_err} unique={len(seen_q)}"
          f" -> {out_path}")
    return 0


BOOK_PATH_FALLBACK = "مناسک حج"

if __name__ == "__main__":
    raise SystemExit(main())
