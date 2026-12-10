# -*- coding: utf-8 -*-
"""بسط پرسش مکلف (Query Expansion) — گزینه‌محور و انتخابی.

هر گزینه = یک «بسط» با شناسه. سه خانواده:
  - rule   : آفلاین و قطعی (واژگان فقهی از facets + قواعد مناسک)
  - stage2 : نیازمند یک بازیابی اولیه (بافت ارجاعات درون‌متنی)
  - llm    : با یک فراخوانی دسته‌ای gateway تولید می‌شود (enable_thinking=False)

هیچ بسطی فتوا نیست؛ فقط پل بازیابی است. متن بسط‌ها در پاسخ برمی‌گردد تا
کاربر ببیند دقیقاً چه چیزی به پرسش اصلی چسبیده است.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    p = ROOT / ".env"
    if not p.exists():
        return
    aliases = {"API_KEY": "LLM_API_KEY", "APIKEY": "LLM_API_KEY", "KEY": "LLM_API_KEY",
               "BASE_URL": "LLM_BASE_URL", "URL": "LLM_BASE_URL", "ENDPOINT": "LLM_BASE_URL",
               "MODEL": "LLM_MODEL", "MODEL_NAME": "LLM_MODEL"}
    for ln in p.read_text(encoding="utf-8-sig").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        k = k.strip().upper().replace("-", "_")
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(aliases.get(k, k), v)


_load_dotenv()
BASE_URL = os.environ.get("LLM_BASE_URL", "http://172.16.22.60:20128/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "noor-agents-priority")

# ------------------------------------------------------------- واژگان ----
FURUDH = "عمد سهو اشتباه فراموشی نسیان جهل بی‌علمی اضطرار ناچاری اجبار"
RELATIONS = "جزء شرط رکن مبطل باطل‌کننده کفاره جبران"
VALIDITY = "شرایط صحت موانع صحت صحیح باطل فاسد رکن"
PLACES = "حرم مکه مسجدالحرام مسجدالنبی عرفات مشعرالحرام منا منی جمرات صفا مروه حطیم مقام ابراهیم"
TIMES = "وقت ظهر مغرب غروب شب روز نای شب عرفات"
HAJJ_TYPES = "حج تمتع حج افراد حج قران عمره مفرده عمره تمتع"

# موضوع → بسط‌های هم‌خانواده (ق16)
TOPIC_EXP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("طواف",), "طواف نساء طواف وداع طواف عمره طواف دخول طواف حج طواف صلاته"),
    (("سعی", "صفا", "مروه"), "سعی بین صفا و مروه شوط سعی طواف"),
    (("رمی", "جمره", "حصبه"), "جمره اولی وسطی عقبه ایام تشریق رمی حصى"),
    (("تقصیر", "حلق"), "تقصیر حلق کوتاه کردن مو ناخن"),
    (("احرام", "تلبس", "میقات"), "تلبس میقات محرّمات احرام لبیک احرام بستن"),
    (("وقفه", "وقف", "عرفات"), "وقوف اختیاری اضطراری ظهر و عصر مشعر مزدلفة"),
    (("هدی", "قربانی", "ذبح"), "هدی قربانی شتر گوسفند گوشت قربانی تقسیم"),
    (("کفاره", "کفّاره"), "کفاره اطعام صیام صدقه جبران"),
    (("جماع", "استمناء", "مباشرت"), "جماع در احرام مبشرات کفاره جماع فاسد شدن حج"),
    (("تیمم", "وضو", "غسل"), "تیمم جبیرهوضو غسل جنابت طهارت"),
)
CONSTRAINT_RE = re.compile(
    r"(عمدًا|عمداً|عمدی|سهو|سهوا|سهوی|اشتباه|خطأ|فراموش|نسیان|ناسی|جاهل|جاهلاً|بی‌علم|اضطرار|ناچار|مجبور|اجبار)")


@dataclass(slots=True)
class Option:
    id: int
    key: str
    label: str
    kind: str  # rule | stage2 | llm


OPTIONS: list[Option] = [
    Option(1, "norm", "نرمال‌سازی املا و نیم‌فاصله (مسئله/مساله، ی/ک عربی)", "rule"),
    Option(2, "spellvar", "واریانت‌های املایی هم‌زمان", "rule"),
    Option(3, "hyde", "پاسخ فرضی به سبک مناسک — HyDE (فقط پل بازیابی، نه فتوا)", "llm"),
    Option(4, "decompose", "تجزیه به پرسش‌های فرعی (تکلیفی/وضعی/کفاره/نیابت)", "llm"),
    Option(5, "paraphrase", "پرسش‌های هم‌معنا با حفظ اصطلاحات مناسک", "llm"),
    Option(6, "formalize", "تبدیل تعبیر عامیانه به تعبیر رسمی مناسک", "llm"),
    Option(7, "intent", "بسط بر اساس قصد پرسش (حکم وقت مکان ترتیب کفاره نیابت)", "llm"),
    Option(8, "relations", "اصطلاحات روابط فقهی (جزء / شرط / مبطل / کفاره‌دار)", "rule"),
    Option(9, "furudh", "فروض فقهی (عمد، سهو، جهل، نسیان، اضطرار، اجبار)", "rule"),
    Option(10, "arkan", "اجزای عمل (احرام، طواف، سعی، رمی، تقصیر، حلق)", "rule"),
    Option(11, "validity", "شرایط و موانع صحت", "rule"),
    Option(12, "refs1", "شمارۀ مسائل مرتبط و ارجاعات درون‌متنی (یک‌لایه)", "stage2"),
    Option(13, "refs2", "زنجیرۀ ارجاعات دولایه", "stage2"),
    Option(14, "compare", "پرسش مقایسه‌ای (مرد/زن، صروره/غیرصروره، عمد/سهو)", "llm"),
    Option(15, "negative", "پرسش منفی محترمانه (آیا … صحیح نیست؟)", "llm"),
    Option(16, "topics", "موضوعات مرتبط از فهرست مناسک (طواف نساء/وداع/…)", "rule"),
    Option(17, "clarify", "پرسش اصلاحی واژگانی (مقصود از این تعبیر چیست؟)", "llm"),
    Option(18, "places", "مکان و زمان عمل (حرم، عرفات، مشعر، منا، وقت‌ها)", "rule"),
    Option(19, "hajjtypes", "نوع حج و عمره (تمتع، افراد، قران، عمره مفرده)", "rule"),
    Option(20, "constraints", "حفظ قیود مؤثر (عمداً/جاهلاً/ناسیاً) در همه بسط‌ها", "rule"),
]
BY_KEY = {o.key: o for o in OPTIONS}

LLM_INSTRUCTIONS = {
    "hyde": ("hyde", "یک «پاسخ فرضی» کوتاه (حداکثر ۴۵ واژه) به سبک و لحن کتاب مناسک "
                     "به این پرسش بنویس؛ فقط برای پل بازیابی، با تعبیر «احتمالاً / معمولاً»، "
                     "بدون ادعای فتوا."),
    "decompose": ("decompose", "پرسش را به ۲ تا ۳ پرسش فرعی دقیق بشکن: یکی حکم تکلیفی، "
                               "یکی حکم وضعی (صحت/بطلان)، در صورت ارتباط کفاره یا نیابت. "
                               "هر سه را در یک رشته با جداکننده « | » بده."),
    "paraphrase": ("paraphrase", "دو پرسش هم‌معنای دیگر با حفظ اصطلاحات فقهی مناسک، "
                                 "در یک رشته با جداکننده « | »."),
    "formalize": ("formalize", "همین پرسش را با تعبیر رسمی و محترمانۀ کتاب مناسک بازنویسی کن "
                               "(تعبیر عامیانه به اصطلاح فقهی، بدون تغییر مقصود)."),
    "intent": ("intent", "با تشخیص قصد پرسش (حکم تکلیفی/وضعی، وقت، مکان، ترتیب و موالات، "
                         "کفاره، نیابت)، پرسش را در همان جهت بسط بده (یک رشته)."),
    "compare": ("compare", "یک پرسش مقایسه‌ای مرتبط بساز (مثلاً تفاوت حکم مرد و زن، "
                           "صروره و غیرصروره، عمد و سهو، حج تمتع و عمره مفرده)."),
    "negative": ("negative", "یک پرسش منفی محترمانه بساز: «آیا فلان عمل در فلان فرض صحیح "
                             "نیست؟/باطل است؟» برای پوشش پرسش‌های بطلان."),
    "clarify": ("clarify", "یک پرسش اصلاحی واژگانی بساز: «مقصود از فلان تعبیر به کار رفته "
                           "در پرسش در اصطلاح مناسک چیست؟»"),
}


# --------------------------------------------------------- بسط‌های قاعده ----
def _norm(q: str) -> str:
    from manasek_rag.normalize import normalize_query

    return normalize_query(q)


def _rule_variants(key: str, query: str) -> list[str]:
    qn = _norm(query)
    if key == "norm":
        return [qn] if qn != query else []
    if key == "spellvar":
        from manasek_rag.normalize import normalize_query_variants

        vs = normalize_query_variants(query)
        return [v for v in vs[1:4] if v != query]
    if key == "relations":
        return [f"{query} {RELATIONS}"]
    if key == "furudh":
        return [f"{query} احکام {FURUDH}"]
    if key == "validity":
        return [f"{query} {VALIDITY}"]
    if key == "places":
        return [f"{query} احکام مکان و زمان: {PLACES} {TIMES}"]
    if key == "hajjtypes":
        return [f"{query} {HAJJ_TYPES}"]
    if key == "arkan":
        extra = ""
        if re.search(r"حج|عمره|مناسک", qn):
            extra = "احرام طواف سعی صفا مروه رمی جمرات تقصیر حلق وقف عرفات مشعر"
        else:
            for terms, ex in TOPIC_EXP:
                if any(t in qn for t in terms):
                    extra += ex + " "
        return [f"{query} اجزای عمل: {extra.strip()}"] if extra.strip() else []
    if key == "topics":
        extra = ""
        for terms, ex in TOPIC_EXP:
            if any(t in qn for t in terms):
                extra += ex + " "
        return [f"{query} مرتبط با: {extra.strip()}"] if extra.strip() else []
    if key == "constraints":
        found = list(dict.fromkeys(CONSTRAINT_RE.findall(qn)))
        return [f"{query} (با لحاظ قید: {'، '.join(found)})"] if found else []
    return []


# -------------------------------------------------- بسط مرحله‌۲ (ارجاعات) ----
def _ref_no(r: dict) -> int | None:
    """شمارۀ مسألۀ مقصد از ref درون‌چانکی (فیلد `target` رشته‌ای، mlnk/*)."""
    if not isinstance(r, dict):
        return None
    t = r.get("target") or r.get("target_issue_no")
    try:
        n = int(str(t).strip())
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 1143 else None


def _refs_variant(query: str, depth: int, retrieve_fn) -> list[str]:
    from . import store

    try:
        hits = retrieve_fn(query, "bm25", 5, scope="chunks")
    except Exception:
        return []
    nums: list[int] = []
    for h in hits:
        md = h.get("metadata") or {}
        if md.get("issue_no") and md["issue_no"] not in nums:
            nums.append(md["issue_no"])
        for r in md.get("refs") or []:
            t = _ref_no(r)
            if t and t not in nums:
                nums.append(t)
    if depth >= 2 and nums:
        # پرش دوم: خودِ چانک آن شماره‌مسائل را بردار و refs آنها را هم اضافه کن
        try:
            cids = [f"manasek:m:{n}" for n in nums[:8]]
            for rec in store.fetch_by_chunk_ids(cids):
                for r in rec.get("refs") or []:
                    t = _ref_no(r)
                    if t and t not in nums:
                        nums.append(t)
        except Exception:
            pass
    nums = nums[:10]
    if not nums:
        return []
    fa = "، ".join(str(n) for n in nums)
    return [f"{query} (مرتبط با مسائل {fa})"]


# --------------------------------------------------------------- LLM ----
def _llm_batch(query: str, keys: list[str]) -> tuple[list[tuple[str, str]], str | None]:
    """یک فراخوانی برای همه گزینه‌های llm. بازگشت: [(key, text)], خطا."""
    if not API_KEY:
        return [], "کلید LLM تنظیم نشده (.env → api_key)"
    lines = "\n".join(f"- {k}: {instr}" for k, instr in
                      ((k, LLM_INSTRUCTIONS[k][1]) for k in keys))
    prompt = (
        "پرسش یک مکلف درباره مناسک حج:\n"
        f"«{query}»\n\n"
        "برای هر کلید زیر دقیقاً یک رشته فارسی بساز. اصطلاحات فقهی را حفظ کن؛ حکم جدید "
        "نتویج؛ اسم مرجع/کتاب نیاور. خروجی فقط JSON:\n"
        '{"variants": [{"id": "کلید", "text": "..."}]}\n\n'
        f"کلیدها و توضیح هر کدام:\n{lines}"
    )
    try:
        r = requests.post(
            f"{BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json={"model": MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.4, "max_tokens": 900,
                  "chat_template_kwargs": {"enable_thinking": False}},
            timeout=120,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*\}", content, re.S)
        data = json.loads(m.group(0)) if m else {}
        out = []
        for v in data.get("variants", []):
            k, t = str(v.get("id", "")).strip(), str(v.get("text", "")).strip()
            if k in keys and t:
                out.append((k, t))
        return out, (None if out else "پاسخ مدل قابل تجزیه نبود")
    except Exception as exc:  # noqa: BLE001
        return [], f"{type(exc).__name__}: {exc}"[:160]


# ------------------------------------------------------------- ورودی ----
def build(query: str, keys: list[str], include_original: bool,
          retrieve_fn) -> dict:
    """بسط کامل. keys: کلیدهای option انتخابی. retrieve_fn برای گزینه‌های stage2."""
    t0 = time.time()
    variants: list[dict] = []
    errors: list[str] = []
    if include_original:
        variants.append({"key": "original", "label": "خود پرسش اصلی", "text": query})
    llm_keys = [k for k in keys if BY_KEY.get(k) and BY_KEY[k].kind == "llm"]
    for k in keys:
        opt = BY_KEY.get(k)
        if not opt:
            errors.append(f"گزینهٔ ناشناخته: {k}")
            continue
        if opt.kind == "rule":
            for txt in _rule_variants(k, query):
                variants.append({"key": k, "label": f"ق{opt.id} {opt.label}", "text": txt})
        elif opt.kind == "stage2":
            for txt in _refs_variant(query, 2 if k == "refs2" else 1, retrieve_fn):
                variants.append({"key": k, "label": f"ق{opt.id} {opt.label}", "text": txt})
    if llm_keys:
        got, err = _llm_batch(query, llm_keys)
        if err:
            errors.append(f"LLM: {err}")
        for k, txt in got:
            opt = BY_KEY[k]
            for part in [p.strip() for p in txt.split(" | ")] if " | " in txt else [txt]:
                if part:
                    variants.append({"key": k, "label": f"ق{opt.id} {opt.label}", "text": part})
    # حذف تکراری‌ها
    seen: set[str] = set()
    uniq = []
    for v in variants:
        ck = v["text"].casefold()
        if ck not in seen:
            seen.add(ck)
            uniq.append(v)
    return {"query": query, "variants": uniq, "errors": errors or None,
            "elapsed": round(time.time() - t0, 2)}
