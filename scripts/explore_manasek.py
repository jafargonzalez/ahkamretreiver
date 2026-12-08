# -*- coding: utf-8 -*-
"""
تحلیل ساختاری فایل‌های «مناسک حج» (XML / JSON) برای طراحی استراتژی چانک‌بندی RAG.
خروجی: data/explore_report.txt  (UTF-8)
"""
from __future__ import annotations

import json
import os
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XML_PATH = ROOT / "Manasek Haj.xml"
JSON_PATH = ROOT / "Manasek Haj.json"
OUT_DIR = ROOT / "data" / "reports"
OUT_DIR.mkdir(exist_ok=True)
OUT = OUT_DIR / "explore_report.txt"

lines: list[str] = []


def p(text: str = "") -> None:
    lines.append(text)


# ---------------------------------------------------------------- helpers ----
ARABIC = re.compile(r"[\u0600-\u06FF]")
CHARS_29 = re.compile(r"[^\u060C\u060D\u0621-\u063A\u0640-\u0642\u0643-\u0648\u0649-\u06FF]")


def normalize_29(text: str) -> str:
    """29-glyph Persian/Arabic normalisation (Yass-like, subset)."""
    t = text
    t = t.replace("\u0643", "\u062A").replace("\u064A", "\u06CC")
    t = re.sub(r"[\u064B-\u0652\u0670\u0653-\u065F\u0640]", "", t)  # i\'rab + tatweel
    t = t.replace("\u0655", "").replace("\u0656", "")
    t = t.replace("\u0651", "")
    return t


def strip_tags(raw: str) -> str:
    return re.sub(r"<[^>]+>", " ", raw)


def words(text: str) -> list[str]:
    return re.findall(r"[\u0600-\u06FF]+", text)


def letters29(text: str) -> str:
    return "".join(CHARS_29.sub("", normalize_29(w)) for w in words(text))


def n_letters(text: str) -> int:
    return len(letters29(text))


# ------------------------------------------------------------------ XML ------
p("=" * 78)
p("1) فایل XML")
p("=" * 78)

raw_xml = XML_PATH.read_text(encoding="utf-8", errors="replace")
p(f"حجم فایل            : {len(raw_xml):,} کاراکتر")

# elementtree with tail handling -> build flat record list per <M>
tree = ET.parse(XML_PATH)
book = tree.getroot()

records: list[dict] = []


def text_of(el) -> str:
    parts = []
    if el.text:
        parts.append(el.text)
    for ch in el:
        if ch.tag in {"Arb", "Footnote", "FootnoteNum", "FootnoteLnk"}:
            pass
        parts.append(text_of(ch))
        if ch.tail:
            parts.append(ch.tail)
    return "".join(parts)


def walk(el, path):
    tag = el.tag
    title = (el.get("T") or "").strip()
    newpath = path
    if tag in ("S", "SS") and title:
        newpath = path + [title]
    if tag == "M":
        arb = [ (a.text or "") for a in el.iter("Arb") ]
        body_parts = []
        if el.text:
            body_parts.append(el.text)
        for ch in el:
            if ch.tag == "Arb":
                if ch.tail:
                    body_parts.append(ch.tail)
                continue
            if ch.tag in ("Footnote", "FootnoteNum", "FootnoteLnk"):
                if ch.tail:
                    body_parts.append(ch.tail)
                continue
            body_parts.append(text_of(ch))
            if ch.tail:
                body_parts.append(ch.tail)
        body = "".join(body_parts)
        records.append(
            dict(
                id=el.get("ID"),
                path=newpath,
                level=len(newpath),
                arabic=arb,
                body=body,
                raw="".join(body_parts),
            )
        )
        return
    for ch in el:
        walk(ch, newpath)


walk(book, [])
p(f"تعداد بلوک <M>      : {len(records)}")
p(f"عمق سلسله‌مراتب    : توزیع = {dict(sorted(Counter(r['level'] for r in records).items()))}")

# hierarchy enumeration
chapters = [ (s.get('T') or '').strip() for s in book.findall('S') ]
p(f"تعداد <S> سطح‌اول  : {len(chapters)}")
p("عناوین سطح S (فصل‌ها/بخش‌ها):")
for s in book.findall("S"):
    t = (s.get("T") or "").strip()
    subs = [(x.get("T") or "").strip() for x in s.findall("S")]
    sss = len(s.findall("SS")) + sum(len(x.findall("SS")) for x in s.findall("S"))
    ms = len(s.findall("SS/M")) + sum(len(x.findall("SS/M")) for x in s.findall("S"))
    ms_all = len(list(s.iter("M")))
    p(f"  • S[{t}]  | S-فرزند={len(subs)} {subs if subs else ''} | SS={sss} | M={ms_all}")

# ---------------------------------------------------------------- sizes -----
lens_c = [len(r["body"].strip()) for r in records]
lens_w = [len(words(r["body"])) for r in records]
lens_l = [n_letters(r["body"]) for r in records]

p("")
p("=" * 78)
p("2) توزیع اندازه بلوک‌های <M> (واحد تفکر: ~100 token ≈ 400 حرف فاصله‌نما/29گانه)")
p("=" * 78)


def stats(name, arr):
    arr = sorted(arr)
    q = lambda f: arr[min(len(arr) - 1, int(f * len(arr)))]
    p(
        f"{name:28s} min={arr[0]:>6,}  p10={q(.10):>6,}  p25={q(.25):>6,}  median={q(.5):>6,}  "
        f"p75={q(.75):>6,}  p90={q(.90):>6,}  p95={q(.95):>6,}  p99={q(.99):>6,}  max={arr[-1]:>7,}  mean={statistics.mean(arr):>7,.0f}"
    )


stats("کاراکتر (خام)", lens_c)
stats("کلمه (عربی/فارسی)", lens_w)
stats("حرف ۲۹گانه (بدون فاصله)", lens_l)

buckets = Counter()
for L in lens_l:
    if L < 150:
        buckets["A. <150 حرف (≈<40 tok)"] += 1
    elif L < 400:
        buckets["B. 150-399 (≈40-110 tok)"] += 1
    elif L < 900:
        buckets["C. 400-899 (≈110-250 tok)"] += 1
    elif L < 1800:
        buckets["D. 900-1799 (≈250-500 tok)"] += 1
    elif L < 3600:
        buckets["E. 1800-3599 (≈0.5-1k tok)"] += 1
    else:
        buckets["F. >=3600 (>1k tok)"] += 1
p("")
p("توزیع بلوک‌ها بر اساس حجم:")
for k in sorted(buckets):
    p(f"  {k:32s}: {buckets[k]:>5}  ({buckets[k]/len(records)*100:5.1f}%)")

tot_letters = sum(lens_l)
p(f"\nمجموع حجم متن بدنه: {tot_letters:,} حرف  ≈ {tot_letters/1600:,.0f} تا {tot_letters/900:,.0f} توکن")
p(f"تقریب ساده (x≈1.6 توکن/حرف فارسی): ≈ {tot_letters*1.6/1000:,.1f}K توکن برای کل کتاب")

# ------------------------------------------------------------- structure ----
p("")
p("=" * 78)
p("3) ویژگی‌های متنی که روی استراتژی چانک اثر می‌گذارند")
p("=" * 78)

# 3.1 split-sentence blocks: block ending without terminator
terminators = ("۔", ".", "؟", "!", "…", ")", "”", "\"")
no_term = [r for r in records if r["body"].strip() and not r["body"].strip().endswith(terminators)]
p(f"بلوک‌هایی که به نقطه/پایان‌نشان ختم نمی‌شوند : {len(no_term)} / {len(records)}")

# 3.2 blocks that are pure list / numbered
listish = [r for r in records if re.search(r"(^|\s)([1-9۱-۹][)ٖ.،]|-\s|•)", r["body"])]
p(f"بلوک‌های شامل فهرست شماره‌دار/بولت        : {len(listish)}")

# 3.3 conditional / rule heavy
cond = [r for r in records if re.search(r"(اگر|هرگاه|چنانچه|به‌شرط|مشروط|در صورت|مستثنی|مگر)", r["body"])]
p(f"بلوک‌های مشروط/قاعدی (اگر، هرگاه، ...)     : {len(cond)}")

# 3.4 arabic inline
with_arb = [r for r in records if r["arabic"]]
p(f"بلوک‌های دارای متن عربی (آیه/روایت)        : {len(with_arb)}  (جمع آیات/روایات: {sum(len(r['arabic']) for r in records)})")

# 3.5 markers inside text
marker_counter = Counter()
sample_marks = defaultdict(list)
for r in records:
    for m in re.finditer(r"<([A-Za-z\u0600-\u06FF\u060C]+)([^>]*)>", r["raw"]):
        marker_counter[m.group(1)] += 1
        if len(sample_marks[m.group(1)]) < 6:
            sample_marks[m.group(1)].append((r["id"], m.group(0)[:80]))
p(f"تگ‌های باقی‌مانده داخل متن (نشانگرها)        : {dict(marker_counter.most_common(20))}")
for k, v in sample_marks.items():
    p(f"   نمونه {k}: {v[:3]}")

# 3.6 footnotes
p(f"پاورقی‌ها (Footnote)                        : {len(list(book.iter('Footnote')))}  , لینک پاورقی: {len(list(book.iter('FootnoteLnk')))}")
p(f"لینک‌های متنی (MLnk)                        : {len(list(book.iter('MLnk')))}")
mlink_samples = [ET.tostring(e, encoding='unicode') for e in list(book.iter("MLnk"))[:8]]
for s in mlink_samples:
    p("   " + s[:160])

# 3.7 heading-only / very short SS groups
ss_of = {}
for ss in book.iter("SS"):
    ms = ss.findall("M")
    ss_of[(ss.get("T") or "").strip()] = sum(n_letters(text_of(m)) for m in ms)
tiny = {k: v for k, v in ss_of.items() if v < 150}
p(f"عناوین SS با محتوای خیلی کم (<150 حرف)     : {len(tiny)} / {len(ss_of)}")

# 3.8 duplicated / near-duplicate headings
duph = [k for k, c in Counter(k for r in records for k in [r["path"][-1] if r["path"] else ""]).items() if c > 1]
p(f"عناوین SS تکراری در کتاب                   : {len(duph)}  نمونه: {duph[:12]}")

# 3.9 cross references in text
xref = Counter()
for r in records:
    for m in re.finditer(r"(مسألۀ?|مسیلۀ?|ببینید|مراجعه کنید|پیش‌تر|قبلاً|رک\b|ر.ک)[^.۔]{0,60}", r["body"]):
        xref[m.group(1)] += 1
p(f"ارجاعات متنی (ر.ک، ببینید، مسئله ...)      : {dict(xref.most_common(12))}")

# 3.10 key religious entities frequency
terms = ["طواف", "سعی", "تقصیر", "تقصیر", "وقوف", "عرفه", "مشعر", "منی", "مزدلفه", "حرام", "احرام",
         "کفایت", "بطلان", "باقی", "مستحب", "واجب", "حرام", "نجس", "قضا", "هدی", "دم", "نذر",
         "عمره", "تمتع", "قران", "افراد", "مستطیع", "نیابت", "حائض", "جواب", "سؤال", "شک", "سهو", "سهو"]
cnt = Counter()
alltext = " \n ".join(r["body"] for r in records)
for t in set(terms):
    cnt[t] = alltext.count(t)
p("فرکانس برخی کلیدواژه‌های حوزه‌ای: " + ", ".join(f"{k}={v}" for k, v in cnt.most_common(24)))

# ------------------------------------------------------------------ JSON ----
p("")
p("=" * 78)
p("4) فایل JSON: آیا معادل XML است؟")
p("=" * 78)
obj = json.loads(JSON_PATH.read_text(encoding="utf-8"))
p(f"کلیدهای سطح ریشه     : {list(obj.keys())}")


def walk_json(node, path, out):
    if isinstance(node, dict):
        if "M" in node:
            ms = node["M"] if isinstance(node["M"], list) else [node["M"]]
            for m in ms:
                if isinstance(m, dict):
                    out.append((path, m.get("@ID"), str(m.get("#text", ""))))
                elif isinstance(m, str):
                    out.append((path, None, m))
        for k, v in node.items():
            if k in ("M", "#text"):
                continue
            if isinstance(v, (dict, list)):
                title = None
                if isinstance(v, dict):
                    title = v.get("@T")
                walk_json(v, path + [title] if title else path, out)
            elif k == "@T" and isinstance(v, str):
                pass
    elif isinstance(node, list):
        for item in node:
            walk_json(item, path, out)


jrecs = []
walk_json(obj["book"], [], jrecs)
p(f"تعداد بلوک M در JSON : {len(jrecs)}")
jid = [r[1] for r in jrecs if r[1]]
xidd = [r["id"] for r in records if r["id"]]
p(f"دارای @ID            : JSON={len(jid)}  XML={len(xidd)}  اشتراک IDها={len(set(map(str,jid)) & set(xidd))}")
p(f"تعداد مسیرهای سلسله‌مراتبی یکتا در JSON: {len(set(tuple(r[0]) for r in jrecs))}")
jlens = sorted(n_letters(r[2]) for r in jrecs)
p(f"حجم بلوک JSON (حرف ۲۹گانه): median={jlens[len(jlens)//2]:,}  max={jlens[-1]:,}  total={sum(jlens):,}")
p(f"مجموع حجم XML               : {tot_letters:,}  → اختلاف: {sum(jlens)-tot_letters:+,}")

# does JSON contain inline markers as text?
keys = Counter()


def collect_keys(n):
    if isinstance(n, dict):
        for k, v in n.items():
            keys[k] += 1
            collect_keys(v)
    elif isinstance(n, list):
        for i in n:
            collect_keys(i)


collect_keys(obj)
p(f"همه کلیدهای JSON: {dict(keys.most_common(30))}")
has_markup = sum(1 for r in jrecs if "<" in r[2])
p(f"بلوک‌های JSON که هنوز نشانه‌گذاری <...> داخل متن دارند: {has_markup}")

# --------------------------------------------------------------- samples ----
p("")
p("=" * 78)
p("5) نمونه‌های واقعی برای تصمیم چانک")
p("=" * 78)


def show(r, n=420):
    body = re.sub(r"\s+", " ", r["body"]).strip()
    return " / ".join(r["path"]) + "  ⟶  " + body[:n]


p("\n--- کوتاه‌ترین ۶ بلوک ---")
for r in sorted(records, key=lambda x: n_letters(x["body"]))[:6]:
    p("• " + show(r, 200))
p("\n--- بلندترین ۶ بلوک ---")
for r in sorted(records, key=lambda x: -n_letters(x["body"]))[:6]:
    p("• " + show(r, 500))
p("\n--- نمونه بلوک دارای عربی ---")
for r in with_arb[:3]:
    p("• " + show(r, 400))
    p("   ARB: " + re.sub(r"\s+", " ", " | ".join(r["arabic"]))[:220])
p("\n--- نمونه بلوک مشروط (فقهی/قاعدی) ---")
for r in cond[:4]:
    p("• " + show(r, 400))

# deepest path list for parent-child chunking
p("")
p("=" * 78)
p("6) فهرست کامل سلسله‌مراتب (برای parent-child / contextual chunking)")
p("=" * 78)
paths = Counter()
for r in records:
    paths[" > ".join(r["path"])] += 1
for i, (k, v) in enumerate(sorted(paths.items()), 1):
    p(f"{i:>4}. [{v:>3}M] {k}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("written:", OUT, len(lines), "lines")
