# -*- coding: utf-8 -*-
"""اندازۀ «سودِ» نرمال‌سازی روی همین corpus.

سه پرسش را با عدد جواب می‌دهد تا تصمیم مرحلۀ نرمال‌سازی حدسی نباشد:
  ۱) آیا فیلدهای display/embed/norm واقعاً متفاوت‌اند و چقدر؟
  ۲) نرمال‌سازی چند تا «تکرار پنهان» (یکی با اعراب/کاف عربی/می جدا) را آشکار می‌کند؟
  ۳) یک بازیاب واژگانی ساده با norm چند تا از پرسش‌های واقعیِ کاربر را
     پیدا می‌کند که با متن خام پیدا نمی‌کند؟   ← مهم‌ترین عدد

خروجی: data/reports/normalization_gain.txt  (فارسی به stdout چاپ نمی‌شود)
"""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manasek_rag.extract import extract_blocks          # noqa: E402
from manasek_rag.normalize import (                      # noqa: E402
    HONORIFIC_RE,
    MI_PREFIX_RE,
    normalize_block,
    strip_diacritics,
    strip_punct,
    to_29_glyph,
    unify_digits,
)

OUT = ROOT / "data" / "reports" / "normalization_gain.txt"
L: list[str] = []


def say(s: str = "") -> None:
    L.append(s)


blocks = extract_blocks(ROOT / "Manasek Haj.xml")
res = {b.m_id: normalize_block(b.display_text, " ".join(b.ar_texts) if b.ar_texts else None)
       for b in blocks}

say("=" * 78)
say("A) تفاوت سه نسخۀ متن روی ۱۱۴۶ بلوک")
say("=" * 78)
diff_emb = sum(1 for r in res.values() if r.embed != r.display)
diff_nrm = sum(1 for r in res.values() if r.norm != r.display)
chars_d = sum(len(r.display) for r in res.values())
chars_e = sum(len(r.embed) for r in res.values())
chars_n = sum(len(r.norm) for r in res.values())
say(f"  embed != display : {diff_emb} بلوک      norm != display : {diff_nrm} بلوک")
say(f"  مجموع حروف: display={chars_d:,}  embed={chars_e:,} ({chars_e/chars_d-1:+.1%})  "
    f"norm={chars_n:,} ({chars_n/chars_d-1:+.1%})")
say(f"  بلوک‌های دارای arabic: {sum(1 for r in res.values() if r.ar_display)}   "
    f"القابِ حذف‌شده: {sum(len(r.honorifics) for r in res.values())}   "
    f"template_id گرفته: {sum(1 for r in res.values() if r.template_id)}")
say(f"  note‌های ثبت‌شده: {Counter(n.split('=')[0] for r in res.values() for n in r.notes).most_common(8)}")

say()
say("=" * 78)
say("B) تکرار پنهان — یکسان‌سازی باعث dedupe می‌شود؟")
say("=" * 78)
def group(key) -> int:
    g = defaultdict(list)
    for b in blocks:
        k = key(res[b.m_id], b)
        if k:
            g[k].append(b.m_id)
    dup = {k: v for k, v in g.items() if len(v) > 1}
    return len(dup), sum(len(v) for v in dup.values())

d_disp, n_disp = group(lambda r, b: r.display)
d_norm, n_norm = group(lambda r, b: r.norm)
say(f"  گروه‌های تکراری روی display : {d_disp} گروه / {n_disp} بلوک")
say(f"  گروه‌های تکراری روی norm    : {d_norm} گروه / {n_norm} بلوک")
say("  → اگر norm > display است، این بلوک‌ها فقط به‌خاطر اعراب/کاف/ارقام متفاوت به نظر می‌رسیدند.")

#Near-duplicate: same norm after removing honorifics+punct is already norm; show a few examples
g = defaultdict(list)
for b in blocks:
    if res[b.m_id].norm:
        g[res[b.m_id].norm].append(b.m_id)
say("  نمونۀ گروه‌های هم‌norm: " + str([v for v in g.values() if len(v) > 1][:8]))

say()
say("=" * 78)
say("C) سود روی بازیابی واژگانی (BM25 ساده، بدون مدل)")
say("=" * 78)
say("  روش: روی هر دو ایندکس (display خام / text_norm) کوئری می‌زنیم.")
say("  کوئری‌ها از خودِ corpus ساخته می‌شوند: یک اصطلاح واقعی از یک بلوک برداشته")
say("  و با «آلودگیِ رایجِ کاربر» مخدوش می‌شود (ك/ي عربی، اعراب، «می » جدا، رقم).")
say("  اگر norm بلوک را پیدا کند و display نه، آن تفاوت سودِ مستقیم نرمال‌سازی است.")


def tokenize(t: str) -> list[str]:
    return [w for w in re.split(r"\s+", t) if len(w) > 1]


def build_index(texts: list[str]):
    df: Counter[str] = Counter()
    tf: list[Counter[str]] = []
    for t in texts:
        c = Counter(tokenize(t))
        tf.append(c)
        df.update(c)
    n = max(1, len(texts))
    idf = {w: math.log(1 + (n - v + .5) / (v + .5)) for w, v in df.items()}
    return tf, idf


def search(q: str, tf, idf, dl, avgdl: float, k: int = 5) -> list[int]:
    best: dict[int, float] = defaultdict(float)
    for w in set(tokenize(q)):
        i = idf.get(w)
        if i is None:
            continue
        for j, c in enumerate(tf):
            f = c.get(w, 0)
            if f:
                best[j] += i * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (dl[j] / avgdl)))
    return [j for j, _ in sorted(best.items(), key=lambda x: -x[1])[:k]]


ids = [b.m_id or f"noid{i}" for i, b in enumerate(blocks)]
disp_list = [res[b.m_id].display for b in blocks]
norm_list = [res[b.m_id].norm for b in blocks]
# سه ایندکس برای مقایسۀ منصفانه:
#   raw   : هیچ کاری (فقط lower)               → همان که اگر نرمال‌سازی نکنیم می‌ماند
#   half  : فقط نشانه‌زدایی + lower            → حدِ معمولِ «soft normalize»
#   norm  : نسخۀ کامل text_norm (۲۹گانه+بی‌اعراب+ارقام+نیم‌فاصله)
raw_list = [t.lower() for t in disp_list]
half_list = [strip_punct(t).lower() for t in disp_list]
tf_d, idf_d = build_index(raw_list)
tf_h, idf_h = build_index(half_list)
tf_n, idf_n = build_index(norm_list)
dl_d = [sum(c.values()) for c in tf_d]
dl_h = [sum(c.values()) for c in tf_h]
dl_n = [sum(c.values()) for c in tf_n]
avg_d = sum(dl_d) / len(dl_d)
avg_h = sum(dl_h) / len(dl_h)
avg_n = sum(dl_n) / len(dl_n)


def corrupt_fa(t: str) -> str:
    """آلودگی‌هایی که کاربرِ واقعی تولید می‌کند (برعکسِ قواعد نرمال‌سازی)."""
    t = t.replace("ک", "ك").replace("ی", "ي")
    t = re.sub(r"(\S)\u200c(ی)", r"\1 ي", t)          # نیم‌فاصله → «می » جدا
    t = re.sub(r"می\u200c", "می ", t)
    return t


# کوئری‌های لنگر‌دار: اصطلاحِ متمایزِ یک بلوک ← بلوکِ خودش باید برگردد
ANCHORS = [
    ("لباس احرام", "لباس احرام"),
    ("لباس  احرام  كذاري", "لباس احرام"),
    ("گسل احرام", "غسل احرام"),
    ("حج بذلى كفايت مى كند", "کفایت حج بذلی از حجةالإسلام"),
    ("وقف در عرفات", "وقف"),
    ("رمی جمرات", "رمی"),
    ("حائض و طواف", "حائض"),
    ("شك در عدد طواف", "شک"),
    ("نیابت در حج", "نیابت"),
    ("کفاره روزه", "کفّاره"),
    ("محصور شدن", "محصور"),
    ("مستطیع با ارث", "استطاعت با ارث"),
    ("بیتوته در مشعر", "بیتوته"),
    ("حلق یا تقصیر", "حلق"),
    ("میراث/ارث برای حج", "استطاعت با ارث"),
]

hit_d = hit_h = hit_n = 0
gains: list[tuple[str, str, list[str], list[str]]] = []
regressions: list[tuple[str, str]] = []
rows: list[str] = []
for raw_q, label in ANCHORS:
    lab = tokenize(normalize_block(label).norm)[:2]
    want = {ids[i] for i in range(len(blocks)) if lab and all(w in norm_list[i] for w in lab)}
    q_norm = normalize_block(corrupt_fa(raw_q)).norm
    rd = [ids[j] for j in search(corrupt_fa(raw_q), tf_d, idf_d, dl_d, avg_d)]
    rh = [ids[j] for j in search(corrupt_fa(raw_q), tf_h, idf_h, dl_h, avg_h)]
    rn = [ids[j] for j in search(q_norm, tf_n, idf_n, dl_n, avg_n)]
    got_d, got_h, got_n = bool(want & set(rd)), bool(want & set(rh)), bool(want & set(rn))
    hit_d += got_d
    hit_h += got_h
    hit_n += got_n
    rows.append(f"    {label:<26} candidates={len(want):<4} "
                f"خام={'Hit' if got_d else 'Miss'}   "
                f"نشانه‌زدا={'Hit' if got_h else 'Miss'}   norm={'Hit' if got_n else 'Miss'}")
    if got_n and not got_d:
        gains.append((raw_q, label, rd, rn))
    if got_d and not got_n:
        regressions.append((raw_q, label))

n_q = len(ANCHORS)
say(f"  واژگان ایندکس: خام={len(idf_d):,}   نشانه‌زدا={len(idf_h):,}   text_norm={len(idf_n):,} توکن")
say(f"    ← نرمال‌سازیِ کامل {1 - len(idf_n)/len(idf_d):.1%} از واژگان را یکی می‌کند"
    f" (نشانه‌زدایی به‌تنهایی فقط {1 - len(idf_h)/len(idf_d):.1%})")
say(f"  hit@5 → خام={hit_d}/{n_q}   نشانه‌زدا={hit_h}/{n_q}   text_norm={hit_n}/{n_q}")
say("  جزئیات هر کوئری (کوئری آلوده با ك/ي عربی + «می » جدا + نیم‌فاصله‌شکن):")
say("    (candidates = تعداد بلوک‌هایی که در corpus واژۀ لنگر را دارند؛ Hit یعنی")
say("     یکی از همان‌ها داخل top-5 آمده باشد)")
rows.extend([
    f"  فقط norm: {len(gains)}   فقط خام: {len(regressions)}",
])
for q, lbl, rd, rn in gains:
    rows.append(f"  · سودِ مستقیم: query={q!r} → انتظار {lbl!r}")
    rows.append(f"      خام  top5: {rd}")
    rows.append(f"      norm top5: {rn}")
if regressions:
    rows.append("  · کوئری‌هایی که ایندکسِ خام بهتر داد (باید بررسی شود):")
    rows.extend(f"      {q!r} ({lbl})" for q, lbl in regressions)
say("\n".join(rows))

say()
say("=" * 78)
say("D) شمارشِ واقعی هر قاعده روی کل corpus (چقدر «آلودگی» واقعاً هست)")
say("=" * 78)
alltext = "".join(b.display_text for b in blocks)
rules = {
    "اعراب (حرکت/تشدید/مدّ)": len(re.findall(r"[\u064b-\u0652\u0670]", alltext)),
    "ك عربی → ک": len(re.findall("\u0643", alltext)),
    "ي عربی → ی": len(re.findall("\u064a", alltext)),
    "ى → ی": len(re.findall("\u0649", alltext)),
    "ة → ه": len(re.findall("\u0629", alltext)),
    "أ إ آ ٱ → ا": len(re.findall("[\u0622\u0623\u0625\u0671]", alltext)),
    "«می» چسبان (نیم‌فاصله)": len(MI_PREFIX_RE.findall(alltext)),
    "«می » جدا": len(re.findall(r"(?:ن)?می (?=[\u062a-\u06cc])", alltext)),
    "گیومۀ لاتین \"": alltext.count('"'),
    "الگوی «\" \"» (جداکنندۀ نقل‌قول)": len(re.findall(r'"\s+"', alltext)),
    "بلوک با تعداد \" فرد": sum(1 for b in blocks if b.display_text.count('"') % 2 == 1),
    "نقطۀ لاتین چسبیده به حرف فارسی": len(re.findall(r"[\u0621-\u06bb]\.", alltext)),
    "واژۀ چسبیده با /": len(re.findall(r"\S+/\S+", alltext)),
    "القاب داخل پرانتز": len(HONORIFIC_RE.findall(alltext)),
    "ارقام فارسی": len(re.findall("[\u06f0-\u06f9]", alltext)),
    "ارقام عربی-هندی": len(re.findall("[\u0660-\u0669]", alltext)),
    "ارقام لاتین": len(re.findall(r"[0-9]", alltext)),
    "tatweel": alltext.count("\u0640"),
    "مارک جهت/BOM": len(re.findall("[\u200e\u200f\ufeff]", alltext)),
    "NBSP": alltext.count("\u00a0"),
}
for name, n in rules.items():
    say(f"  {name:<42}: {n:,}")
say("  ⚠ ارقام: تقریباً همه‌چیز از قبل لاتین است (۴ رقم فارسی، صفر رقم عربی) ⇒")
say("    unify_digits روی این فایل عملاً no-op است؛ ولی برای پرسشِ کاربر لازم است.")

say()
say("=" * 78)
say("E) تیترها (۱٬۳۰۸ تیتر) — همان قواعد روی @T")
say("=" * 78)
import xml.etree.ElementTree as ET                                        # noqa: E402

raw_titles = [el.get("T", "") for el in ET.parse(ROOT / "Manasek Haj.xml").getroot().iter()
              if el.tag in ("S", "SS") and el.get("T") is not None]
titles = raw_titles + [b.title for b in blocks]
tb = sum(1 for t in titles if t != t.strip())
tz = sum(1 for t in titles if t.endswith("\u200c"))
td = sum(1 for t in titles if re.search(r"\s{2,}", t))
tac = sum(1 for t in titles if re.search(r"[\u064b-\u0652]", t))
tord = sum(1 for t in titles if re.match(r"^(?:فصل\s+)?(?:[0-9۰-۹]+|[اولدسچپشهنایکسی][^ ]*)\s*[).:،]", t.strip()))
say(f"  فاصلۀ اضافی ابتدا/آخر: {tb}   نیم‌فاصلۀ یتیم انتهایی: {tz}   فاصلۀ چندتایی: {td}")
say(f"  دارای اعراب: {tac}   دارای شمارۀ دستی: {tord}")
from manasek_rag.normalize import normalize_title    # noqa: E402
sample = ["3. لبّیک گفتن\u200c", "فصل دوم: نیابت در عمره و حج", "1. نیت", "مسائل کلّی"]
for s in sample:
    c, o = normalize_title(s)
    say(f"    {s!r:55} → title={c!r} ordinal={o}")

OUT.write_text("\n".join(L), encoding="utf-8")
print(f"written: {OUT.relative_to(ROOT)}  lines={len(L)}")
