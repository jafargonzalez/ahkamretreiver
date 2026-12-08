# -*- coding: utf-8 -*-
"""
عیوب/ناهمواری‌های متنی که باید قبل از امبدینگ نرمال‌سازی شوند + کیفیت ساختار ID/شماره‌گذاری.
خروجی: data/normalize_report.txt
"""
from __future__ import annotations
import json, re, sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "normalize_report.txt"
L: list[str] = []
def p(s=""): L.append(s)

raw = (ROOT / "Manasek Haj.xml").read_text(encoding="utf-8", errors="replace")

p("=" * 78)
p("A) کاراکترها و نگاشت‌های نامناسب برای توکنایزر/امبدل")
p("=" * 78)
chars = Counter(raw)
def cp(c): return f"U+{ord(c):04X}"
interesting = {
 "\u200c": "ZWNJ (نیم‌فاصله)",
 "\u00a0": "NBSP فاصله نشکن",
 "\u200e": "LRM مارک جهت",
 "\u200f": "RLM مارک جهت",
 "\ufeff": "BOM/ZWNBSP",
 "\u202a": "LRE", "\u202c": "PDF",
 "\u2013": "En dash", "\u2014": "Em dash", "\u2012": "-figure dash",
 "\u2018": "کوتاه چپ", "\u2019": "کوتاه راست/apostrophe",
 "\u201c": "دو‌تا چپ", "\u201d": "دو‌تا راست",
 '"':  "Quote مستقیم ASCII",
 "'":  "Apostrophe ASCII",
 "\u060C": "ویرگول فارسی ،",
 ",":   "کاما لاتین",
 ";":   "سمیکالن لاتین",
 "\u061B": "؛ فارسی",
 "\u061F": "؟ فارسی",
 "?":   "سؤال لاتین",
 "!":   "تاضیف لاتین",
 "\u066B": "جداکننده هزارگان عربی",
 "\u066C": "اعشار عربی",
 ".":   "نقطه لاتین",
 "\u06D4": "وقف فارسی ۚ",
 "\u066A": "هزارگان فارسی",
 "\u06F0": "۰ فارسی", "\u0660": "۰ عربی",
 "\u0661": "١ عربی", "\u06F1": "۱ فارسی",
 "\u0643": "کاف عربی", "\u06A9": "کاف فارسی",
 "\u064A": "یای عربی", "\u06CC": "یای فارسی",
 "\u0640": "تطویل (tatweel)",
 "\u064B": "تنضین", "\u064E": "فتحۀ", "\u0652": "سکون",
 "\u0651": "تشدید", "\u0670": "اِشاره",
 "\t": "TAB",
 "\r": "CR",
 "\n": "LF",
 " ": "SPACE",
}
for c, name in interesting.items():
    n = chars.get(c, 0)
    p(f"  {cp(c):>8} {name:28s}: {n:>7,}")
p(f"  کاراکترهای کنترلی دیگر: {[(cp(c), n) for c, n in chars.items() if ord(c) < 32 and c not in ' \t\n\r']}")
p(f"  مجموعه کامل کاراکترها: {len(chars)}")

p("")
p("  چندگانه‌های فاصله/خط:"
  f" '  '(۲ فاصله)={raw.count('  '):,}  '   '={raw.count('   '):,}  '\\n  '(سطر با تورفتگی)={len(re.findall(chr(10)+r'  +', raw)):,}"
  f"  '\\n\\n'(خط خالی)={raw.count(chr(10)*2):,}")

p("")
p("=" * 78)
p("B) ناهمگونی‌های رایج در متن فارسی-عربی این کتاب")
p("=" * 78)
pats = {
 "نقطه لاتین به‌جای فارسی (پایان جمله)": re.compile(r"[\u0600-\u06FF]\.(?=\s|$)"),
 "کامای لاتین داخل متن فارسی": re.compile(r"[\u0600-\u06FF]\s*,"),
 "کاف عربی": re.compile(r"[\u0643]"),
 "یای عربی": re.compile(r"[\u064A]"),
 "ارقام عربی-هندی": re.compile(r"[\u0660-\u0669]"),
 "ارقام فارسی": re.compile(r"[\u06F0-\u06F9]"),
 "ارقام لاتین": re.compile(r"[0-9]"),
 "نیم‌فاصله": re.compile(r"\u200c"),
 "فاصله معمولی داخل واژه که احتمالاً باید نیم‌فاصله باشد (می‌ / به- / که-)": re.compile(r"\b(می|به|که|با|نمی)\s+[\u0600-\u06FF]"),
 "خط تیره لاتین -": re.compile(r"-"),
 "خط تیره فارسی –": re.compile(r"\u2013"),
 "_PERFIX_ سطرشماره/پاورقی به‌صورت متن": re.compile(r"\[[0-9]{1,3}\]"),
 " نقل‌قول با گیومه لاتین \"": re.compile(r'"'),
 "گیومه فارسی «»": re.compile(r"[«»]"),
 "گیومه "".:": re.compile(r"[\u201c\u201d\u201e\u201f]"),
 "پرانتز لاتین ( )": re.compile(r"[()]"),
 "شرح داخل (علیه‌السلام) و اقربا": re.compile(r"[(（][^)）]{0,40}(السلام|رحمه|مدّ ظلّه|عج|صلّی)[^)）]{0,20}[)）]"),
 "علامت سطرشکن/صفحه (شماره صفحه به شکل 123:)": re.compile(r"[\u0600-\u06FF]\s[0-9]{1,4}\s*:"),
 "شروع سطر با شمارۀ فارسی/لاتین فهرست": re.compile(r"(?m)^\s*[0-9۰-۹]+\s*[).،]"),
 "حروف «أ إ آ» در برابر «ا»": re.compile(r"[أإآٱ]"),
 "«ة» در برابر «ه»": re.compile(r"ة"),
 "«ى» در برابر «ی»": re.compile(r"ى"),
 "تطویل": re.compile(r"\u0640"),
 "اعراب‌گذاری (حرکت)": re.compile(r"[\u064B-\u0652\u0670]"),
 "اِشارة (اِ)": re.compile(r"\u06B5|اِ"),
 "واژه چسبیده با /": re.compile(r"/"),
 "تکرار بی‌روية یک کلمه (مثل «و و»)": re.compile(r"\b(و|به|از|در|که)\s+\1\b"),
}
for name, rgx in pats.items():
    ms = rgx.findall(raw)
    p(f"  {name:62s}: {len(ms):>6,}")

p("")
p("=" * 78)
p("C) ساختار شناسه‌ها و شماره‌گذاری «مسئله»")
p("=" * 78)
tree = ET.parse(ROOT / "Manasek Haj.xml")
book = tree.getroot()
Ms = list(book.iter("M"))
ids = [int(m.get("ID")) for m in Ms if m.get("ID")]
p(f"  تعداد M               : {len(Ms)}")
p(f"  دارای ID              : {len(ids)}   (بدون ID: {len(Ms)-len(ids)})")
p(f"  محدوده ID             : {min(ids)} .. {max(ids)}   یکتا: {len(set(ids))}")
missing = sorted(set(range(min(ids), max(ids) + 1)) - set(ids))
p(f"  ID جاافتاده           : {len(missing)} {missing[:40]}")
# sequential in document order?
order_ok = all(b > a for a, b in zip(ids, ids[1:]))
p(f"  IDها به ترتیب سند صعودی؟ : {order_ok}")
bad = [(a, b) for a, b in zip(ids, ids[1:]) if b <= a]
p(f"  نقض ترتیب            : {len(bad)} {bad[:10]}")

# how often does the text itself say «مسأله N» and does it match ID?
mismatch, refs = 0, 0
for m in Ms:
    txt = "".join(m.itertext())
    for mm in re.finditer(r"مسأ?لۀ?\s*([0-9۰-۹]+)", txt):
        refs += 1
p(f"  ارجاع متنی «مسئله N» در بدنه: {refs}")
mlink = [(e.get("ID"), "".join(e.itertext())) for e in book.iter("MLnk")]
p(f"  تعداد MLnk           : {len(mlink)}   نمونه: {mlink[:6]}")
p(f"  آیا همه IDهای MLnk وجود دارند؟ : {all(i in set(map(str,ids)) for i,_ in mlink if i)}")
missing_targets = sorted({i for i,_ in mlink if i and i not in set(map(str,ids))})
p(f"  مقصد‌های گم‌شده      : {missing_targets}")

p("")
p("=" * 78)
p("D) تیترها: پیشوند/آلودگی و عمق")
p("=" * 78)
heads = [(e.tag, (e.get("T") or "")) for e in book.iter() if e.get("T") is not None]
p(f"  تعداد تیتر           : {len(heads)}  (S={sum(1 for t,_ in heads if t=='S')}, SS={sum(1 for t,_ in heads if t=='SS')})")
lead_ws = [h for _, h in heads if h != h.strip()]
p(f"  تیتر با فاصله اضافی اول/آخر : {len(lead_ws)}")
pref = [h.strip() for _, h in heads if re.match(r"^\s*([0-9۰-۹]+[).،]|الف\)|[ا-ی]\)|فصل|بخش|مبحث|گفتار)", h)]
p(f"  تیتر با پیشوند شماره/فصل   : {len(pref)}  نمونه: {pref[:8]}")
with_arb_head = [h.strip() for _, h in heads if re.search(r"[\u064B-\u0652]", h)]
p(f"  تیتر دارای اعراب‌گذاری      : {len(with_arb_head)} نمونه: {with_arb_head[:6]}")
with_mark = [h.strip() for _, h in heads if re.search(r"[/\\|:؛,]", h)]
p(f"  تیتر دارای : یا ؛ یا /      : {len(with_mark)} نمونه: {with_mark[:8]}")
dupe = [k for k, c in Counter(h.strip() for _, h in heads).items() if c > 1]
p(f"  تیتر تکراری (بدون مسیر)     : {len(dupe)} نمونه: {dupe[:15]}")
p(f"  بلندترین تیترها: {sorted({h.strip() for _,h in heads}, key=len, reverse=True)[:6]}")

p("")
p("=" * 78)
p("E) الگوی «محتوای تیتروار کوتاه» — خطر چانک‌های بی‌ زمینه")
p("=" * 78)
def txt_of(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()
short = []
for ss in book.iter("SS"):
    ms = ss.findall("M")
    n = sum(len(txt_of(m)) for m in ms)
    if n < 120:
        short.append(((ss.get("T") or "").strip(), n, txt_of(ms[0]) if ms else ""))
p(f"  SS با متن کمتر از ۱۲۰ کاراکتر: {len(short)} / {len(list(book.iter('SS')))}")
for t, n, b in short[:12]:
    p(f"    [{n:>3}] {t}  ⟶  {b}")

p("")
p("=" * 78)
p("F) آیات/ادعیه (Arb): نسبت به ترجمه")
p("=" * 78)
arbs = [txt_of(a) for a in book.iter("Arb")]
p(f"  تعداد Arb: {len(arbs)}   مجموع حروف: {sum(len(a) for a in arbs):,}  میانگین: {sum(len(a) for a in arbs)//max(1,len(arbs))}")
p("  نمونه‌ها:")
for a in arbs[:5]:
    p("    ◆ " + a[:170])
# blocks where Arb is essentially the whole content
only_arb = 0
for m in Ms:
    body = txt_of(m)
    ab = "".join(txt_of(a) for a in m.iter("Arb"))
    if ab and len(ab) >= max(20, 0.6 * len(body)):
        only_arb += 1
p(f"  بلوک‌هایی که ≥۶۰٪ محتوایشان عربی است: {only_arb}")

p("")
p("=" * 78)
p("G) برآورد توکن با توکنایزرهای واقعی (اگر نصب باشند)")
p("=" * 78)
texts = [txt_of(m) for m in Ms]
try:
    import tiktoken
    for enc_name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(enc_name)
        toks = [len(enc.encode(t, disallowed_special=())) for t in texts]
        toks_s = sorted(toks)
        p(f"  {enc_name}: median={toks_s[len(toks)//2]}  p90={toks_s[int(.9*len(toks))]}  max={toks_s[-1]}  total={sum(toks):,}")
        # titles cost
        tt = sum(len(enc.encode(h, disallowed_special=())) for _, h in heads)
        p(f"     هزینه افزودن مسیر تیترها به هر چانک ≈ {tt/max(1,len(texts)):.1f} توکن/چانک (مجموع {tt:,})")
except Exception as e:
    p("  tiktoken در دسترس نیست/آفلاین: " + repr(e))

OUT.write_text("\n".join(L), encoding="utf-8")
print("written", OUT, len(L))
