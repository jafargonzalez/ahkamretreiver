# -*- coding: utf-8 -*-
"""نمونۀ «پیش / پس از هر تبدیل» برای بازبینی انسانیِ نرمال‌سازی.

خروجی: data/reports/normalize_samples.txt  (UTF-8 — به‌خاطر کنسولِ غیرUTF-8)
stdout: فقط شمارش‌های ASCII.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dataclasses import replace as dc_replace  # noqa: E402
from manasek_rag.extract import extract_blocks                      # noqa: E402
from manasek_rag.normalize import (                                  # noqa: E402
    DEFAULT_CONFIG,
    HONORIFIC_RE,
    MI_PREFIX_RE,
    NormalizeConfig,
    apply_glyph_folds,
    apply_zwnj,
    detect_template,
    fold_hamza,
    fold_ka,
    fold_taa_marbuta,
    fold_ya,
    inspect_quotes,
    normalize_block,
    strip_diacritics,
    strip_punct,
    structural_clean,
    unify_digits,
)

OUT = ROOT / "data" / "reports" / "normalize_samples.txt"
MAXC = 460  # سقف نمایش هر متن در گزارش

blocks = extract_blocks(ROOT / "Manasek Haj.xml")
by_id = {b.m_id: b for b in blocks}


def show(t: str) -> str:
    t = t.replace("\n", " ⏎ ")
    return t if len(t) <= MAXC else t[:MAXC] + f" …(+{len(t) - MAXC})"


# ------------------------------------------------- انتخاب نمونۀ هدفمند ----
def first(pred) -> int | None:
    for i, b in enumerate(blocks):
        if pred(b):
            return i
    return None


samples: list[tuple[str, int]] = []
seen: set[int] = set()


def pick(tag: str, idx: int | None) -> None:
    if idx is not None and idx not in seen:
        seen.add(idx)
        samples.append((tag, idx))


pick("عربی/دعا + اعراب", first(lambda b: b.ar_texts and len("".join(b.ar_texts)) > 60))
pick("عربیِ پُر (>60٪ فارسی کم)", first(lambda b: b.ar_texts and len("".join(b.ar_texts)) > 0.6 * max(1, len(b.display_text))))
pick("گيومۀ ASCII نامتوازن", first(lambda b: b.display_text.count('"') % 2 == 1 and '"' in b.display_text))
pick("القاب داخل پرانتز", first(lambda b: HONORIFIC_RE.search(b.display_text)))
pick("بلوک مشروط (اگر/هرگاه)", first(lambda b: b.display_text.startswith("اگر") and len(b.display_text) > 200))
pick("می چسبان + می جدا + نیم‌فاصله", first(
    lambda b: "می\u200c" in b.display_text and " می " in b.display_text and "‌" in b.display_text))
pick("ارقام فارسی/عربی", first(lambda b: any(c in "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩" for c in b.display_text)))
pick("کاف/یای عربی + ة", first(lambda b: any(c in b.display_text for c in "كىة")))
pick("همزۀ فارسی (آن/آب/مسأله)", first(lambda b: any(w in b.display_text for w in ("مسأله", "أآن", "آن", "آب")) and "ة" not in b.display_text))
pick("چندخطی/فهرست", first(lambda b: len(b.lines) > 3))
pick("بلوک بدون ID (synthetic id)", first(lambda b: not b.has_id))
pick("بلوکِ بلند (>1500 حرف)", first(lambda b: len(b.display_text) > 1500))
pick("بلوکِ کوتاه (<90 حرف)", first(lambda b: len(b.display_text) < 90))

L: list[str] = []
add = L.append
add("=" * 78)
add("نمونۀ «پیش / پس از هر تبدیل» — نرمال‌سازی سه‌نسخه‌ای")
add(f"config = {DEFAULT_CONFIG.version}")
add(f"blocks = {len(blocks)}   samples = {len(samples)}")
add("هر تبدیل روی کپیِ نسخۀ display اعمال می‌شود؛ خودِ display تغییر نمی‌کند.")
add("=" * 78)

# ================================================ بخش ۱: گردش هر نمونه ====
for tag, idx in samples:
    b = blocks[idx]
    raw = b.display_text
    trace: list[tuple[str, str]] = []
    r = normalize_block(raw, " ".join(b.ar_texts) if b.ar_texts else None, trace=trace)

    add("")
    add("#" * 78)
    add(f"[{tag}]  m_id={b.m_id}  issue_no={b.m_id if b.has_id else None}  "
        f"has_id={b.has_id}  chars={len(raw)}→{len(r.display)}")
    add(f"path: {' ← '.join(b.path)}")
    add(f"title: {show(b.title)}")
    if b.refs:
        add("refs: " + ", ".join(f"{x.kind}→{x.target or x.surface}" for x in b.refs))
    if r.quote_flags:
        add(f"quote_flags: {r.quote_flags}   ← هیچ گیومه‌ای حذف نشد، فقط پرچم خورد")
    if r.template_id:
        add(f"template_id (پیشنهادی): {r.template_id}")

    add("")
    add("--- ۰۰) خروجی استخراج، پیش از نرمال‌سازی (raw) ---")
    add(show(raw))
    for label, text in trace:
        if not label.startswith(("00", "01")):
            add(f"--- {label} ---")
            add(show(text))
    add("--- ۰۷) text_display (نهایی: اعراب/گیومه/نیم‌فاصله/القاب حفظ) ---")
    add(show(r.display))
    add("--- ۰۸) text_embed (امبدینگ) ---")
    add(show(r.embed))
    add("--- ۰۹) text_norm (BM25 / واژگانی) ---")
    add(show(r.norm))
    if r.ar_display:
        add("--- ۱۰) arabic: دست‌نخورده (فقط ساختاری) ---")
        add(show(r.ar_display))
        add("     ar_display == ar_embed ? " + str(r.ar_display == r.ar_embed))
    changed = "تغییر کرد" if r.display != raw else "بدون تغییر"
    add(f"خلاصه: display نسبت به raw → {changed}; "
        f"embed {len(r.embed)} chars; norm {len(r.norm)} chars")

# ============================================ بخش ۲: اثر هر تبدیل به‌تنهایی --
add("")
add("=" * 78)
add("بخش ۲) اثر هر تبدیل به‌تنهایی روی کل corpus (تعداد بلوکی که متنش عوض می‌شود)")
add("=" * 78)

displays = [structural_clean(b.display_text) for b in blocks]
ar_all = ["".join(b.ar_texts) for b in blocks if b.ar_texts]


def impact(fn, name: str, note: str = "") -> None:
    hits = 0
    ex: list[str] = []
    for b, d in zip(blocks, displays):
        out = fn(d)
        if out != d:
            hits += 1
            if len(ex) < 2:
                for i, (c1, c2) in enumerate(zip(d, out)):
                    if c1 != c2:
                        lo, hi = max(0, i - 16), i + 18
                        ex.append(f"{b.m_id}: …{d[lo:hi]}…  →  …{out[lo:hi]}…")
                        break
    add(f"{name:<34} blocks_changed={hits:>5}/{len(blocks)}  {note}")
    for e in ex:
        add("        " + e)


impact(fold_ka, "fold_ka  ك→ک")
impact(fold_ya, "fold_ya  ي/ى→ی")
impact(fold_taa_marbuta, "fold_taa_marbuta  ة→ه")
impact(fold_hamza, "fold_hamza  أ/إ/آ/ٱ→ا")
impact(strip_diacritics, "strip_diacritics", "(اعراب)")
impact(unify_digits, "unify_digits  ۱۲۳→123")
impact(lambda t: HONORIFIC_RE.sub(" ", t), "drop_honorifics")
impact(lambda t: MI_PREFIX_RE.sub(lambda m: ("نمی " if m.group(0).startswith("ن") else "می "), t),
       "mi_prefix_unify")
impact(strip_punct, "strip_punctuation")
for mode in ("space", "strip", "normalize"):
    impact(lambda t, m=mode: apply_zwnj(t, m), f"apply_zwnj(mode={mode})", "(پیش‌فرض: keep)")

add("")
add("--- اثر بر متن عربی: هیچ‌کدام اعمال نمی‌شود ---")
add(f"arabic blocks={len(ar_all)}  diacritics={sum(strip_diacritics(a) != a for a in ar_all)} "
    f"of {len(ar_all)} blocks carry i'rab → همه بدون تغییر می‌مانند")
add(f"arabic blocks that WOULD change if folds applied: "
    f"{sum(apply_glyph_folds(a) != a for a in ar_all)}  ← به‌همین‌دلیل folds روی عربی اجرا نمی‌شود")

# ==================================== بخش ۳: مقایسۀ ویژۀ‌های پیکربندی ====
add("")
add("=" * 78)
# نمونۀ ثابتِ بخش ۳ باید فارسیِ پُر‌ویژگی باشد (نیم‌فاصله + قابل + رقم)، نه عربی
_v_idx = first(lambda b: b.has_id and "\u200c" in b.display_text and HONORIFIC_RE.search(b.display_text)
               and any(c in b.display_text for c in "0123456789۰۱۲۳۴۵۶۷۸۹")) or samples[0][1]
add("بخش ۳) ویژۀ‌های پیکربندی — اثر روی نمونۀ ثابتِ فارسی (m_id=" + str(blocks[_v_idx].m_id) + ")")
add("=" * 78)
base = blocks[_v_idx]
variants = {
    "DEFAULT": DEFAULT_CONFIG,
    "zwnj=space": dc_replace(DEFAULT_CONFIG, zwnj="space"),
    "zwnj=strip": dc_replace(DEFAULT_CONFIG, zwnj="strip"),
    "zwnj=normalize": dc_replace(DEFAULT_CONFIG, zwnj="normalize"),
    "fold_taa_marbuta=False": dc_replace(DEFAULT_CONFIG, fold_taa_marbuta=False),
    "fold_hamza=False": dc_replace(DEFAULT_CONFIG, fold_hamza=False),
    "drop_honorifics=False": dc_replace(DEFAULT_CONFIG, drop_honorifics=False),
    "strip_diacritics=False": dc_replace(DEFAULT_CONFIG, strip_diacritics=False),
    "NFKC (رد شده)": dc_replace(DEFAULT_CONFIG, unicode_form="NFKC"),
    "drop_unbalanced_quotes=True": dc_replace(DEFAULT_CONFIG, drop_unbalanced_quotes=True),
}
base_cfgs = {}
for name, cfg in variants.items():
    rr = normalize_block(base.display_text, " ".join(base.ar_texts) or None, cfg)
    base_cfgs[name] = rr
    add("")
    add(f"--- {name}   [{cfg.version}] ---")
    add(f"display: {show(rr.display)}")
    add(f"embed  : {show(rr.embed)}")
    add(f"norm   : {show(rr.norm)}")
    if name != "DEFAULT":
        d = base_cfgs["DEFAULT"]
        for slot in ("display", "embed", "norm"):
            a, bb = getattr(d, slot), getattr(rr, slot)
            if a != bb:
                i = next((k for k in range(min(len(a), len(bb))) if a[k] != bb[k]), min(len(a), len(bb)))
                lo, hi = max(0, i - 22), i + 26
                add(f"   Δ نسبت به DEFAULT در {slot}:")
                add(f"        DEFAULT : …{a[lo:hi]}…")
                add(f"        این حالت : …{bb[lo:hi]}…")

# ==================================== بخش ۴: ریسک‌های قابل‌توجه ============
add("")
add("=" * 78)
add("بخش ۴) ریسک‌هایی که با تصمیم شما تنظیم می‌شود")
add("=" * 78)

# 4-1: ة→ه روی کلمات عربیِ داخل متن فارسی
tm = Counter()
for d in displays:
    for w in d.split():
        if "ة" in w:
            tm[w.strip("،.()«»\"'")] += 1
add(f"4-1) «ة» در {sum(tm.values())} واقيه، {len(tm)} شکل منحصربه‌فرد. "
    "بیشترشان عربیِ قابل‌استناد است → پیشنهاد: fold_taa_marbuta=False در embed")
for w, c in tm.most_common(12):
    add(f"        {c:>3}×  {w}  →  {fold_taa_marbuta(w)}")

# 4-2: hamza در واژۀ عربی داخل نقل
hz = Counter()
for d in displays:
    for w in d.split():
        if any(c in w for c in "أإآٱ"):
            hz[w.strip("،.()«»\"'")] += 1
add(f"4-2) همزۀ عربی در {sum(hz.values())} واقيه، {len(hz)} شکل. نمونه:")
for w, c in hz.most_common(12):
    add(f"        {c:>3}×  {w}  →  {fold_hamza(w)}")

# 4-3: گیومه‌های نامتوازن — نمونه‌های واقعی، بدون حذف
add("4-3) گیومۀ ASCII نامتوازن — نمونه‌ها (هنوز چیزی حذف نشده):")
n_un = 0
for b, d in zip(blocks, displays):
    flags, need = inspect_quotes(d)
    if need:
        n_un += 1
        if n_un <= 6:
            add(f"        m_id={b.m_id} {flags}: {show(d)}")
add(f"        جمع بلوک‌های نامتوازن = {n_un}")

# 4-4: اعرابِ داخل واژۀ فارسی (نه عربی) — حذف بی‌خطر یا نه؟
mixed = []
for b, d in zip(blocks, displays):
    for w in d.split():
        if strip_diacritics(w) != w and any(c in w for c in "پچژگی"):
            mixed.append((b.m_id, w))
            break
add(f"4-4) واژۀ فارسیِ دارای اعراب: {len(mixed)} بلوک. نمونه‌ها (اعرابِ فارسی = تکیه‌گذاری دستی):")
for mid, w in mixed[:10]:
    add(f"        m_id={mid}: {w}  →  {strip_diacritics(w)}")

# 4-5: القاب — آیا حذفشان معنای حکم را کم می‌کند؟
hon_ex = []
for b, d in zip(blocks, displays):
    m = HONORIFIC_RE.search(d)
    if m:
        i = d.index(m.group(0))
        hon_ex.append((b.m_id, d[max(0, i - 40): i + len(m.group(0)) + 25]))
add(f"4-5)القاب داخل پرانتز در {len(hon_ex)} بلوک (در display می‌ماند، از embed/norm حذف):")
for mid, ctx in hon_ex[:8]:
    add(f"        m_id={mid}: …{ctx}…")

# 4-6: آیا هیچ تبدیلِ جست‌وجویی تعداد ارجاعات/شماره‌ها را عوض می‌کند؟
add("4-6) امنیت ساختار شرط/حکم و ارجاعات:")
bad_ref = 0
bad_cond = 0
for b, d in zip(blocks, displays):
    rr = normalize_block(b.display_text, None)
    if len(rr.norm.replace(" ", "")) > len(rr.display.replace(" ", "")):
        bad_ref += 1
    if d.count("اگر") != strip_diacritics(apply_glyph_folds(d)).count("اگر"):
        bad_cond += 1
add(f"        norm بلندتر از display (باید صفر باشد) = {bad_ref}")
add(f"        تعداد «اگر» با تبدیلهای جست‌وجویی عوض شده (باید صفر باشد) = {bad_cond}")
nospace = sum(1 for b in blocks if normalize_block(b.display_text).display != structural_clean(b.display_text))
add(f"        بلوک‌هایی که display‌شان چیزی جز پاک‌سازی ساختاری می‌بیند (باید صفر باشد) = {nospace}")

OUT.write_text("\n".join(L), encoding="utf-8")
print(f"samples={len(samples)} lines={len(L)} chars={OUT.stat().st_size} -> {OUT.relative_to(ROOT)}")
