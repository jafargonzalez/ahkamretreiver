# -*- coding: utf-8 -*-
"""تست self-check برای manasek_rag.normalize.

کنسول این سیستم UTF-8 نیست، پس نتیجه در data/reports/normalize_selftest.txt
نوشته می‌شود و فقط شمارۀ failها به stdout چاپ می‌شود (اعداد، بدون فارسی).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manasek_rag.normalize import (  # noqa: E402
    DEFAULT_CONFIG,
    NORMALIZE_VERSION,
    NormalizeConfig,
    normalize_block,
    normalize_query,
    normalize_query_variants,
    normalize_title,
    strip_diacritics,
    to_29_glyph,
    unify_digits,
)

OUT = ROOT / "data" / "reports" / "normalize_selftest.txt"

FA = (
    'اگر به قَصْد هفتّ دور مشغول طواف شده و از روی عِلْم و عَمْد، بدون عُذر، '
    'قبل از تمام شدن هفت دور طواف را رها کند، طوافش باطل است (علیه السلام).'
    '"کفّاره" آن یک گوسفند است. ۱۲۳٬۴۵ نمی‌تواند.'
)
AR = "وَأَتِمُّوا الْحَجَّ وَالْعُمْرَةَ لِلَّهِ"

checks: list[tuple[str, bool, object]] = []


def chk(name: str, ok: bool, evidence: object = "") -> None:
    checks.append((name, bool(ok), evidence))


# ---- عناوبن: فاصلۀ اضافی + شمارۀ دستی -------------------------------------
chk("title: strip stray + trailing ZWNJ", normalize_title("  لباس  احرام\u200c ") == ("لباس احرام", None),
    normalize_title("  لباس  احرام\u200c "))
chk("title: digit ordinal", normalize_title(" 1. لباس  احرام ") == ("لباس احرام", 1),
    normalize_title(" 1. لباس  احرام "))
chk("title: persian ordinal", normalize_title("چهارم: پوشیدن  لباس  احرام")[1] == 4,
    normalize_title("چهارم: پوشیدن  لباس  احرام"))
chk("title: فصل + ordinal", normalize_title("فصل دوم: احکام طواف") == ("احکام طواف", 2),
    normalize_title("فصل دوم: احکام طواف"))
chk("title: no false ordinal", normalize_title("وقت وقوف از ظهر تا غروب") == ("وقت وقوف از ظهر تا غروب", None),
    normalize_title("وقت وقوف از ظهر تا غروب"))

r = normalize_block(FA, AR)

# ---- نسخۀ display: هیچ تبدیل زیان‌باری نمی‌شود ----------------------------
chk("display keeps diacritics", any("\u064b" <= c <= "\u0652" for c in r.display))
chk("display keeps honorific", "علیه" in r.display)
chk("display keeps ZWNJ", "\u200c" in r.display)
chk("display keeps digits", "۱۲۳" in r.display)
chk("display idempotent", normalize_block(r.display, AR).display == r.display)

# ---- نسخۀ embed -----------------------------------------------------------
chk("embed drops diacritics", not any("\u064b" <= c <= "\u0652" for c in r.embed), r.embed)
chk("embed drops honorific", "السلام" not in r.embed)
chk("embed keeps words", "طواف" in r.embed and "باطل" in r.embed, r.embed)

# ---- نسخۀ norm ------------------------------------------------------------
chk("norm has no arabic-only glyphs", not any(c in r.norm for c in "كيءإآأ"), r.norm)
chk("norm latin digits", "123" in r.norm and not any("\u06f0" <= c <= "\u06f9" for c in r.norm), r.norm)
chk("norm no punctuation", not any(c in r.norm for c in ".،؛()\""), r.norm)
chk("norm mi-prefix unified", "نمي " not in r.norm and "نمی\u200c" not in r.norm, r.norm)
chk("norm idempotent", normalize_block(r.embed).norm == r.norm,
    [normalize_block(r.embed).norm, r.norm])

# ---- عربی: اعراب حفظ می‌شود (آیه باید عیناً قابل نقل باشد) ----------------
chk("ar_display keeps diacritics", strip_diacritics(r.ar_display) != r.ar_display, r.ar_display)
chk("ar_embed == ar_display (clean)", r.ar_embed == r.ar_display, r.ar_embed)
_ra = normalize_block("حکمِ فارسی.", "كَأَنَّ الْمَسْجِدَ زِيَارَةً")
chk("arabic NOT folded to 29-glyph",
    all(c in _ra.ar_display for c in "كياز") and "ة" in _ra.ar_display and "أ" in _ra.ar_display,
    _ra.ar_display)

# ---- متادیتای استخراجی ----------------------------------------------------
chk("honorifics captured", r.honorifics == ["(علیه السلام)"], r.honorifics)
chk("template kaffarah_animal", normalize_block("کفّارۀ یک روز روزه گرفتن یک گوسفند است.").template_id
    == "kaffarah_animal", normalize_block("کفّارۀ یک روز روزه گرفتن یک گوسفند است.").template_id)
chk("template none on ruling", r.template_id is None, r.template_id)

# ---- بی‌ضرربودن توابع روی متن واقعی --------------------------------------
chk("unify_digits fa+ar", unify_digits("۱۲۳") == "123" and unify_digits("١٢٣") == "123",
    [unify_digits("۱۲۳"), unify_digits("١٢٣")])
_fold_in = "كيات" + "\u0629\u0629\u0622\u0623\u0625\u0671"   # ك ي ا ت + ة ة آ أ إ ٱ
_fold_out = to_29_glyph(_fold_in)
chk("to_29_glyph folds all arabic-only glyphs",
    not any(c in _fold_out for c in "كي\u0629\u0622\u0623\u0625\u0671") and "ک" in _fold_out and "ی" in _fold_out,
    _fold_out)

# ---- کوئری: index و query باید از یک تابع بیایند --------------------------
_q = normalize_query("همه جا را با نیّت می رود")
chk("query: punct-free and lowercase-mirrored", _q == normalize_block("همه جا را با نیّت می رود.").norm,
    [_q, normalize_block("همه جا را با نیّت می رود.").norm])
_v = normalize_query_variants("همه جا")
chk("query variants: spaced form still finds zwnj-indexed term",
    any("\u200c" in x for x in _v) and "همه جا" in _v, _v)
_indexed = normalize_block("در همه‌جا پیچید.").norm
chk("query variants: at least one variant matches indexed text",
    any(v in _indexed or "همه\u200cجا" in _indexed for v in _v), [_indexed, _v])
chk("config.replace() builds a variant with new version",
    DEFAULT_CONFIG.replace(fold_taa_marbuta=False).version
    == DEFAULT_CONFIG.version[:-1] + "-fold_taa_marbuta)",
    [DEFAULT_CONFIG.version, DEFAULT_CONFIG.replace(fold_taa_marbuta=False).version])
chk("config.replace() actually changes embed",
    "\u0629" in normalize_block("حجةالإسلام", None, DEFAULT_CONFIG.replace(fold_taa_marbuta=False)).embed
    and "\u0629" not in normalize_block("حجةالإسلام").embed,
    normalize_block("حجةالإسلام", None, DEFAULT_CONFIG.replace(fold_taa_marbuta=False)).embed)
chk("drop_honorifics=False keeps honorific in embed",
    "صلی الله" in normalize_block("پیامبر(صلّی الله علیه و آله).", None,
                                  DEFAULT_CONFIG.replace(drop_honorifics=False)).embed,
    normalize_block("پیامبر(صلّی الله علیه و آله).", None,
                    DEFAULT_CONFIG.replace(drop_honorifics=False)).embed)
chk("zwnj=space opens ZWNJ in search copies only",
    "\u200c" not in normalize_block("می‌رود.", None, DEFAULT_CONFIG.replace(zwnj="space")).norm
    and "\u200c" in normalize_block("می‌رود.", None, DEFAULT_CONFIG.replace(zwnj="space")).display,
    normalize_block("می‌رود.", None, DEFAULT_CONFIG.replace(zwnj="space")).norm)
chk("NormalizeConfig default unchanged (frozen, no global mutation)",
    DEFAULT_CONFIG.zwnj == "keep" and DEFAULT_CONFIG.fold_taa_marbuta is True, DEFAULT_CONFIG.version)

# ---- پایایی روی کل corpus: normalize_block نباید روی هیچ بلوکی بترکد -----
crashes: list[str] = []
from manasek_rag.extract import extract_blocks  # noqa: E402

blocks = extract_blocks(ROOT / "Manasek Haj.xml")
for b in blocks:
    try:
        res = normalize_block(b.display_text, " ".join(b.ar_texts) if b.ar_texts else None)
        if res.display and not res.norm:
            crashes.append(f"{b.m_id}: empty norm")
    except Exception as exc:  # noqa: BLE001
        crashes.append(f"{b.m_id}: {type(exc).__name__}: {exc}")
chk(f"all {len(blocks)} blocks normalize without error", not crashes, crashes[:10])

# ------------------------------------------------------------------ report --
lines = [f"normalize self-test  (NORMALIZE_VERSION={NORMALIZE_VERSION})",
         f"blocks exercised: {len(blocks)}", ""]
fails = [n for n, ok, _ in checks if not ok]
for name, ok, ev in checks:
    lines.append(("PASS  " if ok else "FAIL  ") + name)
    if not ok and ev != "":
        lines.append(f"      evidence: {ev}")
lines += ["", f"total={len(checks)} passed={len(checks) - len(fails)} failed={len(fails)}"]

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"checks={len(checks)} failed={len(fails)} -> {OUT.relative_to(ROOT)}")
sys.exit(1 if fails else 0)
