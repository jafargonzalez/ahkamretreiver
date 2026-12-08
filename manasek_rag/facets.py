# -*- coding: utf-8 -*-
"""فیلدهای پیشنهادی (regex، آفلاین، قطعی-but-غیرتأییدشده).

اصلِ مرحلۀ ۱: هر چیزی که از regex می‌آید «پیشنهاد» است، نه واقعیت. پس هر
رشته در خروجی زیر `suggested` می‌نشیند، `validated: false` دارد و هر قاعده‌ای
که به نتیجه‌ای رسید که قابل اتکا نبود، نامش در `needs_review` ثبت می‌شود.

این ماژول هرگز متن را تغییر نمی‌دهد؛ فقط می‌خواند.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FACETS_VERSION = "f2"

# --------------------------------------------------------------- واژگان ----

# مناسک/موضوعات → کلیدواژه. ترتیب = اولویت؛ چندتا می‌تواند درست شود.
TOPIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("taharat", ("غسل", "وضو", "تیمم", "نجس", "مطهر", "جبان", "جنب", "آب مطلق")),
    ("ihram", ("احرام", "تلبس", "محرم", "میقات", "میقوت", "تلبّس")),
    ("tavaf", ("طواف", "شوط", "حطیم", "مقام ابراهیم", "ملتزم", "مُلتَزَم", "سعی صفا")),
    ("saee", ("سعی", "صفا و مروه", "صفا و مروہ", "مروه")),
    ("taqsir", ("تقصیر", "تقصّر", "حلق", "کوتاه کردن مو", "کوتاه‌کردن مو")),
    ("arafat", ("عرفات", "وقوف", "عشره", "ظهر و عصر")),
    ("mashar", ("مشعر", "مزدلفة", "مشعرالحرام", "جمع")),
    ("ramy", ("جمره", "پرتاب", "حصبه", "هشت جمره", "هفت جمره")),
    ("hady", ("هدی", "قربانی", "ذبح", "گوسفند", "بقرة", "بدنة", "شتر")),
    ("kaffarat", ("کفّاره", "کفاره", "کفّارات")),
    ("ziyarat", ("زیارت", "مدینه", "رسول الله", "بقیع")),
    ("niyyat", ("نیّت", "قصد", "قطعیّت", "علم")),
    ("uzr", ("عذر", "ناچار", "مضطر", "جبر", "بیماری", "اضطرار")),
    ("shakk", ("شک", "سهو", "احتمال", "یقین")),
    ("time", ("وقت", "ظهر", "غروب", "شب", "روز", "سحر", "مقدّم", "تأخیر")),
    ("nudhr", ("نذر", "عهد", "قسم", "سوگند")),
    ("nikah", ("نکاح", "عقد", "زوجه", "زن صیغه")),
    ("mal", ("مال", "خمس", "زکات", "مظالم", "دین", "ارث")),
)

# حکم‌های صریح → verdict. هرکدام یک وزنِ اطمینان دارد.
# همۀ الگوها روی `display` می‌خورند؛ پس هر دو شکلِ «می‌شود» و «می شود» لازم است.
# الگوها عمداً «صورتِ کاملِ عبارت» را می‌خواهند تا `نیست`/`است` تنها دام نیاندازد.
VERDICT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("wajib", r"(واجب است|واجب می‌?شود|ترک آن حرام|لازم است|باید |حرام است که)"),
    ("haram", r"(حرام است|حرام‌اند|حرام می‌?باشد|گناه دارد)"),
    ("batil", r"(باطل است|باطل می‌?شود|فسخ است|بطلان آن)"),
    ("sahih", r"(صحیح است|صحیح‌اند|صحیح می‌?شود|اشکال ندارد|جایز است|کفایت می‌?کند)"),
    ("makruh", r"(مکروه است|افضل آن است که ترک کند)"),
    ("mustahabb", r"(مستحب است|بهتر است|افضل آن است|اولی است)"),
    ("not_allowed", r"(جایز نیست|رايج نیست|كفایت نمی‌?کند|کفایت نمی‌?کند|نیازمند است|باید دوباره)"),
    ("ihtiyat", r"(احتیاط|احیاط|احوط آن است|بر اساس احتیاط)"),
)

# نشانه‌های «این مسأله مشروط است»
CONDITION_MARKERS: tuple[str, ...] = (
    "اگر", "هرگاه", "چنانچه", "در صورتی که", "درصورتی که", "هر کس", "هرکس",
    "به شرط", "با شرط", "مگر در صورت", "در صورت", "هر اندازه", "هرقدر",
)

# ارجاع به مسألۀ دیگر داخل متن
ISSUE_REF_RE = re.compile(r"مسأ?ل[هۀ]\s*(?:شمار[هۀ]\s*)?(\d{1,4})")
ISSUE_REF_REL_RE = re.compile(r"مسأ?ل[هۀ]\s*(قبل|بعد|گذشته|بالا|پایین|آیندۀ|بعدی|قبلی)")
CROSS_REF_RE = re.compile(r"(ر\s*\.?\s?ک|ر.ک|راجع)\s*:?\s*([^\u0600-\u06FF]{0,4}\d{1,4})?")

# کتاب‌نامۀ استناد (خلاصه؛ تفصیل در extract._parse_citation است)
SOURCE_HINT_RE = re.compile(
    r"(قرآن|سور[ۀه]|کاف[ىي]|بحار|وسائل|تهذيب|تهذیب|استبصار|من لا يحضره|مستدرک|وافي|جوامع|مدارک|جواهر)"
)

# شمارۀ بند/فصل که در متن ذکر شده (ممکن است با شمارۀ رسمی یکی نباشد)
SELF_ISSUE_RE = re.compile(r"^(?:مسأ?ل[هۀ]|سؤال|سوال)\s*(\d{1,4})\s*[:.\-]")

LIST_ITEM_RE = re.compile(r"(?:^|\s)(?:\d{1,2}\s*[).\-–]|۱|۲|۳|الف\)|ب\))\s")


@dataclass(slots=True)
class Facets:
    """همۀ فیلدهای پیشنهادی + ردّپای اینکه چرا قابل اعتمادند یا نیستند."""

    rituals: list[str] = field(default_factory=list)
    verdicts: list[str] = field(default_factory=list)
    conditional: bool = False
    condition_markers: list[str] = field(default_factory=list)
    has_kaffarah: bool = False
    has_verse: bool = False
    has_hadith: bool = False
    source_hints: list[str] = field(default_factory=list)
    cited_issue_nos: list[int] = field(default_factory=int)
    relative_refs: list[str] = field(default_factory=list)
    n_list_items: int = 0
    self_issue_no_in_text: int | None = None
    needs_review: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "rituals": self.rituals,
            "verdicts": self.verdicts,
            "conditional": self.conditional,
            "condition_markers": self.condition_markers,
            "has_kaffarah": self.has_kaffarah,
            "has_verse": self.has_verse,
            "has_hadith": self.has_hadith,
            "source_hints": self.source_hints,
            "cited_issue_nos": self.cited_issue_nos,
            "relative_refs": self.relative_refs,
            "n_list_items": self.n_list_items,
            "self_issue_no_in_text": self.self_issue_no_in_text,
            "suggested": True,
            "validated": False,
            "needs_review": self.needs_review,
            "facets_version": FACETS_VERSION,
        }


def _norm_topics(path_string: str, embed: str) -> tuple[list[str], list[str]]:
    """ریزش‌ها از مسیر موضوعی (قوی) + از کلیدواژه‌های متن (ضعیف)."""
    out: list[str] = []
    review: list[str] = []
    low_path = path_string
    for key, kws in TOPIC_KEYWORDS:
        in_path = any(k in low_path for k in kws)
        in_text = any(k in embed for k in kws)
        if in_path:
            out.append(key)
        elif in_text:
            out.append(key)
            if key not in review:
                review.append(key)
    if not out:
        review.append("no_topic_from_path_or_text")
    # مسیر مهم‌تر است: ترتیب را بر اساس اولویت جدول حفظ کن
    ordered = [k for k, _ in TOPIC_KEYWORDS if k in out]
    return ordered, review


def extract_facets(display: str, embed: str, path_string: str,
                   has_arabic: bool, lines: list[str] | None = None) -> Facets:
    f = Facets()

    topics, review = _norm_topics(path_string, embed)
    f.rituals = topics
    if review:
        f.needs_review.append("topic_from_text_only:" + ",".join(review))

    for name, pat in VERDICT_PATTERNS:
        if re.search(pat, display):
            f.verdicts.append(name)
    if not f.verdicts:
        f.needs_review.append("no_verdict_matched")
    if len(f.verdicts) > 2:
        f.needs_review.append("verdict_ambiguous:" + "|".join(f.verdicts))

    f.condition_markers = [m for m in CONDITION_MARKERS if m in display]
    f.conditional = bool(f.condition_markers)

    f.has_kaffarah = "کفّاره" in display or "کفاره" in display
    f.has_verse = has_arabic and bool(re.search(r"«.{20,}»", display))
    f.source_hints = sorted(set(SOURCE_HINT_RE.findall(display)))
    f.has_hadith = bool(f.source_hints)

    nums = [int(n) for n in ISSUE_REF_RE.findall(display)]
    f.cited_issue_nos = sorted(set(nums))
    f.relative_refs = ISSUE_REF_REL_RE.findall(display)
    if CROSS_REF_RE.search(display) and not f.cited_issue_nos:
        f.needs_review.append("cross_ref_without_number")

    # `display` تخت است (newline ندارد)، پس شمارش آیتم‌ها از خطوط خام XML انجام می‌شود
    src_lines = lines if lines is not None else display.split("\n")
    f.n_list_items = sum(1 for ln in src_lines if LIST_ITEM_RE.search(" " + ln.strip()))

    m = SELF_ISSUE_RE.match(display)
    if m:
        f.self_issue_no_in_text = int(m.group(1))
        f.needs_review.append("self_issue_number_in_text")

    return f
