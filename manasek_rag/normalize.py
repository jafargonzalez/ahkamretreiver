# -*- coding: utf-8 -*-
"""نرمال‌سازی متن فارسی-عربی این corpus.

اصل حاکم: سه نسخۀ متن تولید می‌شود و هیچ‌کدام جای دیگری را نمی‌گیرد —

    display : همان متنِ تمیزشدۀ ساختاری، با اعراب و گیومه → نمایش به کاربر و خوراک LLM
    embed   : نسخۀ امبدینگ → بی‌اعراب (فقط بخش فارسی)، نگاشت کاف/یای عربی، بدون علائم تزئینی
    norm    : نسخۀ BM25 / dedupe / کلیدواژه → بی‌اعرابِ کامل، ۲۹-گانه، بدون علائم، بدون القاب

هشدار مهم: تبدیل ۲۹-گانه و حذف اعراب روی متن عربیِ قابل‌استناد (آیه/دعا) اعمال
نمی‌شود؛ آن متن در `ar_display` عیناً می‌ماند و برای امبدینگ فقط نگاشت‌های
بی‌ضرر (NFC، tatweel، حروف نامرئی) روی آن اعمال می‌شود.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace

NORMALIZE_VERSION = "n4"


# ---------------------------------------------------------------- config ----

@dataclass(frozen=True)
class NormalizeConfig:
    """هر تبدیل یک کلید جدا دارد تا اثرش قابل سنجش و قابل خاموش‌کردن باشد.

    ویژۀ آزمایشی با `DEFAULT_CONFIG.replace(fold_taa_marbuta=False)` ساخته می‌شود.
    هر رکوردِ خروجی باید `config.version` را در provenance ثبت کند.
    """

    # --- ساختاری (بی‌ضرر، روی هر سه نسخه) ---
    nfc: bool = True
    unicode_form: str = "NFC"            # هرگز NFKC مگر ضرورتِ صریح
    remove_invisible: bool = True        # BOM/LRM/RLM/ZWJ/soft-hyphen — نه U+200C
    remove_tatweel: bool = True
    collapse_spaces: bool = True
    # --- فقط نسخۀ جست‌وجویی (embed/norm) ---
    fold_ka: bool = True                 # ك → ک
    fold_ya: bool = True                 # ي و ى → ی
    fold_taa_marbuta: bool = True        # ة → ه   (قابل غیرفعال‌سازی)
    fold_hamza: bool = True              # أ إ آ ٱ → ا
    strip_diacritics: bool = True        # عربیِ اصلی (آیه/دعا) هرگز
    unify_digits: bool = True            # ۱۲۳ / ١۲۳ → 123
    strip_punctuation: bool = True
    drop_honorifics: bool = True         # از embed/norm؛ در display می‌ماند
    fix_stutter: bool = True             # «و و» → «و»
    # --- نیم‌فاصله: رفتار صریح و قابل تنظیم ---
    #   keep      : دست‌نخورده
    #   space     : «می‌تواند» → «می تواند»
    #   strip     : «می‌تواند» → «میتواند»
    #   normalize : حالت استاندارد فارسی (چسبان با U+200C)
    zwnj: str = "keep"
    mi_prefix_unify: bool = True
    lowercase: bool = True               # فقط لاتینِ نادر را اثر می‌دهد
    # --- display ---
    drop_unbalanced_quotes: bool = False  # تا نمونه‌ها بررسی نشده، حذف نمی‌کنیم

    def replace(self, **changes) -> "NormalizeConfig":
        """API عمومی ساخت ویژۀ آزمایشی: `DEFAULT_CONFIG.replace(fold_ka=False)`."""
        return _dc_replace(self, **changes)

    @property
    def signature(self) -> str:
        off = sorted(k for k, v in self.__dict__.items() if v is False)
        zwnj = "" if self.zwnj == "keep" else f",zwnj={self.zwnj}"
        return f"off-{'-'.join(off) or 'none'}{zwnj}"

    @property
    def version(self) -> str:
        return f"{NORMALIZE_VERSION}({self.signature})"


DEFAULT_CONFIG = NormalizeConfig()

# ---------------------------------------------------------------- decided ---
# بازبینی نمونۀ n4 (data/reports/normalize_samples.txt) — تصمیم‌های ثبت‌شده:
#   fold_taa_marbuta = True  : هر ۱۷۵ وقع «ة» داخل واژۀ عربی است و در norm به «ه»
#                              می‌رسد؛ کوئریِ فارسی‌نویس «سنة» (U+0647) بدون این
#                              تبدیل به «سُنَّةِ» نمی‌خورد. display و نسخۀ عربی
#                              (ar_display/ar_embed) دست‌نخورده می‌مانند.
#   fold_hamza       = True  : ۸۰۷ بلوک یکدست می‌شود؛ برخورد آب/اب در این corpus
#                              واقعی ولی نادر است و recall بر دقتِ صرف ارجح است.
#   zwnj             = keep  : index شکل استاندارد را نگه می‌دارد؛ کوئریِ
#                              بدون نیم‌فاصله در normalize_query_variants باز می‌شود.
#   drop_honorifics  = True  : القاب در display و در ar_text می‌مانند.
#   drop_unbalanced_quotes = False : ۱۳ بلوک نامتوازن فقط پرچم می‌گیرند.
# هر تغییر = کلیدِ خودشان در این دیتاکلس؛ خروجی‌ها cfg.version را ثبت می‌کنند.

# ---------------------------------------------------------------- infra ----

# حروف نامرئی / کنترل‌ها
_INVISIBLE = "\ufeff\u200e\u200f\u202a\u202b\u202c\u200d\u00ad"
_REMOVE_RE = re.compile("[" + _INVISIBLE + "]")

# تزئینات
_TATWEEL = "\u0640"
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{2,}")
_INDENT_RE = re.compile(r"\n[ \t\u00a0]+")

# نشانه‌گذاری
_PUNCT_KEEP_EMBED = "،؛؛؟ً"  # ویرگول/سمیکالن/سؤال/تنوینِ آخر
_STRIP_PUNCT_NORM_RE = re.compile(r"[،؛؛؟!?؛\.،،«»\"'“”‘’()\[\]{}«»ـ\-–—_/:|·…*\u060c\u061b\u061f\u066b\u066c]+")

# اعراب و نشانه‌های آوایی
_DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670\u0653-\u065f\u06d6-\u06ed\u0640]")

# نگاشت‌های حرفی: در توابعِ مجزای fold_* (قابل تک‌خاموش‌کردن از روی NormalizeConfig)

# ارقام
_DIGITS_FA = "۰۱۲۳۴۵۶۷۸۹"
_DIGITS_AR = "٠١٢٣٤٥٦٧٨٩"
_DIGIT_TRANS = str.maketrans(_DIGITS_FA + _DIGITS_AR, "0123456789" * 2)

# «می / نمی» چسبان → جدا (در norm یکشکل می‌شود)
MI_PREFIX_RE = re.compile(r"(?:ن)?می\u200c(?=[\u062a-\u06cc])")

# القاب داخل پرانتز → حذف در norm، تبدیل به متادیتا
HONORIFIC_RE = re.compile(
    r"[\(（][^)）]{0,60}?"
    r"(?:السلام|السلام‌علیهم|علیهم السلام|رحمه الله|مدّ ظلّه|مدظله|عج|صلّی الله|رض|رضی الله|حفظه الله|دامت توفیقاته|زادها الله تعظیم)"
    r"[^)）]{0,30}[\)）]"
)

# تکرار بی‌روية یک حرف ربط
_STUTTER_RE = re.compile(r"\b(و|به|از|در|که)\s+\1\b")

# واژگان بی‌فایده برای بازیابی اسپارس
STOPWORDS_NORM = {
    "که", "این", "آن", "است", "باشد", "می", "نمی", "خود", "یا", "اما", "ولی",
    "هرچند", "زیرا", "پس", "بله", "بلی", "یعنی", "مانند", "غیره", "مشهور",
    "بنا", "بر", "مطابق", "احتیاط", "مستحب", "جایز",
}

# خانواده‌های قالبی (چانک‌های کوتاه با الگوی یکسان) → template_id
TEMPLATES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("kaffarah_animal", re.compile(r"^کفّارۀ .{0,60}(یک گوسفند|یک گاو|یک شتر|گوسفند|بقرة|بدنة)")),
    ("kaffarah_none", re.compile(r"^.{0,50}کفّاره ندارد")),
    ("kaffarah_food", re.compile(r"^کفّارۀ .{0,60}(طعام|مد|فقر)")),
    ("mustahabb_list", re.compile(r"^(چند چیز|چیزهای زیر|موارد زیر).{0,30}(مستحب|مکروه) است")),
    ("ahkam_list", re.compile(r"^(اعمال|احکام|شرایط|موارد|صورت‌ها).{0,20}عبارت است از")),
    ("not_enough", re.compile(r"^کفایت نمی‌کند")),
    ("is_enough", re.compile(r"^کفایت می‌کند")),
    ("not_allowed", re.compile(r"^جایز نیست")),
    ("is_allowed", re.compile(r"^جایز است")),
    ("is_correct", re.compile(r"^(صحیح|باطل|اشکال ندارد) است?$")),
)


# ---------------------------------------------------------------- types ----

@dataclass(slots=True)
class NormalizeResult:
    display: str
    embed: str
    norm: str
    ar_display: str | None = None
    ar_embed: str | None = None
    honorifics: list[str] = field(default_factory=list)
    template_id: str | None = None
    notes: list[str] = field(default_factory=list)
    quote_flags: list[str] = field(default_factory=list)   # فقط پرچم؛ متن حذف نشد
    config_version: str = DEFAULT_CONFIG.version


# ---------------------------------------------------------------- steps ----

def structural_clean(text: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> str:
    """پاک‌سازی بی‌ضرر که روی هر سه نسخۀ متن اعمال می‌شود.

    نکته: U+200C (نیم‌فاصله) در `_REMOVE_RE` نیست و اینجا هرگز حذف نمی‌شود؛
    رفتار آن فقط با `apply_zwnj(...)` و کلید `cfg.zwnj` تعیین می‌شود.
    """
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    if cfg.remove_invisible:
        t = _REMOVE_RE.sub("", t)
    if cfg.remove_tatweel:
        t = t.replace(_TATWEEL, "")
    if cfg.collapse_spaces:
        t = _INDENT_RE.sub("\n", t)
        t = _MULTI_SPACE_RE.sub(" ", t)
        t = _MULTI_NL_RE.sub("\n", t)
        t = re.sub(r"(?<=\n) | (?=\n)", "", t)
    if cfg.nfc:
        t = unicodedata.normalize(cfg.unicode_form, t)
    return t.strip()


def inspect_quotes(text: str) -> tuple[list[str], bool]:
    """گیومه‌ها را *بررسی* می‌کند و حذف نمی‌کند: (یافتنی‌ها، نیازمند_تصمیم)."""
    flags: list[str] = []
    n_ascii = text.count('"')
    if n_ascii:
        flags.append(f"ascii_quotes={n_ascii}")
        if n_ascii % 2 == 1:
            flags.append("ascii_quotes_unbalanced")
    n_op, n_cl = text.count("«"), text.count("»")
    if n_op or n_cl:
        flags.append(f"guillemets={n_op}/{n_cl}")
        if n_op != n_cl:
            flags.append("guillemets_unbalanced")
    return flags, any(u in flags for u in ("ascii_quotes_unbalanced", "guillemets_unbalanced"))


def strip_diacritics(text: str) -> str:
    return _DIACRITICS_RE.sub("", text)


# --- نگاشت‌های الفبایی: هر گروه تابع مستقل خودش را دارد (قابل سنجش جدا) ----

_KA_MAP = {"\u0643": "\u06a9"}
_YA_MAP = {"\u064a": "\u06cc", "\u0649": "\u06cc"}
_TAA_MAP = {"\u0629": "\u0647"}
_HAMZA_MAP = {"\u0622": "\u0627", "\u0623": "\u0627", "\u0625": "\u0627", "\u0671": "\u0627"}


def fold_ka(text: str) -> str:
    return text.translate(str.maketrans(_KA_MAP))


def fold_ya(text: str) -> str:
    return text.translate(str.maketrans(_YA_MAP))


def fold_taa_marbuta(text: str) -> str:
    return text.translate(str.maketrans(_TAA_MAP))


def fold_hamza(text: str) -> str:
    return text.translate(str.maketrans(_HAMZA_MAP))


def apply_glyph_folds(text: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> str:
    if cfg.fold_ka:
        text = fold_ka(text)
    if cfg.fold_ya:
        text = fold_ya(text)
    if cfg.fold_taa_marbuta:
        text = fold_taa_marbuta(text)
    if cfg.fold_hamza:
        text = fold_hamza(text)
    return text


def to_29_glyph(text: str) -> str:
    """همۀ نگاشت‌های الفبایی با هم (رفتار پیش‌فرض کامل)."""
    return apply_glyph_folds(text)


def apply_zwnj(text: str, mode: str = "keep") -> str:
    """رفتار صریح U+200C. توجه: با حروف نامرئیِ حذف‌شدنی اشتباه نشود."""
    if mode == "keep":
        return text
    if mode == "space":
        return text.replace("\u200c", " ")
    if mode == "strip":
        return text.replace("\u200c", "")
    if mode == "normalize":
        t = text.replace("\u200c", "")          # ابتدا همه را جدا کن …
        t = re.sub(r"(?<![^\s])(?:ن)?می(?=[\u062a-\u06cc])", lambda m: m.group(0) + "\u200c", t)
        return t
    raise ValueError(f"unknown zwnj mode: {mode!r}")


def unify_digits(text: str) -> str:
    return text.translate(_DIGIT_TRANS)


def strip_punct(text: str) -> str:
    t = _STRIP_PUNCT_NORM_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", t).strip()


def fix_unbalanced_quotes(text: str) -> tuple[str, list[str]]:
    """گیومۀ ASCII در این فایل جفت‌جفت باز/بسته می‌آید ولی تعدادش فرد است.

    علامت زائدِ انتهایی را پاک می‌کنیم تا مدل آن را بخشی از حکم نپندارد.
    """
    notes: list[str] = []
    t = text
    # گیومۀ بازِ بی‌جفت در ابتدای بلوک
    if t.count('"') % 2 == 1:
        if t.lstrip().startswith('"'):
            t = t.lstrip()[1:]
            notes.append("dropped_unopened_quote")
        elif t.rstrip().endswith('"'):
            t = t.rstrip()[:-1]
            notes.append("dropped_unclosed_quote")
        else:
            t = t.replace('"', "")
            notes.append("stripped_odd_quotes")
    # فاصله‌های بی‌جا دور گیومه
    t = t.replace(' " ', ' ').replace('" ', '" ')
    return t, notes


def split_fa_ar(text: str) -> tuple[str, str]:
    """جداکردن ناخالصی عربیِ بی‌جفت‌شده (برای حذف اعرابِ گزینشی)."""
    ar_parts = [w for w in re.findall(r"[\u0600-\u06FF][\u0600-\u06FF\s]*", text) if _ar_score(w) >= 0.55]
    return text, " ".join(ar_parts)


def _ar_score(word: str) -> float:
    """تخمین عربی‌بودن یک رشتۀ متن: تنوین/«ال»/حروف مختص عربی."""
    if not word:
        return 0.0
    letters = re.findall(r"[\u0621-\u064a]", word)
    if not letters:
        return 0.0
    marks = len(re.findall(r"[\u064b-\u064f\u0650-\u0652]", word))
    alif_al = len(re.findall(r"\u0627\u0644", word))
    ar_only = len(re.findall(r"[\u0629\u0621\u0623\u0625\u0622\u0624\u0626]", word))
    fa_only = len(re.findall(r"[\u067e\u0686\u0698\u06af\u06cc]", word))
    score = (marks * 0.5 + alif_al * 1.0 + ar_only * 1.0 - fa_only * 1.5) / max(4.0, len(letters))
    return min(1.0, max(0.0, score))


def detect_template(text: str) -> str | None:
    head = text.strip()[:120]
    for name, rgx in TEMPLATES:
        if rgx.search(head):
            return name
    return None


def norm_title(title: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> tuple[str, int | str | None]:
    """عنوان → (عنوان تمیز، شمارۀ دستی).

    دو باگ واقعی داده را ترمیم می‌کند:
      ۱) فاصلۀ اضافی ابتدا/انتها (۱٬۱۴۸ مورد) و نیم‌فاصلۀ یتیم انتهایی (`احرام‌`)
      ۲) شمارۀ دستی چسبیده به عنوان (`1. لباس احرام`, `چهارم: پوشیدن…`, `فصل اول: …`)
    """
    t = structural_clean(title)
    t = t.strip().strip("\u200c ").strip()
    t = re.sub(r"[\s\u200c]+$", "", t)
    t = _MULTI_SPACE_RE.sub(" ", t)

    ordinal: int | str | None = None
    m = re.match(r"^(?:(فصل|بخش|مبحث|گفتار)\s+)?([0-9۱-۹١-٩]+)\s*[).،:]?\s+(.+)$", t)
    if m:
        ordinal = int(unify_digits(m.group(2)))
        t = m.group(3).strip()
    else:
        m2 = re.match(r"^(اول|دوم|سوم|چهارم|پنجم|ششم|هفتم|هشتم|نهم|دهم|یازدهم|دوازدهم|سیزدهم)[ه]?\s*[:.)]?\s*(.+)$", t)
        if m2:
            fa_ord = {"اول": 1, "دوم": 2, "سوم": 3, "چهارم": 4, "پنجم": 5, "ششم": 6,
                      "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10, "یازدهم": 11,
                      "دوازدهم": 12, "سیزدهم": 13}
            ordinal = fa_ord[m2.group(1)]
            t = m2.group(2).strip()
        else:
            m3 = re.match(r"^(فصل|بخش|گفتار)\s+(اول|دوم|سوم|چهارم|پنجم|ششم|هفتم|هشتم|نهم|دهم)\s*[:.)]?\s*(.+)$", t)
            if m3:
                fa_ord = {"اول": 1, "دوم": 2, "سوم": 3, "چهارم": 4, "پنجم": 5, "ششم": 6,
                          "هفتم": 7, "هشتم": 8, "نهم": 9, "دهم": 10}
                ordinal = fa_ord[m3.group(2)]
                t = m3.group(3).strip()
    return t, ordinal


# aliasِ سازگار با `__init__`
normalize_title = norm_title


# ---------------------------------------------------------------- driver ----
# «قاعده ۴ و ۹»: عربی و آیات نباید دست‌خورده شوند. `extract.py` بلوک عربی را داخل
# «…» در `display` می‌گذارد، پس کپی‌های جست‌وجو نباید کورکورانه از آن عبور کنند.
# محافظت **عبارت‌به‌عبارت و با تطبیق تحت‌اللفظی** است (نه حدسِ «عربی‌نما»): هر
#段落 که `extract.py` از تگ `Arb` آورده، دقیقاً همان‌جا که در متن هست قفل می‌شود.
# تصمیم: در `text_embed` عربی **عیناً** می‌ماند (بردار وفادار به متن).
#        در `text_norm` نیز حروف و اعرابش دست‌نخورده می‌ماند و فقط گیومه‌اش
#        برداشته می‌شود؛ تاخوردنِ حروفِ عربی به نسخۀ عربیِ جداگانه (مرحلۀ ۴،
#        فعلاً ساخته نمی‌شود) موکول شده است.
# متن اصلی همیشه در `text_display` دست‌نخورده است.


def _protect_spans(text: str, segments: list[str]) -> list[tuple[int, int]]:
    """محلِ تحت‌اللفظیِ هر بلوک عربی در متن → بازه‌های **یگانه و بدون هم‌پوشانی**.

    بخش‌های عربی همان‌طور که `extract.py` در متن گذاشته شده با `structural_clean`
    مقایسه می‌شوند (متن اصلی تخت است، خامِ `Arb` ممکن است newline داشته باشد).
    بازه‌های هم‌پوشان/درهم‌نهفته با union ادغام می‌شوند تا هیچ تکه‌ای نصفه
    محافظت‌نشده نماند.
    """
    raw: list[tuple[int, int]] = []
    for seg in segments:
        needle = structural_clean(seg).strip("«» ")
        if len(needle) < 3:
            continue
        i = text.find(needle)
        while i != -1:
            j = i + len(needle)
            if i and text[i - 1] == "«":
                i -= 1
            if j < len(text) and text[j] == "»":
                j += 1
            raw.append((i, j))
            i = text.find(needle, j)
    merged: list[list[int]] = []
    for s, e in sorted(raw):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _split_protected(text: str, spans: list[tuple[int, int]]) -> list[tuple[bool, str]]:
    """متن → قطعه‌های (محافظت‌شده؟، متن). بازه‌ها نباید هم‌پوشان باشند."""
    if not spans:
        return [(False, text)]
    out: list[tuple[bool, str]] = []
    pos = 0
    for s, e in sorted(spans):
        if s < pos:
            continue
        out.append((False, text[pos:s]))
        out.append((True, text[s:e]))
        pos = e
    out.append((False, text[pos:]))
    return [(flag, seg) for flag, seg in out if seg]


def _search_copy(text: str, cfg: NormalizeConfig, *, punct: bool,
                 spans: list[tuple[int, int]] | None = None) -> str:
    """کپیِ جست‌وجو از یک متن. بازه‌های `spans` (عربی) دست‌نخورده می‌مانند."""
    def core(t: str) -> str:
        if cfg.fold_ka:
            t = fold_ka(t)
        if cfg.fold_ya:
            t = fold_ya(t)
        if cfg.fold_taa_marbuta:
            t = fold_taa_marbuta(t)
        if cfg.strip_diacritics:
            t = strip_diacritics(t)
        if cfg.fold_hamza:
            t = fold_hamza(t)
        if cfg.mi_prefix_unify:
            t = MI_PREFIX_RE.sub("می\u200c", t)
        if cfg.unify_digits:
            t = unify_digits(t)
        if cfg.drop_honorifics:
            t = HONORIFIC_RE.sub(" ", t)
        if cfg.fix_stutter:
            t = _STUTTER_RE.sub(r"\1", t)
        t = apply_zwnj(t, cfg.zwnj)
        if punct:
            if cfg.drop_unbalanced_quotes:
                t, _ = fix_unbalanced_quotes(t)
            if cfg.strip_punctuation:
                t = strip_punct(t)
        return t

    parts = _split_protected(text, list(spans or []))
    out: list[str] = []
    for is_ar, seg in parts:
        if is_ar:
            # حروف و اعراب عربی عیناً؛ برای نسخۀ بی‌علامت فقط گیومه برداشته می‌شود
            out.append(f" {seg.strip('«» ')} " if punct else seg)
        else:
            out.append(core(seg))
    joined = "".join(out)
    if cfg.collapse_spaces:
        joined = re.sub(r" {2,}", " ", joined)
    return joined.strip()
    if punct:
        if cfg.drop_unbalanced_quotes:
            t, _ = fix_unbalanced_quotes(t)
        if cfg.strip_punctuation:
            t = strip_punct(t)
    return t.strip()


def normalize_block(
    display_text: str,
    ar_text: str | None = None,
    cfg: NormalizeConfig = DEFAULT_CONFIG,
    *,
    ar_segments: list[str] | None = None,
    trace: list[tuple[str, str]] | None = None,
) -> NormalizeResult:
    """متن خامِ یک بلوک → سه نسخۀ مستقل. `trace` برای بازبینی انسانیِ هر تبدیل.

    تضمین‌ها:
      * `display` هیچ تبدیل زیان‌باری نمی‌بیند (اعراب، گیومه، نیم‌فاصله، القاب می‌ماند).
      * شمارۀ مسأله، ارجاعات و ساختار شرط/حکم در `display` دست‌نخورده است؛
        نسخۀ جست‌وجویی از *کپی* ساخته می‌شود.
      * متن عربی (`ar_segments` = همان بلوک‌هایی که `extract.py` از تگ `Arb`
        درون متن گذاشته) در `embed`/`norm` تحت‌اللفظی حفظ می‌شود؛ نه اعرابش
        حذف می‌شود نه حروفش تا می‌خورد.
    """
    notes: list[str] = []
    tr = (lambda label, text: trace.append((label, text))) if trace is not None else (lambda *_: None)

    display = structural_clean(display_text, cfg)
    tr("00 structural_clean (NFC, نامرئی‌ها، tatweel، فاصله‌ها)", display)

    quote_flags, quote_needs_review = inspect_quotes(display)
    if quote_flags:
        notes.extend(quote_flags)
    if cfg.drop_unbalanced_quotes and quote_needs_review:
        display, qnotes = fix_unbalanced_quotes(display)
        notes.extend(qnotes)
        tr("01 drop_unbalanced_quotes (خاموش است مگر صریحاً روشن شود)", display)

    segs = list(ar_segments or [])
    if not segs and ar_text:
        segs = [ar_text]
    spans = _protect_spans(display, segs)
    if segs:
        notes.append(f"arabic_protected_spans={len(spans)}/{len(segs)}")
        if len(spans) != len(segs):
            notes.append("arabic_span_match_incomplete")

    embed = _search_copy(display, cfg, punct=False, spans=spans)
    tr("02 embed: glyph folds (ك ي ى ة أ إ آ ٱ)",
       apply_glyph_folds(display, cfg) if trace is not None else "")
    if cfg.strip_diacritics:
        tr("03 embed: strip_diacritics", strip_diacritics(apply_glyph_folds(display, cfg)))
    tr("04 embed: digits + zwnj + می/unify + punct", embed)

    nrm = _search_copy(display, cfg, punct=True, spans=spans)
    tr("05 norm: + strip_punctuation + lowercase", nrm)

    honorifics = [structural_clean(h, cfg) for h in HONORIFIC_RE.findall(display)] if cfg.drop_honorifics else []

    # ---- نسخۀ عربی: فقط پاک‌سازی ساختاری؛ اعراب و حروف عیناً می‌مانند
    ar_display = ar_embed = None
    if ar_text:
        ar_display = structural_clean(ar_text, cfg)
        ar_embed = structural_clean(ar_text, cfg)
        n_diac = len(_DIACRITICS_RE.findall(ar_display))
        notes.append(f"arabic_preserved_diacritics={n_diac}")
        tr("06 arabic: structural only (اعراب و حروف حفظ شد)", ar_display)

    return NormalizeResult(
        display=display,
        embed=embed,
        norm=nrm,
        ar_display=ar_display,
        ar_embed=ar_embed,
        honorifics=honorifics,
        template_id=detect_template(display),
        notes=notes,
        quote_flags=quote_flags,
        config_version=cfg.version,
    )


# ------------------------------------------------------------------ query ---

def normalize_query(query: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> str:
    """یک کوئری را دقیقاً با همان تبدیلاتِ `text_norm` یکشکل می‌کند.

    چون index و query از یک تابع می‌آیند، هر تبدیلی که امروز روی index اعمال
    می‌شود فردا خودبه‌خود روی کوئری هم اعمال می‌شود (نسخه‌ها جفت می‌مانند).
    """
    return _search_copy(structural_clean(query, cfg), cfg, punct=True)


def _zwnj_optional(term: str) -> str:
    return re.sub(r"[\u0645\u0646]\u200c(?=[\u062a-\u06cc])", lambda m: m.group(0)[0] + "[\u200c ]?", term)


def normalize_query_variants(query: str, cfg: NormalizeConfig = DEFAULT_CONFIG) -> list[str]:
    """کوئری → فهرست شکل‌های معادلِ واژگانیِ یکشکل‌شده (بدون از دست دادن معنا).

    با `zwnj="keep"` در index، کوئریِ «همه جا» (با فاصله) به `text_norm`
    نمی‌خورد. این تابع همان کوئری را با شکل استانداردِ نیم‌فاصله هم تولید
    می‌کند تا در BM25 هر دو حالت پیدا شود. ترتیب = اولویت.
    """
    base = normalize_query(query, cfg)
    out = [base]

    def add(t: str) -> None:
        if t and t not in out:
            out.append(t)

    if cfg.zwnj == "keep":
        add(base.replace(" ", "\u200c"))                      # «همه جا» → «همه‌جا»
        add(_MULTI_SPACE_RE.sub("\u200c", base))
        add(MI_PREFIX_RE.sub("می\u200c", base.replace("می ", "می\u200c")))
    else:
        # اگر index نیم‌فاصله را باز کرده، شکلِ استانداردِ چسبان را اضافه کن
        add(base.replace(" ", "\u200c"))
    return out
