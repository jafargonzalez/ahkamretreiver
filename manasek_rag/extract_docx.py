# -*- coding: utf-8 -*-
"""استخراج سؤال‌وجواب‌های فقهی از فایل‌های ‎.docx (بدون وابستگی خارجی).

دو فایل جدید پرسش‌وپاسخ‌های مبتلابه‌اند؛ قالب هر ردیف:

    [Heading N]  عنوان مسأله        ← گاهی با `*` یا `[92]` در ابتدا/انتها
    [پاراگراف]   متن سؤال
    [پاراگراف…]  پاسخ (معمولاً با «ج:» شروع می‌شود، نه همیشه)

قالب‌بندی:
  * تیترهای Heading1..5 سلسلۀ مراتب (path) را می‌سازند؛ Heading6 = عنوان سؤال.
  * بعد از هر Heading6: نخستین پاراگرافِ نالغ = سؤال؛ پاراگراف‌های بعد تا
    تیتر بعدی = پاسخ. اگر پاسخ با «ج/جواب» شروع نشود `answer_unmarked=True`
    (پرچم بازبینی، نه حذف).
  * Heading6 خالی (جداکنندۀ دست‌نویس) نادیده گرفته می‌شود.
  * هیچ عددی از متن حذف نمی‌شود؛ ارجاع‌ها («م23»، «[92]»، «39 مناسک»،
    «153ف محشی») عیناً در متن می‌مانند و جدا در `refs` استخراج می‌شوند.

فایل خام فقط خوانده می‌شود (docx = zip؛ word/document.xml با regex).
"""

from __future__ import annotations

import html
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- doc meta ----

DOC_META = {
    "استطاعت و نیابت...نهایی 1405.docx": {
        "doc_key": "estaat",
        "doc_id": "manasek-qa/estaat-1405",
        "label": "استطاعت و نیابت (نهایی ۱۴۰۵)",
    },
    "حج_بخش_دوم_احرام_و_محرمات_بازبینی_آقای_جواهری_24فروردین.docx": {
        "doc_key": "ahram",
        "doc_id": "manasek-qa/ahram-javaheri",
        "label": "احرام و محرمات (بخش دوم، بازبینی جواهری)",
    },
}

# --------------------------------------------------------------- paragraph ----

_P_RE = re.compile(r"<w:p[ >].*?</w:p>|<w:p/>", re.S)
_STYLE_RE = re.compile(r'<w:pStyle w:val="([^"]+)"')
_TEXT_RE = re.compile(r"<w:t[^>]*>([^<]*)</w:t>")
_HEADING_RE = re.compile(r"^Heading([1-6])$")


def _para_text(chunk: str) -> str:
    parts = re.split(r"(<w:tab/>|<w:br/?>)", chunk)
    out: list[str] = []
    for piece in parts:
        if piece.startswith("<w:tab"):
            out.append(" ")
        elif piece.startswith("<w:br"):
            out.append("\n")
        else:
            for t in _TEXT_RE.findall(piece):
                out.append(html.unescape(t))
    return "".join(out)


@dataclass(slots=True)
class Para:
    level: int          # 1..6 برای تیترها، 0 برای متن عادی
    text: str
    index: int          # شمارۀ پاراگراف در سند (provenance)


def iter_paragraphs(docx_path: str | Path) -> list[Para]:
    z = zipfile.ZipFile(str(docx_path))
    xml = z.read("word/document.xml").decode("utf-8")
    out: list[Para] = []
    for i, m in enumerate(_P_RE.finditer(xml)):
        chunk = m.group(0)
        st = _STYLE_RE.search(chunk)
        style = st.group(1) if st else ""
        hm = _HEADING_RE.match(style)
        level = int(hm.group(1)) if hm else 0
        txt = re.sub(r"[ \t\u00a0]+", " ", _para_text(chunk)).strip()
        txt = txt.replace("\u200b", "")
        out.append(Para(level=level, text=txt, index=i))
    return out


# --------------------------------------------------------------------- Q/A ----

_ANSWER_START_RE = re.compile(r"^\s*(?:ج\s*[:ـ\-–._،\u060C\s]|جواب\s*[:ـ\-–._\s]|پاسخ\s*[:ـ\-–._\s])")
_TITLE_STAR_RE = re.compile(r"^\*+")
# عنوان‌های جداکننده مثل «برای انتقال به بخش دیگر» — سؤال نیستند
_NON_QA_TITLES = {"برای انتقال به بخش دیگر"}

# ارجاع‌های داخل متن پرسش/پاسخ → یال به کتاب اصلی (رسالۀ مناسک حج)
_REF_PATTERNS = [
    ("m_short", re.compile(r"(?<![\u06F0-\u06FF9A-Za-z])م\s*(\d{1,4})(?![\u06F0-\u06FF\d])")),
    ("monasesk", re.compile(r"مناسک\s*(\d{1,4})")),
    ("monasesk_pre", re.compile(r"(?<![\d\u06F0-\u06FF])(\d{1,4})\s*مناسک")),
    ("bracket", re.compile(r"\[(\d{1,4})\]")),
    ("issue_list", re.compile(r"مسائل?\s*([\d\u06F0-\u06FF\s و،]+?)از\s*مناسک")),
]
_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _extract_refs(text: str) -> list[dict]:
    # توجه: «39 مناسک» / «[92]» ممکن است شمارۀ صفحۀ چاپی باشد نه شمارۀ مسأله؛
    # همه validated=False می‌مانند تا انسان تأیید کند (QC بند ۱۱ + CSV بازبینی).
    refs: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for kind, pat in _REF_PATTERNS:
        for m in pat.finditer(text):
            if kind == "issue_list":
                for num in re.findall(r"\d{1,4}", m.group(1).translate(_FA_DIGITS)):
                    t = int(num)
                    if (kind, t) not in seen and 1 <= t <= 1143:
                        seen.add((kind, t))
                        refs.append({"kind": kind, "target": str(t),
                                     "surface": m.group(0).strip(), "validated": False})
                continue
            raw = m.group(1).translate(_FA_DIGITS)
            t = int(raw)
            if (kind, t) not in seen and 1 <= t <= 1143:
                seen.add((kind, t))
                s = m.group(0).strip()
                refs.append({"kind": kind, "target": str(t), "surface": s,
                             "validated": False})
    return refs


@dataclass(slots=True)
class QABlock:
    doc_key: str
    doc_id: str
    doc_label: str
    source_file: str
    path: list[str]            # سطوح ۱..۵ (بدون عنوان خودِ سؤال)
    title: str                 # متن Heading6 (تمیزشده از `*`)
    title_raw: str
    question: str
    answer: str
    refs: list[dict] = field(default_factory=list)
    needs_review: list[str] = field(default_factory=list)
    para_start: int = -1
    para_end: int = -1
    ord_in_doc: int = 0


def _clean_title(t: str) -> str:
    t = _TITLE_STAR_RE.sub("", t).strip()
    return t


def extract_qa_blocks(docx_path: str | Path) -> list[QABlock]:
    docx_path = Path(docx_path)
    meta = DOC_META.get(docx_path.name)
    if meta is None:
        raise ValueError(f"فایل docx ناشناخته: {docx_path.name}")
    paras = iter_paragraphs(docx_path)

    blocks: list[QABlock] = []
    path_stack: dict[int, str] = {}
    cur: QABlock | None = None
    mode = ""  # "" | "q_open" | "collecting"
    ord_in_doc = 0

    def close(cur_block: QABlock | None) -> None:
        nonlocal mode
        if cur_block is None:
            return
        if cur_block.question or cur_block.answer:
            blocks.append(cur_block)
        mode = ""

    for p in paras:
        if p.level in (1, 2, 3, 4, 5):
            close(cur)
            cur = None
            if p.text:
                path_stack[p.level] = p.text
                for deeper in [k for k in path_stack if k > p.level]:
                    del path_stack[deeper]
            continue
        if p.level == 6:
            close(cur)
            cur = None
            title = _clean_title(p.text)
            if not title or title in _NON_QA_TITLES:
                continue
            ord_in_doc += 1
            cur = QABlock(
                doc_key=meta["doc_key"], doc_id=meta["doc_id"], doc_label=meta["label"],
                source_file=docx_path.name,
                path=[path_stack[k] for k in sorted(path_stack)],
                title=title, title_raw=p.text,
                question="", answer="",
                para_start=p.index, para_end=p.index,
                ord_in_doc=ord_in_doc,
            )
            mode = "q_open"
            continue
        # پاراگراف متن عادی
        if not p.text:
            continue
        if cur is None:
            continue  # متن پیش از نخستین Heading6 (مقدمه) → خارج از چانک
        cur.para_end = p.index
        if mode == "q_open":
            if _ANSWER_START_RE.match(p.text):
                # سؤال حذف‌شده: همین را پاسخ می‌گیریم و flag می‌زنیم
                cur.answer = p.text
                cur.needs_review.append("missing_question")
            else:
                cur.question = p.text
            mode = "collecting"
        else:
            cur.answer = (cur.answer + "\n" + p.text).strip()

    close(cur)

    for b in blocks:
        if not b.question:
            b.needs_review.append("missing_question")
        elif not b.question.rstrip().endswith(("؟", "?", "؟\"")) and "?" not in b.question:
            b.needs_review.append("question_not_marked")
        if not b.answer:
            b.needs_review.append("missing_answer")
        elif not _ANSWER_START_RE.match(b.answer):
            b.needs_review.append("answer_unmarked")
        b.title = re.sub(r"\s*\[\d{1,4}\]\s*", " ", b.title).strip() or b.title
        b.refs = _extract_refs((b.question or "") + " " + (b.answer or ""))

    return blocks


def extract_all(root: str | Path) -> list[QABlock]:
    root = Path(root)
    out: list[QABlock] = []
    for name in DOC_META:
        p = root / name
        if p.exists():
            out.extend(extract_qa_blocks(p))
    return out
