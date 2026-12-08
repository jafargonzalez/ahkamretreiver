# -*- coding: utf-8 -*-
"""ساخت رکورد «مسأله» (لایۀ بازیابی) از بلوک‌های استخراج‌شده.

قالبِ تأییدشده: یک چانک child برای هر `<M>`، با هدرِ کاملِ مسیر موضوعی چسبانده‌شده
به اول متن، سه نسخۀ متن، و متادیتای ساختاریِ قطعی در کنار فیلدهای regex که
«پیشنهاد» هستند (`suggested` + `validated: false`).

ساختار چانک طوری است که بعداً بتوان بدون تغییر schema اضافه کرد:
  * `parent_chunk_id` به یک والدِ ساختاری (SS) اشاره می‌کند؛ خلاصه‌سازی والد **ساخته نشده**
  * `synthetic_questions[]` فیلدی جداست تا در بازیابی واژگانی بتوان وزنِ مستقل داد
  * چانک «چرخۀ مناسک»، Router، MMR و ایندکس عربی جدا ساخته نشده‌اند
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .extract import RawBlock
from .facets import Facets, extract_facets
from .normalize import DEFAULT_CONFIG, NormalizeConfig, NormalizeResult, normalize_block, normalize_title

CHUNK_SCHEMA_VERSION = "c1"
BOOK_TITLE = "مناسک حج"
HEADER_SEP = " › "
ENCODING_NAME = "o200k_base"


# ------------------------------------------------------------------ header ----

def build_header(path: list[str], title: str) -> str:
    """هدرِ مسیر موضوعی، از کتاب تا خودِ تیترِ مسأله."""
    parts = [BOOK_TITLE] + [p for p in path if p]
    if title and (not parts or parts[-1] != title):
        parts.append(title)
    # تیترها گاه فاصلۀ اضافی دارند؛ فقط تیتر نرمال می‌شود، متن نه
    parts = [normalize_title(p)[0] or p for p in parts]
    seen: list[str] = []
    for p in parts:
        if p and (not seen or seen[-1] != p):
            seen.append(p)
    return HEADER_SEP.join(seen)


def with_header(header: str, body: str) -> str:
    return f"[{header}]\n{body}"


# ------------------------------------------------------------------- ids ----

def internal_id(block: RawBlock, synthetic_seq: int) -> str:
    """شناسۀ درونی: برای همه مسأله‌ها هست؛ برای سه بی‌ID از شمارۀ مصنوعی.

    پیشوند `nid-` عمداً متفاوت است تا هرگز با شمارۀ رسمیِ مسأله اشتباه نشود.
    """
    return block.m_id if block.has_id else f"nid-{synthetic_seq}"


# ---------------------------------------------------------------- record ----

@dataclass(slots=True)
class Chunk:
    record: dict[str, Any]
    block: RawBlock
    result: NormalizeResult
    facets: Facets


def _enc():
    try:
        import tiktoken
        return tiktoken.get_encoding(ENCODING_NAME)
    except Exception:  # pragma: no cover - tiktoken اختیاری است
        return None


_ENCODER = None


def n_tokens(text: str) -> int | None:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = _enc() or False
    if not _ENCODER:
        return None
    return len(_ENCODER.encode(text))


def chapter_order(index: int) -> dict[str, Any]:
    """ترتیبِ سند (برای «مسألۀ بعد» و هم‌خانواده‌ها).

    توجه: این dict **بعد از** `path_string` در رکورد گستر می‌شود، پس هر کلیدی که
    اینجا بگذارید مقدارِ نرمال‌شدۀ همان فیلد را از بین می‌برد. `path_string`
    عمداً اینجا نیست.
    """
    return {"doc_index": index}


def build_chunk(block: RawBlock, index: int, synthetic_seq: int,
                cfg: NormalizeConfig = DEFAULT_CONFIG,
                siblings: int = 1, sibling_pos: int = 1) -> Chunk:
    ar_text = " ".join(block.ar_texts) if block.ar_texts else None
    res = normalize_block(block.display_text, ar_text, cfg=cfg,
                          ar_segments=list(block.ar_texts))
    title_clean, title_ordinal = normalize_title(block.title)
    # تیترِ مسأله گاهی آخرین سطحِ `path` خودش است؛ **یک** بار حذف می‌شود (نه بیشتر،
    # وگرنه سطوح تکراریِ مشروعِ مسیر از بین می‌روند و `depth` غلط می‌شود).
    head_path = list(block.path)
    if head_path and head_path[-1] == block.title:
        head_path.pop()
    header = build_header(head_path, block.title)
    path_clean = [normalize_title(p)[0] or p for p in block.path]
    if path_clean and block.title and normalize_title(path_clean[-1])[0] == title_clean:
        path_clean.pop()
    path_string = HEADER_SEP.join(path_clean)

    header_embed = normalize_block(header, cfg=cfg).embed
    header_norm = normalize_block(header, cfg=cfg).norm

    text_display = with_header(header, res.display)
    text_embed = with_header(header_embed, res.embed)
    text_norm = with_header(header_norm, res.norm)

    iid = internal_id(block, synthetic_seq)
    facets = extract_facets(res.display, res.embed, path_string + HEADER_SEP + block.title,
                            has_arabic=bool(block.ar_texts), lines=block.lines)

    official = int(block.m_id) if block.has_id and block.m_id and block.m_id.isdigit() else None
    if official is not None and facets.self_issue_no_in_text not in (None, official):
        facets.needs_review.append("self_issue_number_mismatch")

    rec: dict[str, Any] = {
        "chunk_id": f"manasek:m:{iid}",
        "chunk_kind": "issue",
        "doc_id": "manasek-haj/v1",
        "schema_version": CHUNK_SCHEMA_VERSION,

        # ---- شناسهها -------------------------------------------------------
        "internal_id": iid,
        "issue_no": official,                    # null برای سه مسألۀ بی‌شماره
        "has_official_id": block.has_id,
        "id_origin": "official" if block.has_id else "synthetic",
        "m_id_attr": block.m_id,

        # ---- سلسلۀ مراتب ---------------------------------------------------
        "path": path_clean,
        "path_string": path_string,
        "path_raw": block.path,
        "lv1": path_clean[0] if len(path_clean) > 0 else None,
        "lv2": path_clean[1] if len(path_clean) > 1 else None,
        "lv3": path_clean[2] if len(path_clean) > 2 else None,
        "lv4": path_clean[3] if len(path_clean) > 3 else None,
        "lv5": path_clean[4] if len(path_clean) > 4 else None,
        "lv6": path_clean[5] if len(path_clean) > 5 else None,
        "depth": len(path_clean),
        "title": title_clean,
        "title_raw": block.title,
        "title_ordinal": title_ordinal,
        **chapter_order(index),

        # ---- والد ----------------------------------------------------------
        "parent_chunk_id": f"manasek:ss:{path_string}" if path_string else "manasek:book",
        "sibling_count": siblings,
        "sibling_pos": sibling_pos,

        # ---- متن -----------------------------------------------------------
        "header_text": header,
        "text_display": text_display,
        "text_embed": text_embed,
        "text_norm": text_norm,
        "header_included": True,
        "arabic_text": res.ar_display,            # اعراب و حروف دست‌نخورده
        "arabic_text_normalized": res.ar_embed,
        "n_arabic_segments": len(block.ar_texts),

        # ---- ارجاعات (از XML، غیر regex) ----------------------------------
        "refs": [{"target": r.target, "surface": r.surface, "kind": r.kind,
                  "context": r.context} for r in block.refs],
        "citations": [{"source": c.source, "raw": c.raw, "volume": c.volume,
                       "page": c.page, "item": c.item, "kind": c.kind}
                      for c in block.citations],
        "footnotes": list(block.footnote_texts),

        # ---- provenance ----------------------------------------------------
        "source_file": block.source_file,
        "xpath": block.xpath,
        "char_start": block.char_start,
        "char_end": block.char_end,
        "n_lines": len(block.lines),

        # ---- اندازه --------------------------------------------------------
        "n_chars": len(text_display),
        "n_body_chars": len(res.display),
        "n_header_chars": len(header),
        "n_tokens": n_tokens(text_display),
        "n_tokens_body": n_tokens(res.display),
        "token_encoding": ENCODING_NAME if _ENCODER else None,

        # ---- نرمال‌سازی ----------------------------------------------------
        "normalize_config_version": res.config_version,
        "honorifics": res.honorifics,
        "quote_flags": res.quote_flags,
        "template_id": res.template_id,
        "normalize_notes": res.notes,

        # ---- فیلدهای پیشنهادی (تأییدنشده) --------------------------------
        "suggested": facets.to_dict(),

        # ---- پرسش‌های مصنوعی: فیلد جدا، وزن‌پذیر مستقل در بازیابی ----------
        "synthetic_questions": [],

        # ---- مرحلۀ ۴ صریحاً ساخته نشد؛ فقط جای آن رزرو شده ----------------
        "deferred": {
            "ritual_cycle_chunk": "not_built",
            "parent_summary": "not_built",
            "router": "not_built",
            "mmr": "not_built",
            "retrieval_ref_graph_expansion": "not_built",
            "separate_arabic_index": "not_built",
        },
    }
    return Chunk(record=rec, block=block, result=res, facets=facets)


# ---------------------------------------------------------------- parents ----

def build_parents(chunks: list[Chunk]) -> list[dict[str, Any]]:
    """والدهای ساختاری (SS) — فقط فهرست فرزندان و متن خامِ الحاقی.

    هیچ خلاصه‌سازی‌ای انجام نمی‌شود (مرحلۀ ۴ تعویق افتاده). `summary: null`.
    """
    groups: dict[str, list[Chunk]] = {}
    for ch in chunks:
        groups.setdefault(ch.record["parent_chunk_id"], []).append(ch)

    out: list[dict[str, Any]] = []
    for pid, members in groups.items():
        members = sorted(members, key=lambda c: c.record["doc_index"])
        first = members[0].record
        body = "\n\n".join(m.record["text_display"] for m in members)
        out.append({
            "chunk_id": pid,
            "chunk_kind": "parent",
            "doc_id": first["doc_id"],
            "schema_version": CHUNK_SCHEMA_VERSION,
            "path_string": first["path_string"],
            "path": first["path"],
            "depth": first["depth"],
            "title": first["lv6"] or first["lv5"] or first["lv4"] or first["lv3"] or first["lv2"] or first["lv1"],
            "child_ids": [m.record["chunk_id"] for m in members],
            "child_issue_nos": [m.record["issue_no"] for m in members],
            "child_titles": [m.record["title"] for m in members],
            "text_display": body,
            "summary": None,
            "summary_status": "not_built",
            "n_children": len(members),
            "n_chars": len(body),
            "n_tokens": n_tokens(body),
            "token_encoding": ENCODING_NAME if _ENCODER else None,
            "normalize_config_version": members[0].record["normalize_config_version"],
        })
    out.sort(key=lambda p: p["child_ids"][0])
    return out


# ------------------------------------------------------------------- misc ----

_ISSUE_INLINE_RE = re.compile(r"^\s*(?:مسأ?ل[هۀ]|سؤال|سوال)\s*(\d{1,4})\s*[:.\-]\s*")


def strip_leading_issue_number(text: str) -> tuple[str, int | None]:
    """اگر متن با «مسأله ۱۲:» شروع شود، شماره را برمی‌گرداند (متن دست نمی‌خورد)."""
    m = _ISSUE_INLINE_RE.match(text)
    if not m:
        return text, None
    return text[m.end():], int(m.group(1))
