# -*- coding: utf-8 -*-
"""ساخت چانک‌های «سؤال‌وجواب» (docx) و چانک‌های «پرسش» (ایندکس‌شدۀ جدا).

دو kind جدید، هر دو با schema c1 سازگار (فیلدهای مشترک یکسان ⇒ هیچ کد
بازیابی لازم نیست schema جدید بفهمد):

  chunk_kind="qa"       یک چانک برای هر جفت سؤال+پاسخ؛ مثل بچۀ <M> با هدرِ مسیر.
  chunk_kind="question" خودِ پرسش به‌عنوان سند مستقلِ بازیابی (لفظی+عصبی+dense)
                        با parent_chunk_id → چانک qa یا مسألۀ والد.
                        پرسش‌های مصنوعی فاز ۳ هم به همین شکل ایندکس می‌شوند.

سیاست متن (تصویب‌شده): چانک پرسش = عنوان + متن پرسش، **بدون پاسخ**؛
پاسخ فقط در چانک qa والد است و سرویس هنگام بازیابی roll-up می‌کند.
"""

from __future__ import annotations

from typing import Any

from .chunk import HEADER_SEP, ENCODING_NAME, n_tokens
from .extract_docx import QABlock
from .normalize import DEFAULT_CONFIG, NormalizeConfig, normalize_block, normalize_title


def _qa_header(doc_label: str, path: list[str], title: str) -> str:
    parts = [doc_label] + [normalize_title(p)[0] or p for p in path if p] + \
            [normalize_title(title)[0] or title]
    return HEADER_SEP.join(dict.fromkeys([p for p in parts if p]))


def _with_header(header: str, body: str) -> str:
    return f"[{header}]\n{body}"


def build_qa_record(b: QABlock, index: int, cfg: NormalizeConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """چانک qa: پرسش+پاسخ با هدرِ مسیر، سه نسخۀ متن (نرمال‌ساز n4)."""
    body_display = f"پرسش: {b.question}\nپاسخ: {b.answer}".strip()
    res = normalize_block(body_display, cfg=cfg)
    header = _qa_header(b.doc_label, b.path, b.title)
    header_embed = normalize_block(header, cfg=cfg).embed
    header_norm = normalize_block(header, cfg=cfg).norm

    path_clean = [normalize_title(p)[0] or p for p in b.path]
    path_string = HEADER_SEP.join([p for p in path_clean if p])
    title_clean = normalize_title(b.title)[0] or b.title

    text_display = _with_header(header, res.display)
    q_rec = {
        "chunk_id": f"qa:{b.doc_key}:{b.ord_in_doc}",
        "chunk_kind": "qa",
        "doc_id": b.doc_id,
        "schema_version": "c1",

        "internal_id": f"{b.doc_key}-{b.ord_in_doc}",
        "issue_no": None,
        "has_official_id": False,
        "id_origin": "docx",
        "m_id_attr": None,

        "path": path_clean,
        "path_string": path_string,
        "path_raw": b.path,
        "depth": len([p for p in path_clean if p]),
        "title": title_clean,
        "title_raw": b.title_raw,
        "doc_label": b.doc_label,
        "doc_index": 100_000 + index,

        "parent_chunk_id": f"qa:{b.doc_key}:sec:{path_string}" if path_string else f"qa:{b.doc_key}",
        "sibling_count": 1,
        "sibling_pos": 1,

        "header_text": header,
        "text_display": text_display,
        "text_embed": _with_header(header_embed, res.embed),
        "text_norm": _with_header(header_norm, res.norm),
        "header_included": True,
        "arabic_text": None,
        "arabic_text_normalized": None,
        "n_arabic_segments": 0,

        "question_text": b.question,
        "answer_text": b.answer,
        "refs": b.refs,
        "citations": [],
        "footnotes": [],

        "source_file": b.source_file,
        "xpath": f"docx:para[{b.para_start}..{b.para_end}]",
        "char_start": None,
        "char_end": None,
        "n_lines": 2,

        "n_chars": len(text_display),
        "n_body_chars": len(res.display),
        "n_header_chars": len(header),
        "n_tokens": n_tokens(text_display),
        "n_tokens_body": n_tokens(res.display),
        "token_encoding": ENCODING_NAME,

        "normalize_config_version": res.config_version,
        "honorifics": res.honorifics,
        "quote_flags": res.quote_flags,
        "template_id": None,
        "normalize_notes": res.notes,

        "synthetic_questions": [],
        "qa_needs_review": b.needs_review,
    }
    return q_rec


def build_question_record(question: str, header: str, parent_chunk_id: str,
                          chunk_id: str, doc_id: str, *, source: str,
                          style: str | None = None, validated: bool = False,
                          title: str | None = None, path_string: str | None = None,
                          source_file: str | None = None,
                          cfg: NormalizeConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """چانک «پرسش» (فقط پرسش؛ بدون پاسخ) — سند بازیابی مستقل."""
    from .normalize import normalize_title

    res = normalize_block(question, cfg=cfg)
    header_norm = normalize_block(header, cfg=cfg).norm
    header_embed = normalize_block(header, cfg=cfg).embed
    return {
        "chunk_id": chunk_id,
        "chunk_kind": "question",
        "doc_id": doc_id,
        "schema_version": "c1",

        "internal_id": chunk_id.split(":", 2)[-1],
        "issue_no": None,
        "has_official_id": False,
        "id_origin": source,
        "question_source": source,       # docx | synthetic
        "question_style": style,
        "validated": validated,

        "path": [],
        "path_string": path_string or "",
        "depth": 0,
        "title": title or question[:80],
        "doc_index": None,

        "parent_chunk_id": parent_chunk_id,

        "header_text": header,
        "text_display": _with_header(header, res.display),
        "text_embed": _with_header(header_embed, res.embed),
        "text_norm": _with_header(header_norm, res.norm),
        "header_included": True,

        "question_text": question,

        "refs": [],
        "citations": [],
        "footnotes": [],
        "synthetic_questions": [],

        "source_file": source_file,
        "n_chars": len(res.display),
        "n_tokens": n_tokens(res.display),
        "token_encoding": ENCODING_NAME,
        "normalize_config_version": res.config_version,
    }


def qa_question_records(qa_rec: dict[str, Any], b: QABlock,
                        cfg: NormalizeConfig = DEFAULT_CONFIG) -> list[dict[str, Any]]:
    """برای هر qa دو پرسش ایندکس می‌شود: عنوانِ تیتر + متنِ پرسش.

    عنوان‌های کوتاه گاه مبهم‌اند؛ هدرِ مسیر کنارشان گذاشته می‌شود
    (تصویب‌شده: عنوان + سؤال، بدون پاسخ).
    """
    out = []
    header = qa_rec["header_text"]
    if b.question:
        out.append(build_question_record(
            b.question, header, qa_rec["chunk_id"],
            f"qq:{b.doc_key}:{b.ord_in_doc}", qa_rec["doc_id"],
            source="docx", title=qa_rec["title"], path_string=qa_rec["path_string"],
            source_file=qa_rec["source_file"], cfg=cfg,
        ))
    return out


def synthetic_question_records(issue_rec: dict[str, Any]) -> list[dict[str, Any]]:
    """پرسش‌های مصنوعی فاز ۳ (که فقط payload بودند) → چانک‌های قابل‌جست‌وجو."""
    out = []
    for i, q in enumerate(issue_rec.get("synthetic_questions") or []):
        text = (q.get("question") or "").strip()
        if not text:
            continue
        out.append(build_question_record(
            text, issue_rec["header_text"], issue_rec["chunk_id"],
            f"qq:m:{issue_rec['internal_id']}:{i}", issue_rec["doc_id"],
            source="synthetic", style=q.get("style"),
            validated=bool(q.get("validated")),
            title=issue_rec.get("title"), path_string=issue_rec.get("path_string"),
            source_file="questions.jsonl",
        ))
    return out


def qa_parent_records(qa_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """والدهای ساختاریِ بخش‌های docx (تیترهای ۱..۵) — مثل parents.jsonl کتاب."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in qa_records:
        groups.setdefault(r["parent_chunk_id"], []).append(r)
    out: list[dict[str, Any]] = []
    for pid, members in groups.items():
        first = members[0]
        out.append({
            "chunk_id": pid,
            "chunk_kind": "parent",
            "doc_id": first["doc_id"],
            "schema_version": "c1",
            "path_string": first["path_string"],
            "path": first["path"],
            "depth": first["depth"],
            "title": first["path"][-1] if first["path"] else first["doc_label"],
            "child_ids": [m["chunk_id"] for m in members],
            "child_issue_nos": [None] * len(members),
            "child_titles": [m["title"] for m in members],
            "text_display": None,
            "summary": None,
            "summary_status": "not_built",
            "n_children": len(members),
            "n_chars": 0,
            "n_tokens": None,
            "normalize_config_version": first["normalize_config_version"],
        })
    return out
