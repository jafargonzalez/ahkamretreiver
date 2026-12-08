# -*- coding: utf-8 -*-
"""مناسک حج → RAG chunking pipeline.

ماژول‌ها
    normalize : سه نسخۀ متن (display / embed / norm) + یکدست‌سازی الفبایی
    extract   : تفسیر XML (منبع حقیقت) و استخراج «مسأله»ها با provenance
    facets    : استخراج متادیتای حوزه‌ای (regex، آفلاین و قطعی)
    chunk     : ساخت چانک‌های child/parent + شکاف هوشمند بلوک‌های بلند
    build     : CLI → data/build/chunks.jsonl، parents.jsonl، refs.jsonl، toc.json، qc.txt

نکتۀ اجرایی: کنسول PowerShell این سیستم UTF-8 نیست؛ هیچ اسکریپتی متن فارسی
چاپ نمی‌کند و همه‌چیز در فایل‌های UTF-8 زیر `data/` نوشته می‌شود.
"""

from .normalize import (
    DEFAULT_CONFIG,
    NORMALIZE_VERSION,
    NormalizeConfig,
    NormalizeResult,
    normalize_block,
    normalize_query,
    normalize_query_variants,
    normalize_title,
)

__all__ = [
    "DEFAULT_CONFIG",
    "NORMALIZE_VERSION",
    "NormalizeConfig",
    "NormalizeResult",
    "normalize_block",
    "normalize_query",
    "normalize_query_variants",
    "normalize_title",
]
