"""زیرساخت Sparse Retrieval (Qdrant + FastAPI) برای مجموعه‌چانک‌های مناسک.

فیلد متنی ورودی همه روش‌های Sparse: ``text_norm`` (همان فیلدی که در طرح
پروژه به‌عنوان نسخۀ «BM25 / dedupe / کلیدواژه» تعیین شده — ببینید
docs/manasek_chunking_plan.md). هیچ بردار Dense در این بسته تولید یا
ذخیره نمی‌شود.
"""
