"""تنظیمات مشترک زیرساخت Sparse."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = ROOT / "data" / "build" / "chunks.jsonl"
STATE_PATH = ROOT / "data" / "build" / "sparse_state.json"
NEURAL_CACHE_PATH = ROOT / "data" / "build" / "sparse_neural_docs.json"

# فیلد متنی ورودی تمام روش‌های Sparse (از داده‌های واقعی پروژه؛ ببینید
# docs/manasek_chunking_plan.md جدول «دو متن در کنار هم» و
# docs/manasek_final_report.md بخش بازیابی).
SPARSE_TEXT_FIELD = "text_norm"

# 127.0.0.1 نه localhost: روی ویندوز localhost اول به ::1 (IPv6) resolve می‌شود،
# connect شکست می‌خورد و بعد از ~2s به IPv4 برمی‌گردد؛ هر اتصال تازه این
# تأخیر را دوباره می‌خرید (ریتریور ~10s می‌شد).
QDRANT_URL = "http://127.0.0.1:6333"
QDRANT_COLLECTION = "manasek_sparse"

# روش‌های مجاز (نام Named Vector در Qdrant == نام روش)
LEXICAL_METHODS = ["tfidf", "bm25", "bm25plus", "bm25l", "bm25f", "rm3"]

# ---------- مدل‌های Dense (Sentence-Transformer) ----------
# توجه: Hakim (MCINext/Hakim) عمداً ثبت نشده؛ وزن‌های آن انتشار نیافته
# (closed-weight) — مخزن HF فقط README دارد و API آن هم قطع شده است.
DENSE_SPECS = {
    "tooka": {
        "model_id": "PartAI/Tooka-SBERT-V2-Small",
        "dir": "Tooka-SBERT-V2-Small",
        "dim": 768,
        # پیشوندهای نامتقارن رسمی کارت مدل (retrieval):
        "query_prefix": "سوال: ",
        "doc_prefix": "متن: ",
        "max_seq": 512,
    },
    "jina_v5_small": {
        "model_id": "jinaai/jina-embeddings-v5-text-small-retrieval",
        "dir": "jina-embeddings-v5-text-small-retrieval",
        "dim": 1024,
        "query_prefix": "Query: ",
        "doc_prefix": "Document: ",
        "max_seq": 4096,  # سقف مدل 32k است؛ برای سرعت CPU همین کافی است
        "float32": True,  # روی CPU، bf16 کند است (هشدار خود transformers)
    },
}
DENSE_METHODS = list(DENSE_SPECS)
DENSE_DIMS = {m: s["dim"] for m, s in DENSE_SPECS.items()}

SPARSE_VECTOR_METHODS = LEXICAL_METHODS + ["neural"]
ALL_METHODS = SPARSE_VECTOR_METHODS + DENSE_METHODS

# روش‌های dense فقط در حالت عادی‌شده (cosine==Dot) معنا دارند
DENSE_CACHE_TMPL = "dense_cache_{method}.json"

# ---------- Reranker (Cross-Encoder) ----------
# Qwen3-Reranker-0.6B: مدل causal LM که نمرۀ relevance = P(«yes») روی توکن
# پاسخ در قالب instruction/inquiry/document است (رسم رسمی کارت مدل).
# فقط روی نتایج نهاییِ بازیابی اعمال می‌شود (نامزد → ریرنکر → top_k).
RERANKER_SPEC = {
    "model_id": "Qwen/Qwen3-Reranker-0.6B",
    "dir": "Qwen3-Reranker-0.6B",
    "max_len": 2048,        # سقف توکن query+doc (روی CPU کوتاه‌تر = سریع‌تر)
}
# چند نامزد اول وارد ریرانکر شود (هر نامزد ≈ یک forward روی 0.6B — روی CPU
# هر نامزد ~0.3-0.8s؛ ۲۰ نامزد ~۱۰-۱۵s). بقیه با همان رتبۀ بازیابی می‌مانند.
RERANK_CANDIDATES_DEFAULT = 20

# ---------- MMR (تنوع‌بخشی قبل از ریرانکر) ----------
# Maximal Marginal Relevance: λ·rel(d) − (1−λ)·max sim(d، انتخاب‌شده‌ها).
# شباهت متن‌ها با Jaccard روی توکن‌های text_norm (بدون مدل اضافه، همیشه در دسترس).
MMR_LAMBDA_DEFAULT = 0.7    # ۱ = فقط relevance (بی‌اثر)، ۰ = فقط تنوع


def dense_cache_path(method: str) -> Path:
    return ROOT / "data" / "build" / DENSE_CACHE_TMPL.format(method=method)

# rm3 بردار سندی مستقل ندارد؛ روی بردار سندی bm25 سوار می‌شود
# (RM3 یک روش توسعه پرس‌وجو روی BM25 است).
DOC_VECTOR_OF = {"rm3": "bm25"}

# نام نمایشی در UI؛ کلید متد در Qdrant/API ثابت می‌ماند.
# neural == مدل opensearch-neural-sparse-encoding-multilingual-v1
# (همان OpenSearch Multilingual SPLADE؛ چندزبانه روی MIRACL فاین‌تیون شده).
METHOD_LABELS = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "bm25plus": "BM25+",
    "bm25l": "BM25L",
    "bm25f": "BM25F",
    "rm3": "RM3",
    "neural": "OpenSearch Multilingual SPLADE",
    "tooka": "Tooka-SBERT V2 Small (Dense)",
    "jina_v5_small": "Jina v5 Small Retrieval (Dense)",
    "qwen3_reranker": "Qwen3-Reranker-0.6B (Cross-Encoder)",
}

API_PORT = 8090
