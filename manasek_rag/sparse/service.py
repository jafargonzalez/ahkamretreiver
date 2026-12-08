"""لایه سرویس: ساخت بردارها و بازیابی برای همه روش‌های Sparse.

این ماژول تنها نقطۀ تماس FastAPI با منطق است:
- build_method(method): ساخت بردارهای سندی یک روش + ذخیره در Qdrant.
- retrieve(query, method, top_k): رمزگذاری پرس‌وجو با همان روش و جست‌وجو.
- start_build/task_status: کارهای پس‌زمینه‌ای با گزارش پیشرفت.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid

from . import store
from .config import (
    ALL_METHODS,
    DENSE_METHODS,
    DOC_VECTOR_OF,
    LEXICAL_METHODS,
    SPARSE_TEXT_FIELD,
)
from .dense import DenseEncoder
from .lexical import LEX_STATS_PATH, LexicalBuilder, RM3Encoder
from .neural import NeuralSparseEncoder

# ---------- رجیستری کارهای پس‌زمینه ----------
_tasks: dict[str, dict] = {}
_tasks_lock = threading.Lock()

_builder: LexicalBuilder | None = None
_builder_lock = threading.Lock()
_neural: NeuralSparseEncoder | None = None
_dense: dict[str, DenseEncoder] = {}
_dense_lock = threading.Lock()


def get_builder() -> LexicalBuilder:
    global _builder
    with _builder_lock:
        if _builder is None:
            _builder = LexicalBuilder()
        return _builder


def get_neural() -> NeuralSparseEncoder:
    global _neural
    if _neural is None:
        _neural = NeuralSparseEncoder()
    return _neural


def get_dense(method: str) -> DenseEncoder:
    with _dense_lock:
        enc = _dense.get(method)
        if enc is None:
            enc = DenseEncoder(method)
            _dense[method] = enc
        return enc


# ---------- پیشرفت کارها ----------
def _set_progress(task_id: str | None, **kw) -> None:
    if task_id is None:
        return
    with _tasks_lock:
        _tasks.setdefault(task_id, {}).update(kw)


def _task_started(task_id: str | None) -> float:
    with _tasks_lock:
        return _tasks.get(task_id, {}).get("started", time.time())


def start_build(method: str) -> str:
    """یک کار ساخت پس‌زمینه‌ای شروع می‌کند و task_id برمی‌گرداند."""
    task_id = uuid.uuid4().hex[:12]
    with _tasks_lock:
        _tasks[task_id] = {
            "method": method,
            "status": "running",
            "stage": "queued",
            "done": 0,
            "total": 0,
            "started": time.time(),
            "error": None,
        }
    th = threading.Thread(target=build_method, args=(method, task_id), daemon=True)
    th.start()
    return task_id


def task_status(task_id: str) -> dict | None:
    with _tasks_lock:
        t = _tasks.get(task_id)
        return dict(t) if t else None


# ---------- ساخت بردارهای سندی ----------
def build_method(method: str, task_id: str | None = None) -> dict:
    """ساخت بردارهای سندی یک روش و ذخیره در Qdrant (قابل صدا زدن هم‌روند)."""
    if method not in ALL_METHODS:
        raise ValueError(f"روش ناشناخته: {method}. مجاز: {ALL_METHODS}")
    try:
        from .lexical import load_corpus

        records = load_corpus()
        texts = [r.get(SPARSE_TEXT_FIELD) or "" for r in records]
        n = len(records)
        _set_progress(task_id, total=n, stage="payload")

        # 1) payload (idempotent؛ بازنویسی همان نقاط موجود)
        store.upsert_payloads(records)
        _set_progress(task_id, done=n // 4, stage="vectors")

        # 2) بردارها
        if method in DENSE_METHODS:
            enc = get_dense(method)
            cache = enc.load_doc_cache() or {}
            todo = [r for r in records if r["chunk_id"] not in cache]

            def _dprog(done_: int, _total_: int) -> None:
                _set_progress(
                    task_id, done=len(records) - len(todo) + done_, total=len(records)
                )

            if todo:
                _set_progress(task_id, stage="dense_encode", total=len(records))
                enc.encode_docs(
                    [r.get(SPARSE_TEXT_FIELD) or "" for r in todo],
                    chunk_ids=[r["chunk_id"] for r in todo],
                    on_progress=_dprog,
                )
            cache = enc.load_doc_cache() or cache
            vectors = [cache[r["chunk_id"]] for r in records]
            _set_progress(task_id, done=(n * 3) // 4, stage="qdrant_update")
            written = store.update_dense_vectors(records, method, vectors)
            store.mark_built(method, written)
            _set_progress(
                task_id, done=n, stage="done", status="done",
                elapsed=round(time.time() - _task_started(task_id), 1),
            )
            return {"method": method, "docs": written, "status": "ok"}

        if method in LEXICAL_METHODS:
            builder = get_builder()
            if not LEX_STATS_PATH.exists():
                builder.build_stats()
            vectors = builder.doc_vectors("bm25" if method == "rm3" else method)
        else:
            enc = get_neural()
            cache = enc.load_doc_cache() or {}
            todo = [r for r in records if r["chunk_id"] not in cache]

            def _prog(done_: int, _total_: int) -> None:
                _set_progress(
                    task_id, done=len(records) - len(todo) + done_, total=len(records)
                )

            if todo:
                _set_progress(task_id, stage="neural_encode", total=len(records))
                new_vecs = enc.encode_docs(
                    [r.get(SPARSE_TEXT_FIELD) or "" for r in todo],
                    chunk_ids=[r["chunk_id"] for r in todo],
                    on_progress=_prog,
                )
                cache.update(dict(zip([r["chunk_id"] for r in todo], new_vecs)))
                enc.save_doc_cache(list(cache.keys()), [cache[c] for c in cache])
            vectors = [cache[r["chunk_id"]] for r in records]
            _set_progress(task_id, done=len(records), stage="qdrant_update")
        _set_progress(task_id, done=(n * 3) // 4, stage="qdrant_update")

        written = store.update_method_vectors(records, method, vectors)
        store.mark_built(method, written)
        _set_progress(
            task_id, done=n, stage="done", status="done",
            elapsed=round(time.time() - _task_started(task_id), 1),
        )
        return {"method": method, "docs": written, "status": "ok"}
    except Exception as exc:  # noqa: BLE001
        _set_progress(task_id, status="error", error=str(exc),
                      traceback=traceback.format_exc(limit=6))
        raise


# ---------- بازیابی ----------
class MethodNotBuiltError(RuntimeError):
    def __init__(self, method: str) -> None:
        super().__init__(
            f"بردارهای سندی روش «{method}» هنوز در Qdrant ساخته نشده است. "
            f"ابتدا POST /build با {{\"method\": \"{method}\"}} را فراخوانی کنید."
        )
        self.method = method


def _query_variants(query: str) -> list[list[str]]:
    from manasek_rag.normalize import normalize_query_variants

    from .lexical import tokenize

    return [tokenize(v) for v in normalize_query_variants(query)]


def retrieve(query: str, method: str, top_k: int = 10) -> list[dict]:
    if method not in ALL_METHODS:
        raise ValueError(f"روش ناشناخته: {method}. مجاز: {ALL_METHODS}")
    vec_name = DOC_VECTOR_OF.get(method, method)
    if not (store.is_built(method) and store.has_method_vectors(method)):
        raise MethodNotBuiltError(method)

    if method in DENSE_METHODS:
        from manasek_rag.normalize import normalize_query

        qvec = get_dense(method).encode_query(normalize_query(query))
        return store.search_dense(vec_name, qvec, top_k)

    if method in LEXICAL_METHODS:
        builder = get_builder()
        qvec = builder.encode_query(method, _query_variants(query))
        if method == "rm3":
            # RM3: یک بازیابی اولیه با BM25، سپس توسعه پرس‌وجو با بازخورد
            base_hits = store.search(vec_name, qvec, top_k=30)
            rm3 = RM3Encoder(builder, builder.stats)
            id_to_idx = {store.point_id(r["chunk_id"]): i for i, r in enumerate(builder.records)}
            fb = [id_to_idx[h["point_id"]] for h in base_hits if h["point_id"] in id_to_idx]
            qvec = rm3.expand(qvec, fb)
    else:
        from manasek_rag.normalize import normalize_query

        qvec = get_neural().encode_query(normalize_query(query))

    if not qvec:
        return []
    return store.search(vec_name, qvec, top_k)


def methods_status() -> dict:
    built = store.load_state().get("built", {})
    out = {}
    for m in ALL_METHODS:
        vec = DOC_VECTOR_OF.get(m, m)
        out[m] = {
            "built": m in built,
            "docs": built.get(vec, {}).get("docs", 0),
            "doc_vector": vec,
            "text_field": SPARSE_TEXT_FIELD,
        }
    return out
