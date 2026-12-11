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
    RERANK_CANDIDATES_DEFAULT,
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


def _rollup_questions(hits: list[dict], top_k: int) -> list[dict]:
    """چانک «پرسش» که مچ شود، والدش (qa/issue) نمایش داده می‌شود.

    متن پرسشِ مچ‌شده در `matched_question` می‌ماند (برچسب «سؤال» در UI) و
    امتیاز والد = حداکثر امتیاز پرسش/والدش. اگر هم پرسش و هم والدش در نتایج
    باشند، یک ردیف می‌ماند.
    """
    from . import store

    want_parents = {h["metadata"].get("parent_chunk_id")
                    for h in hits
                    if h.get("metadata", {}).get("chunk_kind") == "question"}
    want_parents.discard(None)
    by_id: dict[str, dict] = {h["chunk_id"]: h for h in hits}
    if want_parents:
        missing = [p for p in want_parents if p not in by_id]
        if missing:
            for rec in store.fetch_by_chunk_ids(missing):
                by_id[rec["chunk_id"]] = {
                    "rank": None, "score": None,
                    "chunk_id": rec["chunk_id"], "point_id": None,
                    "text": rec.get("text_display") or rec.get("text_norm"),
                    "metadata": rec,
                }

    merged: dict[str, dict] = {}
    for h in hits:
        md = h.get("metadata", {})
        if md.get("chunk_kind") == "question":
            target = h["metadata"].get("parent_chunk_id") or h["chunk_id"]
            row = merged.setdefault(target, dict(by_id.get(target, h)))
            row["score"] = max(filter(None, [row.get("score"), h.get("score")]), default=h.get("score"))
            prev = row.get("matched_questions") or []
            q = md.get("question_text") or (h.get("text") or "")[:120]
            if q and q not in [m["question"] for m in prev]:
                prev.append({"question": q, "score": h.get("score"),
                             "source": md.get("question_source")})
            row["matched_questions"] = prev
        else:
            row = merged.setdefault(h["chunk_id"], dict(h))
            if row is not h:
                row["score"] = max(filter(None, [row.get("score"), h.get("score")]),
                                   default=h.get("score"))

    out = sorted(merged.values(),
                 key=lambda r: (r.get("score") if r.get("score") is not None else -1e9),
                 reverse=True)[:top_k]
    for rank, r in enumerate(out, start=1):
        r["rank"] = rank
    return out


def retrieve(query: str, method: str, top_k: int = 10,
             scope: str | None = None, *,
             rerank: bool = False, rerank_candidates: int | None = None,
             mmr: bool = False, mmr_lambda: float | None = None) -> list[dict]:
    """بازیابی. `scope`: None=خودکار (سؤال→والد)، 'chunks'=فقط چانک (مسأله/qa)،
    'questions'=فقط رکوردهای سؤال (بدون roll-up).

    `rerank`: پنجرۀ `rerank_candidates` نامزد اول با Qwen3-Reranker-0.6B
    بازمرتب می‌شود. `mmr`: تنوع‌بخشی MMR قبل از ریرانکر. ترتیب pipeline:
    بازیابی ← MMR ← ریرانکر ← top_k.
    """
    if method not in ALL_METHODS:
        raise ValueError(f"روش ناشناخته: {method}. مجاز: {ALL_METHODS}")
    kind_filter = {"chunks": ["issue", "qa"], "questions": ["question"]}.get(scope or "")
    rollup = scope in (None, "", "auto")
    vec_name = DOC_VECTOR_OF.get(method, method)
    if not (store.is_built(method) and store.has_method_vectors(method)):
        raise MethodNotBuiltError(method)

    post = rerank or mmr
    pool = max(top_k * 2, top_k + 5)
    if rerank:
        pool = max(pool, int(rerank_candidates or RERANK_CANDIDATES_DEFAULT) + 5)

    if method in DENSE_METHODS:
        from manasek_rag.normalize import normalize_query

        qvec = get_dense(method).encode_query(normalize_query(query))
        dense_raw = store.search_dense(vec_name, qvec, pool, kind_filter)
        if not rollup:
            return _post_process(query, dense_raw, top_k, rerank=rerank,
                                 rerank_candidates=rerank_candidates,
                                 mmr=mmr, mmr_lambda=mmr_lambda)
        rows = _rollup_questions(dense_raw, pool if post else top_k)
        return _post_process(query, rows, top_k, rerank=rerank,
                             rerank_candidates=rerank_candidates,
                             mmr=mmr, mmr_lambda=mmr_lambda)
    if method in LEXICAL_METHODS:
        builder = get_builder()
        qvec = builder.encode_query(method, _query_variants(query))
        if method == "rm3":
            # RM3: یک بازیابی اولیه با BM25، سپس توسعه پرس‌وجو با بازخورد
            base_hits = store.search(vec_name, qvec, top_k=30, kind_filter=kind_filter)
            rm3 = RM3Encoder(builder, builder.stats)
            id_to_idx = {store.point_id(r["chunk_id"]): i for i, r in enumerate(builder.records)}
            fb = [id_to_idx[h["point_id"]] for h in base_hits if h["point_id"] in id_to_idx]
            qvec = rm3.expand(qvec, fb)
    else:
        from manasek_rag.normalize import normalize_query

        qvec = get_neural().encode_query(normalize_query(query))

    if not qvec:
        return []
    raw = store.search(vec_name, qvec, pool, kind_filter)
    if not rollup:
        return _post_process(query, raw, top_k, rerank=rerank,
                             rerank_candidates=rerank_candidates,
                             mmr=mmr, mmr_lambda=mmr_lambda)
    rows = _rollup_questions(raw, pool if post else top_k)
    return _post_process(query, rows, top_k, rerank=rerank,
                         rerank_candidates=rerank_candidates,
                         mmr=mmr, mmr_lambda=mmr_lambda)


def _post_process(query: str, rows: list[dict], top_k: int, *,
                  rerank: bool, rerank_candidates: int | None,
                  mmr: bool, mmr_lambda: float | None) -> list[dict]:
    """آخر خط لوله: MMR (تنوع) ← ریرانکر Qwen3 ← برش top_k و رتبۀ نهایی.

    اگر هیچ‌کدام روشن نباشند، دقیقاً رفتار قبلی (برش ساده) حفظ می‌شود.
    """
    if not rerank and not mmr:
        out = rows[:top_k]
        for rank, r in enumerate(out, start=1):
            r["rank"] = rank
        return out
    from . import rerank as rk

    pool = list(rows)
    if mmr:
        pool = rk.mmr_rows(pool, mmr_lambda)
    if rerank:
        pool = rk.rerank_rows(query, pool,
                              int(rerank_candidates or RERANK_CANDIDATES_DEFAULT))
    out = pool[:top_k]
    for rank, r in enumerate(out, start=1):
        r["rank"] = rank
        if r.get("score") is not None:
            r["score"] = round(float(r["score"]), 6)
    return out


def fuse(query: str, sources: list[dict], top_k: int = 10,
         mode: str = "rrf", rrf_k: int = 60, *,
         rerank: bool = False, rerank_candidates: int | None = None,
         mmr: bool = False, mmr_lambda: float | None = None) -> dict:
    """ترکیب چند منبع «محدوده × روش».

    sources: [{"scope": "chunks"|"questions", "model": "bm25", "weight": 1.0}, …]
    mode:
      - "rrf"      : نمرۀ چانک = Σ weight/(rrf_k + rank) — فقط رتبه لازم است
      - "weighted" : امتیاز هر منبع min-max نرمال می‌شود، سپس Σ weight × نرمال
    محدودۀ سؤال قبل از ترکیب به والد (چانک) جمع می‌شود (هر چانک = بهترین رتبۀ
    سؤالش) تا دو فهرست روی یک شناسه قابل ترکیب باشند.
    """
    if mode not in ("rrf", "weighted"):
        raise ValueError(f"mode ناشناخته: {mode} (rrf|weighted)")
    if not sources:
        raise ValueError("حداقل یک منبع انتخاب کنید.")

    per_lists: list[tuple[dict, list[dict]]] = []
    errors: dict[str, str] = {}
    for src in sources:
        scope, model = src.get("scope") or None, src.get("model")
        key = f"{model}:{scope or 'auto'}"
        try:
            k = int(src.get("depth") or 10)
            hits = retrieve(query, model, k, scope=scope if scope in ("chunks", "questions") else None)
        except MethodNotBuiltError as exc:
            errors[key] = str(exc)
            continue
        except ValueError as exc:
            errors[key] = str(exc)
            continue
        # محدودۀ سؤال → چانک: هر چانک با بهترین رتبه‌ای که سؤالش کسب کرده
        if scope == "questions":
            collapsed: dict[str, dict] = {}
            for h in hits:
                md = h.get("metadata") or {}
                cid = md.get("parent_chunk_id") or h["chunk_id"]
                if cid not in collapsed:
                    row = dict(h)
                    row["chunk_id"] = cid
                    row["matched_questions"] = []
                    collapsed[cid] = row
                q = md.get("question_text") or (h.get("text") or "")[:120]
                prev = {m["question"] for m in collapsed[cid]["matched_questions"]}
                if q and q not in prev:
                    collapsed[cid]["matched_questions"].append(
                        {"question": q, "score": h.get("score"), "source": md.get("question_source")})
            ordered = []
            pos: dict[str, int] = {}
            for h in hits:
                cid = (h.get("metadata") or {}).get("parent_chunk_id") or h["chunk_id"]
                if cid not in pos:
                    pos[cid] = len(ordered)
                    ordered.append(collapsed[cid])
            hits = ordered
        per_lists.append((src, hits))
    if not per_lists:
        return {"query": query, "mode": mode, "results": [], "errors": errors or "هیچ منبعی اجرا نشد"}

    agg: dict[str, dict] = {}

    def _row(cid: str, base: dict) -> dict:
        return agg.setdefault(cid, {
            "chunk_id": cid, "text": base.get("text"), "metadata": base.get("metadata"),
            "point_id": base.get("point_id"), "score": 0.0,
            "contrib": [], "matched_questions": list(base.get("matched_questions") or []),
        })

    for src, hits in per_lists:
        w = float(src.get("weight") or 1.0)
        model, scope = src.get("model"), src.get("scope") or "auto"
        scores = [h.get("score") for h in hits if h.get("score") is not None]
        lo, hi = (min(scores), max(scores)) if scores else (0.0, 0.0)
        span = (hi - lo) or 1.0
        for rank0, h in enumerate(hits, start=1):
            cid = h["chunk_id"]
            row = _row(cid, h)
            if mode == "rrf":
                add = w / (rrf_k + rank0)
            else:
                s = h.get("score")
                norm = 0.0 if s is None else (s - lo) / span
                add = w * norm
            row["score"] += add
            prev_q = {m["question"] for m in row["matched_questions"]}
            for m in h.get("matched_questions") or []:
                if m["question"] not in prev_q:
                    row["matched_questions"].append(m)
            label = f"{model}" + ("" if not src.get("scope") else f"[{'چانک' if scope == 'chunks' else 'سؤال'}]")
            row["contrib"].append({
                "source": label, "rank": rank0,
                "raw": round(float(h.get("score") or 0.0), 4),
                "weight": w, "add": round(add, 5),
            })

    merged = sorted(agg.values(), key=lambda r: r["score"], reverse=True)
    # MMR (تنوع) و ریرانکر روی فهرست ادغام‌شده، قبل از برش top_k
    out = _post_process(query, merged, top_k, rerank=rerank,
                        rerank_candidates=rerank_candidates,
                        mmr=mmr, mmr_lambda=mmr_lambda)
    # ردیف‌هایی که از منبع «سؤال» آمده‌اند: خود چانک والد را نمایش بده
    need = [r["chunk_id"] for r in out
            if (r.get("metadata") or {}).get("chunk_kind") == "question"]
    if need:
        parents = {p["chunk_id"]: p for p in store.fetch_by_chunk_ids(sorted(set(need)))}
        for r in out:
            p = parents.get(r["chunk_id"])
            if p is not None and (r.get("metadata") or {}).get("chunk_kind") == "question":
                r["metadata"] = p
                r["text"] = p.get("text_display") or p.get("text_norm")
    for rank, r in enumerate(out, start=1):
        r["rank"] = rank
        if r.get("rerank_score") is None:
            r["score"] = round(r["score"], 6)
    return {"query": query, "mode": mode, "rrf_k": rrf_k if mode == "rrf" else None,
            "results": out, "errors": errors or None}


def retrieve_expanded(query: str, model: str, options: list[str], *,
                      include_original: bool = True, top_k: int = 10,
                      depth: int = 10, scope: str | None = None,
                      merge: str = "rrf",
                      rerank: bool = False, rerank_candidates: int | None = None,
                      mmr: bool = False, mmr_lambda: float | None = None) -> dict:
    """بسط پرسش ← بازیابی جدا برای هر بسط ← ادغام.

    merge="rrf"   : هر بسط یک فهرست است؛ نمرۀ چانک = Σ 1/(60+rank)
    merge="union" : یک پرسش ترکیبی (متن بسط‌ها پیوست می‌شود) یک بار جست‌وجو می‌شود
    نتیجه همیشه چانک است (سؤال‌ها به والد رول می‌شوند) و «کوئری بسط‌یافته» برمی‌گردد.
    """
    from . import expand as ex

    built = ex.build(query, options, include_original, retrieve)
    variants = built["variants"]
    if not variants:
        return {"query": query, "expanded_query": query, "variants": [], "results": [],
                "errors": built["errors"] or ["هیچ بسطی تولید نشد"]}

    expanded_query = " । ".join(v["text"] for v in variants)

    if merge == "union":
        hits = retrieve(expanded_query, model, top_k, scope=scope, rerank=rerank,
                        rerank_candidates=rerank_candidates, mmr=mmr,
                        mmr_lambda=mmr_lambda)
        for v in variants:
            v["hits"] = 0
        return {"query": query, "expanded_query": expanded_query, "model": model,
                "merge": merge, "variants": variants, "results": hits,
                "errors": built["errors"]}

    agg: dict[str, dict] = {}
    for v in variants:
        try:
            hits = retrieve(v["text"], model, depth, scope=scope)
        except MethodNotBuiltError:
            raise
        except ValueError:
            hits = []
        v["hits"] = len(hits)
        for rank, h in enumerate(hits, start=1):
            cid = h["chunk_id"]
            row = agg.setdefault(cid, {
                "chunk_id": cid, "text": h.get("text"), "metadata": h.get("metadata"),
                "point_id": h.get("point_id"), "score": 0.0, "via": [],
                "matched_questions": list(h.get("matched_questions") or []),
            })
            row["score"] += 1.0 / (60 + rank)
            row["via"].append({"variant": v["text"][:70], "key": v["key"], "rank": rank})
    merged = sorted(agg.values(), key=lambda r: r["score"], reverse=True)
    # MMR/ریرانکر یک‌بار روی فهرست ادغام‌شدۀ بسط‌ها (نه داخل هر بازیابی)
    out = _post_process(query, merged, top_k, rerank=rerank,
                        rerank_candidates=rerank_candidates,
                        mmr=mmr, mmr_lambda=mmr_lambda)
    for rank, r in enumerate(out, start=1):
        r["rank"] = rank
        if r.get("rerank_score") is None:
            r["score"] = round(r["score"], 6)
        r["n_variants"] = len(r.get("via") or [])
    return {"query": query, "expanded_query": expanded_query, "model": model,
            "merge": merge, "variants": variants, "results": out,
            "errors": built["errors"]}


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
