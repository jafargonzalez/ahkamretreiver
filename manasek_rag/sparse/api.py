"""سرویس FastAPI زیرساخت Sparse Retrieval.

اجرا (از ریشۀ پروژه، بعد از بالا بردن Qdrant):
    .venv\\Scripts\\python.exe -m uvicorn manasek_rag.sparse.api:app --port 8090

Endpointها:
    GET  /                  UI (ساخت بردار، پرس‌وجو، مقایسه روش‌ها)
    GET  /methods           وضعیت ساخت هر روش
    POST /build             شروع ساخت بردارهای یک روش (پس‌زمینه)
    GET  /build/status/{id} پیشرفت کار ساخت
    POST /retrieve          بازیابی با model + top_k
    POST /compare           اجرای یک پرس‌وجو روی چند روش
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import service
from .config import (
    ALL_METHODS,
    API_PORT,
    METHOD_LABELS,
    QDRANT_COLLECTION,
    RERANKER_SPEC,
    SPARSE_TEXT_FIELD,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="بازیابی احکام", version="1.0")


class BuildRequest(BaseModel):
    method: str = Field(..., description="نام روش Sparse", examples=["bm25"])
    prune_ratio: float | None = Field(
        None, description="اختیاری؛ نسبت هرس مدل عصبی (پیش‌فرض 0.1)"
    )


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    model: str = Field(..., description="نام روش Sparse", examples=["bm25"])
    top_k: int = Field(10, ge=1, le=100)
    scope: str | None = Field(
        None,
        description="خالی=خودکار (سؤال به والد رول می‌شود)؛ «chunks»=فقط چانک;"
                    " «questions»=فقط سؤال‌ها",
        examples=["chunks"],
    )
    rerank: bool = Field(False, description="بازمرتب نهایی با Qwen3-Reranker-0.6B")
    rerank_candidates: int | None = Field(
        None, ge=1, le=100, description="چند نامزد اول وارد ریرانکر شود (پیش‌فرض ۲۰)")
    mmr: bool = Field(False, description="تنوع‌بخشی MMR قبل از ریرانکر")
    mmr_lambda: float | None = Field(
        None, ge=0, le=1, description="وزن relevance در MMR (پیش‌فرض ۰٫۷)")


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1)
    models: list[str] = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    scope: str | None = Field(None, description="مانند /retrieve")
    rerank: bool = Field(False, description="مانند /retrieve")
    rerank_candidates: int | None = Field(None, ge=1, le=100)
    mmr: bool = Field(False)
    mmr_lambda: float | None = Field(None, ge=0, le=1)


@app.get("/methods")
def methods():
    from . import rerank as rk

    return {
        "methods": service.methods_status(),
        "allowed": ALL_METHODS,
        "labels": METHOD_LABELS,
        "text_field": SPARSE_TEXT_FIELD,
        "collection": QDRANT_COLLECTION,
        "reranker": {
            "model_id": RERANKER_SPEC["model_id"],
            "installed": rk.reranker_installed(),
        },
    }


@app.post("/build")
def build(req: BuildRequest):
    if req.method not in ALL_METHODS:
        raise HTTPException(400, f"روش ناشناخته: {req.method}. مجاز: {ALL_METHODS}")
    if req.prune_ratio is not None and req.method == "neural":
        service.get_neural().prune_ratio = req.prune_ratio
    task_id = service.start_build(req.method)
    return {"task_id": task_id, "method": req.method, "status": "started"}


@app.get("/build/status/{task_id}")
def build_status(task_id: str):
    st = service.task_status(task_id)
    if st is None:
        raise HTTPException(404, "کار ساخت یافت نشد (ممکن است سرویس ریستارت شده باشد).")
    return st


@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    try:
        hits = service.retrieve(req.query, req.model, req.top_k, scope=req.scope,
                                rerank=req.rerank,
                                rerank_candidates=req.rerank_candidates,
                                mmr=req.mmr, mmr_lambda=req.mmr_lambda)
    except service.MethodNotBuiltError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"query": req.query, "model": req.model, "top_k": req.top_k,
            "scope": req.scope, "results": hits}


@app.get("/chunk/{chunk_id}/questions")
def chunk_questions(chunk_id: str):
    """خود چانک + همۀ سؤال‌های مرتبط با آن (دکمۀ «سؤال‌های این چانک» در UI)."""
    from . import store

    recs = store.fetch_by_chunk_ids([chunk_id])
    if not recs:
        raise HTTPException(404, f"چانک {chunk_id} یافت نشد.")
    qs = sorted(
        store.fetch_questions_for(chunk_id),
        key=lambda r: (r.get("question_source") != "docx", r.get("question_style") or ""),
    )
    return {
        "chunk": {
            "chunk_id": chunk_id,
            "kind": recs[0].get("chunk_kind"),
            "header": recs[0].get("title") or recs[0].get("path_string"),
            "text": recs[0].get("text_display") or recs[0].get("text_norm"),
        },
        "questions": [
            {
                "question": q.get("question_text"),
                "style": q.get("question_style"),
                "source": q.get("question_source"),
                "chunk_id": q.get("chunk_id"),
            }
            for q in qs
        ],
    }


@app.post("/compare")
def compare(req: CompareRequest):
    for m in req.models:
        if m not in ALL_METHODS:
            raise HTTPException(400, f"روش ناشناخته: {m}. مجاز: {ALL_METHODS}")
    out = {}
    for m in req.models:
        try:
            out[m] = {"results": service.retrieve(
                req.query, m, req.top_k, scope=req.scope,
                rerank=req.rerank, rerank_candidates=req.rerank_candidates,
                mmr=req.mmr, mmr_lambda=req.mmr_lambda)}
        except service.MethodNotBuiltError as exc:
            out[m] = {"error": str(exc)}
    return {"query": req.query, "top_k": req.top_k, "methods": out}


class FuseSource(BaseModel):
    scope: str | None = Field("chunks", description="«chunks» یا «questions»")
    model: str = Field(..., examples=["bm25"])
    weight: float = Field(1.0, ge=0, le=10)
    depth: int = Field(10, ge=1, le=100, description="از این منبع چند تا بردارم")


class FuseRequest(BaseModel):
    query: str = Field(..., min_length=1)
    sources: list[FuseSource] = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=100)
    mode: str = Field("rrf", description="rrf | weighted")
    rrf_k: int = Field(60, ge=1, le=1000)
    rerank: bool = Field(False, description="بازمرتب ادغام با Qwen3-Reranker")
    rerank_candidates: int | None = Field(None, ge=1, le=100)
    mmr: bool = Field(False, description="تنوع‌بخشی MMR قبل از ریرانکر")
    mmr_lambda: float | None = Field(None, ge=0, le=1)


class ExpandRequest(BaseModel):
    query: str = Field(..., min_length=1)
    model: str = Field(..., description="نام روش Sparse", examples=["bm25"])
    options: list[str] = Field(default_factory=list, description="کلید گزینه‌های بسط")
    include_original: bool = Field(True, description="خود پرسش اصلی هم جست‌وجو شود")
    top_k: int = Field(5, ge=1, le=50)
    depth: int = Field(10, ge=1, le=50, description="از هر واریانت چند نتیجه وارد ادغام شود")
    scope: str | None = Field(None, description="مانند /retrieve")
    merge: str = Field("rrf", description="rrf | union")
    rerank: bool = Field(False, description="بازمرتب ادغام با Qwen3-Reranker")
    rerank_candidates: int | None = Field(None, ge=1, le=100)
    mmr: bool = Field(False)
    mmr_lambda: float | None = Field(None, ge=0, le=1)


@app.get("/expand/options")
def expand_options():
    """فهرست optionهای بسط پرسش برای ساخت چک‌باکس‌های UI."""
    from dataclasses import asdict

    from . import expand

    return {"options": [asdict(o) for o in expand.OPTIONS]}


@app.post("/expand/retrieve")
def expand_retrieve(req: ExpandRequest):
    from . import expand

    if req.model not in ALL_METHODS:
        raise HTTPException(400, f"روش ناشناخته: {req.model}")
    bad = [o for o in req.options if o not in expand.BY_KEY]
    if bad:
        raise HTTPException(400, f"گزینهٔ ناشناخته: {bad}")
    if req.merge not in ("rrf", "union"):
        raise HTTPException(400, f"حالت ادغام ناشناخته: {req.merge}")
    try:
        return service.retrieve_expanded(
            req.query, req.model, req.options,
            include_original=req.include_original,
            top_k=req.top_k, depth=req.depth, scope=req.scope, merge=req.merge,
            rerank=req.rerank, rerank_candidates=req.rerank_candidates,
            mmr=req.mmr, mmr_lambda=req.mmr_lambda)
    except service.MethodNotBuiltError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/fuse")
def fuse(req: FuseRequest):
    for s in req.sources:
        if s.model not in ALL_METHODS:
            raise HTTPException(400, f"روش ناشناخته: {s.model}")
        if s.scope not in ("chunks", "questions"):
            raise HTTPException(400, f"محدودۀ ناشناخته: {s.scope}")
    try:
        return service.fuse(req.query, [s.model_dump() for s in req.sources],
                            top_k=req.top_k, mode=req.mode, rrf_k=req.rrf_k,
                            rerank=req.rerank, rerank_candidates=req.rerank_candidates,
                            mmr=req.mmr, mmr_lambda=req.mmr_lambda)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/")
def ui():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "UI یافت نشد.")
    return FileResponse(index, media_type="text/html; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
