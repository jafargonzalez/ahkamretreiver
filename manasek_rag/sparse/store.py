"""ذخیره‌ساز Qdrant: یک Collection با Named Vector اسپرس برای هر روش.

- شناسه نقطه = UUID5 از chunk_id (قطعیت‌پذیر؛ بدون سند تکراری).
- Payload = تمام metadata اصلی چانک + متن‌ها.
- هر روش Sparse یک Named Vector مستقل دارد (tfidf, bm25, bm25plus,
  bm25l, bm25f, rm3 [= بردار سندی bm25], neural) با فاصلۀ Dot.
- endpoint ساخت، فقط بردار روش خودش را به‌روزرسانی می‌کند و payload را
  دست‌نخورده می‌گذارد؛ پس چند روش روی یک مجموعه‌اسناد اسناد تکراری
  نمی‌سازند.
- وضعیت «ساخته‌شدن» هر روش در فایل کناری sparse_state.json نگه‌داری
  می‌شود؛ اگر روشی ساخته نشده باشد سرویس خطای راهنما برمی‌گرداند.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models as qm

from .config import (
    DENSE_DIMS,
    DOC_VECTOR_OF,
    QDRANT_COLLECTION,
    QDRANT_URL,
    SPARSE_VECTOR_METHODS,
    STATE_PATH,
)

POINT_NS = uuid.UUID("6f9e1f66-7c1f-4a2e-9a7c-8b1d0d0a1b2c"[:36])


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(POINT_NS, chunk_id))


# ---------- وضعیت ساخت ----------
def load_state() -> dict:
    if STATE_PATH.exists():
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"built": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def mark_built(method: str, n_docs: int) -> None:
    state = load_state()
    state.setdefault("built", {})[method] = {"docs": n_docs}
    save_state(state)


def is_built(method: str) -> bool:
    return method in load_state().get("built", {})


# ---------- Collection ----------
_SPARSE_PARAMS = qm.SparseVectorParams(
    index=qm.SparseIndexParams(on_disk=False),
)


def _dense_vectors_config() -> dict[str, qm.VectorParams]:
    """Named Vectorهای Dense (بعد مدل، فاصلۀ Dot؛ بردارها L2-normalized)."""
    return {
        m: qm.VectorParams(size=dim, distance=qm.Distance.DOT)
        for m, dim in DENSE_DIMS.items()
    }


# کلاینت تک‌نفره: ساخت QdrantClient در هر درخواست (~0.2s فقط برای setup)
# و هر اتصال تازه روی localhost (~2s به‌خاطر resolve IPv6) گران بود؛
# با singleton و keep-alive، جست‌وجو به چند میلی‌ثانیه می‌رسد.
_client: QdrantClient | None = None
_collection_checked = False


def client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL, check_compatibility=False)
    return _client


def reset_client() -> None:
    """کلاینت را دور می‌اندازد (مثلاً بعد از ری‌استارت Qdrant)."""
    global _client, _collection_checked
    _client = None
    _collection_checked = False


def ensure_collection() -> QdrantClient:
    """Collection را با همه Named Vectorها (اسپارس + Dense) می‌سازد.

    Qdrant اجازه افزودن Named Vector جدید به کالکشن موجود را نمی‌دهد؛
    اگر کالکشن قدیمی فقط اسپارس باشد، یک‌بار با پیکربندی کامل بازسازی
    می‌شود و فایل وضعیت پاک می‌گردد تا همه روش‌ها دوباره ساخته شوند
    (اسپارس از کش/آمار موجود در چند ثانیه؛ Dense از کش دیسک).
    چک موجودیت فقط یک‌بار در عمر پروسه انجام می‌شود (نه هر جست‌وجو).
    """
    global _collection_checked
    cli = client()
    if not _collection_checked:
        if cli.collection_exists(QDRANT_COLLECTION):
            info = cli.get_collection(QDRANT_COLLECTION)
            have = set((info.config.params.vectors or {}).keys())
            if not set(DENSE_DIMS) <= have:
                cli.delete_collection(QDRANT_COLLECTION)
                Path(STATE_PATH).unlink(missing_ok=True)
        if not cli.collection_exists(QDRANT_COLLECTION):
            cli.create_collection(
                collection_name=QDRANT_COLLECTION,
                sparse_vectors_config={m: _SPARSE_PARAMS for m in SPARSE_VECTOR_METHODS},
                vectors_config=_dense_vectors_config(),
            )
        _collection_checked = True
    return cli


def _payload(rec: dict) -> dict:
    """Payload کامل: همه فیلدهای اولیه چانک (ساختار داده حفظ می‌شود)."""
    return {k: v for k, v in rec.items() if v is not None}


def upsert_payloads(records: list[dict], batch_size: int = 256) -> int:
    """payload را فقط برای پوینت‌های **جدید** می‌نویسد؛ بردارها دست‌نخورده.

    upsert روی پوینت موجود با vector={} همه Named Vectorهای آن روش‌ها را پاک
    می‌کند؛ پس هرگز پوینت موجود بازنویسی نمی‌شود (افزودن سند جدید بدون
    از دست دادن بردارهای ساخته‌شدۀ قبلی). برای بازنویسی کامل payload،
    کالکشن را با rebuild_collection() پاک کنید.
    """
    cli = ensure_collection()
    existing: set[str] = set()
    offset = None
    while True:
        points, offset = cli.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=256,
            with_payload=["chunk_id"],
            with_vectors=False,
            offset=offset,
        )
        existing.update((p.payload or {}).get("chunk_id") for p in points)
        if offset is None:
            break
    todo = [r for r in records if r["chunk_id"] not in existing]
    points = [
        qm.PointStruct(id=point_id(r["chunk_id"]), vector={}, payload=_payload(r))
        for r in todo
    ]
    for i in range(0, len(points), batch_size):
        cli.upsert(collection_name=QDRANT_COLLECTION, points=points[i : batch_size + i])
    return len(records) - len(todo) + len(points)


def rebuild_collection() -> None:
    """کالکشن را کامل پاک می‌کند (برای بازسازی از صفر)."""
    cli = client()
    if cli.collection_exists(QDRANT_COLLECTION):
        cli.delete_collection(QDRANT_COLLECTION)
    Path(STATE_PATH).unlink(missing_ok=True)
    global _collection_checked
    _collection_checked = False


def update_method_vectors(
    records: list[dict],
    method: str,
    vectors: list[dict[int, float]],
    batch_size: int = 128,
) -> int:
    """بردار اسپرس روش `method` را برای همه چانک‌ها می‌نویسد (idempotent).

    payload بازنویسی نمی‌شود؛ بنابراین اجرای چند روش روی یک مجموعه‌اسناد
    اسناد تکراری نمی‌سازد.
    """
    cli = ensure_collection()
    vec_name = DOC_VECTOR_OF.get(method, method)
    points = []
    for rec, vec in zip(records, vectors):
        sparse = qm.SparseVector(indices=list(vec.keys()), values=list(vec.values()))
        points.append(
            qm.PointVectors(id=point_id(rec["chunk_id"]), vector={vec_name: sparse})
        )
    for i in range(0, len(points), batch_size):
        cli.update_vectors(
            collection_name=QDRANT_COLLECTION,
            points=points[i : i + batch_size],
        )
    return len(points)


def update_dense_vectors(
    records: list[dict],
    method: str,
    vectors: list[list[float]],
    batch_size: int = 64,
) -> int:
    """بردار Dense روش `method` را برای همه چانک‌ها می‌نویسد (idempotent).

    update_vectors فقط Named Vector همان روش را لمس می‌کند؛ بردارهای
    اسپارس و dense سایر روش‌ها دست‌نخورده می‌مانند.
    """
    cli = ensure_collection()
    dim = DENSE_DIMS[method]
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"بُرد روش {method} باید {dim} بُعد باشد، {len(vec)} رسید")
    points = [
        qm.PointVectors(id=point_id(rec["chunk_id"]), vector={method: list(vec)})
        for rec, vec in zip(records, vectors)
    ]
    for i in range(0, len(points), batch_size):
        cli.update_vectors(
            collection_name=QDRANT_COLLECTION,
            points=points[i : i + batch_size],
        )
    return len(points)


def count_points() -> int:
    cli = ensure_collection()
    return cli.count(collection_name=QDRANT_COLLECTION, exact=True).count


def fetch_by_chunk_ids(chunk_ids: list[str]) -> list[dict]:
    """payload والد را با فیلتر chunk_id می‌خواند (برای roll-up پرسش→والد)."""
    if not chunk_ids:
        return []
    cli = ensure_collection()
    out: list[dict] = []
    offset = None
    while True:
        points, offset = cli.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=qm.Filter(
                must=[qm.FieldCondition(key="chunk_id", match=qm.MatchAny(any=chunk_ids))]
            ),
            limit=64,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        out.extend(p.payload for p in points if p.payload)
        if offset is None:
            break
    return out


def fetch_questions_for(parent_chunk_id: str) -> list[dict]:
    """همۀ رکوردهای سؤالِ یک چانک (برای دکمۀ «سؤال‌های این چانک» در UI)."""
    cli = ensure_collection()
    out: list[dict] = []
    offset = None
    while True:
        points, offset = cli.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=qm.Filter(must=[
                qm.FieldCondition(key="parent_chunk_id", match=qm.MatchValue(value=parent_chunk_id)),
                qm.FieldCondition(key="chunk_kind", match=qm.MatchValue(value="question")),
            ]),
            limit=64,
            with_payload=True,
            with_vectors=False,
            offset=offset,
        )
        out.extend(p.payload for p in points if p.payload)
        if offset is None:
            break
    return out


def has_method_vectors(method: str) -> bool:
    """آیا بردارهای روش در Qdrant واقعاً وجود دارند (کنار فایل وضعیت)."""
    vec_name = DOC_VECTOR_OF.get(method, method)
    try:
        cli = ensure_collection()
        points, _ = cli.scroll(
            collection_name=QDRANT_COLLECTION,
            with_vectors=[vec_name],
            limit=3,
        )
        for p in points:
            vecs = p.vector or {}
            if isinstance(vecs, dict) and vecs.get(vec_name) is not None:
                return True
        return False
    except Exception:
        return False


def _kind_filter(kind_filter: list[str] | None):
    if not kind_filter:
        return None
    return qm.Filter(must=[qm.FieldCondition(key="chunk_kind", match=qm.MatchAny(any=kind_filter))])


def search(vec_name: str, query_vec: dict[int, float], top_k: int,
           kind_filter: list[str] | None = None) -> list[dict]:
    """جست‌وجوی اسپرس روی Named Vector مشخص؛ نتایج با امتیاز و payload."""
    cli = ensure_collection()
    res = cli.query_points(
        collection_name=QDRANT_COLLECTION,
        query=qm.SparseVector(indices=list(query_vec.keys()), values=list(query_vec.values())),
        using=vec_name,
        limit=top_k,
        query_filter=_kind_filter(kind_filter),
        with_payload=True,
        with_vectors=False,
    )
    out = []
    for rank, p in enumerate(res.points, start=1):
        pl = p.payload or {}
        out.append(
            {
                "rank": rank,
                "score": p.score,
                "chunk_id": pl.get("chunk_id"),
                "point_id": p.id,
                "text": pl.get("text_display") or pl.get("text_norm"),
                "metadata": pl,
            }
        )
    return out


def search_dense(vec_name: str, query_vec: list[float], top_k: int,
                 kind_filter: list[str] | None = None) -> list[dict]:
    """جست‌وجوی Dense روی Named Vector مشخص (بردار عادی‌شده؛ Dot==Cosine)."""
    cli = ensure_collection()
    res = cli.query_points(
        collection_name=QDRANT_COLLECTION,
        query=list(query_vec),
        using=vec_name,
        limit=top_k,
        query_filter=_kind_filter(kind_filter),
        with_payload=True,
        with_vectors=False,
    )
    out = []
    for rank, p in enumerate(res.points, start=1):
        pl = p.payload or {}
        out.append(
            {
                "rank": rank,
                "score": p.score,
                "chunk_id": pl.get("chunk_id"),
                "point_id": p.id,
                "text": pl.get("text_display") or pl.get("text_norm"),
                "metadata": pl,
            }
        )
    return out
