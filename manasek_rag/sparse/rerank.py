"""Reranker (Cross-Encoder) و MMR — لایۀ بازمرتب‌سازی روی نتایج بازیابی.

Pipeline: بازیابی (هر روش) → [MMR: تنوع‌بخشی] → [Reranker: بازمرتب Qwen3] → top_k

- Qwen3-Reranker-0.6B (Qwen/Qwen3-Reranker-0.6B): یک causal LM است؛ نمرۀ
  relevance یک جفت (query, passage) = sigmoid(logit(«yes») − logit(«no»)) روی
  آخرین توکن، با قالب رسمی کارت مدل:
      Instruct: {instruction}
      Query: {query}
      Passage: {passage}
  (left padding؛ truncation سمت راست؛ max_len از RERANKER_SPEC در config.py)
- مدل یک‌بار با huggingface_hub دانلود و در models/Qwen3-Reranker-0.6B
  نگه‌داری می‌شود؛ بارگذاری تنبل (lazy) و تنبل‌تر: تا اولین استفاده، هیچ
  tensordi در RAM نمی‌آید. روی CPU با float32 (bf16 روی CPU کند است).
- MMR (Maximal Marginal Relevance):
      argmax  λ·rel(d) − (1−λ)·max_{s∈S} sim(d, s)
  rel = نمرۀ بازیابی min-max نرمال‌شده؛ sim = Jaccard روی توکن‌های
  text_norm (سبک، بدون مدل اضافه؛ برای ~۴۰ نامزد چندهزارم ثانیه است).
"""
from __future__ import annotations

import threading

from .config import MMR_LAMBDA_DEFAULT, RERANKER_SPEC, ROOT

MODEL_ROOT = ROOT / "models"

_ALLOW = [
    "config*.json", "generation_config.json", "*.safetensors", "tokenizer*.json",
    "tokenizer_config.json", "vocab.json", "vocab.txt", "merges.txt",
    "special_tokens_map.json", "chat_template.jinja",
]

DEFAULT_INSTRUCTION = (
    "Given a query about Islamic rulings (احکام) on Hajj and Umrah in Persian, "
    "retrieve passages that answer or are directly relevant to the query."
)


def reranker_dir():
    return MODEL_ROOT / RERANKER_SPEC["dir"]


def reranker_installed() -> bool:
    return (reranker_dir() / "model.safetensors").exists()


def ensure_reranker_local(force: bool = False) -> str:
    """مسیر محلی مدل reranker؛ اگر نبود یک‌بار دانلود می‌کند (~۱.۲ گیگ)."""
    dest = reranker_dir()
    if force or not (dest / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(RERANKER_SPEC["model_id"], local_dir=str(dest),
                          allow_patterns=_ALLOW)
    return str(dest)


# ---------- مدل ----------
_model = None
_tok = None
_lock = threading.Lock()


def _load():
    global _model, _tok
    with _lock:
        if _model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_grad_enabled(False)
            path = ensure_reranker_local()
            _tok = AutoTokenizer.from_pretrained(path, padding_side="left")
            _model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
            _model.eval()
    return _model, _tok


def format_pair(query: str, passage: str, instruction: str | None = None) -> str:
    """قالب رسمی کارت مدل Qwen3-Reranker."""
    ins = instruction or DEFAULT_INSTRUCTION
    return f"Instruct: {ins}\nQuery: {query}\nPassage: {passage}"


def score_pairs(query: str, passages: list[str],
                instruction: str | None = None,
                batch_size: int = 8) -> list[float]:
    """نمرۀ relevance هر passage نسبت به query (مقیاس ۰..۱؛ فقط برای رتبه لازم است)."""
    if not passages:
        return []
    import torch

    model, tok = _load()
    texts = [format_pair(query, p, instruction) for p in passages]
    yes_id = tok.convert_tokens_to_ids("yes")
    no_id = tok.convert_tokens_to_ids("no")
    max_len = int(RERANKER_SPEC.get("max_len", 2048))
    out: list[float] = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        logits = model(**enc).logits[:, -1, :]
        y, n = logits[:, yes_id], logits[:, no_id]
        out.extend([float(s) for s in torch.sigmoid(y - n)])
    return out


def row_text(row: dict) -> str:
    """متن مناسب ریرانکر برای یک ردیف نتیجه (ترجیحاً متن عادی‌شده)."""
    md = row.get("metadata") or {}
    return (md.get("text_norm") or md.get("text_display")
            or row.get("text") or "")[:6000]


def rerank_rows(query: str, rows: list[dict], candidates: int,
                instruction: str | None = None) -> list[dict]:
    """اول `candidates` ردیف را با Qwen3-Reranker بازمرتب می‌کند.

    رتبۀ بازیابی در `retrieval_rank` و امتیاز بازیابی در `retrieval_score`
    حفظ می‌شود؛ `rerank_score` و `score` جدید جایگزین می‌شوند.
    ردیف‌های پشت پنجرۀ ریرانکر دست‌نخورده (با همان رتبه) می‌مانند.
    """
    head = rows[: max(0, int(candidates))]
    if len(head) <= 1:
        return rows
    scores = score_pairs(query, [row_text(r) for r in head], instruction)
    for i, (r, s) in enumerate(zip(head, scores), start=1):
        r["retrieval_rank"] = i
        if r.get("retrieval_score") is None and r.get("score") is not None:
            r["retrieval_score"] = round(float(r["score"]), 6)
        r["rerank_score"] = round(float(s), 6)
        r["score"] = float(s)
    head.sort(key=lambda r: r["rerank_score"], reverse=True)
    return head + rows[max(0, int(candidates)):]


# ---------- MMR ----------
def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def mmr_rows(rows: list[dict], lam: float | None = None) -> list[dict]:
    """ترتیب ردیف‌ها را با MMR عوض می‌کند (تنوع‌بخشی قبل از ریرانکر).

    rel = امتیاز بازیابیِ min-max نرمال‌شده؛ sim = Jaccard توکن‌های text_norm.
    λ=۱ → بی‌تغییر؛ λ کوچک‌تر → تنوع بیشتر. بدون تغییر در خود ردیف‌ها
    (فقط ترتیب خروجی).
    """
    from .lexical import tokenize

    lam = MMR_LAMBDA_DEFAULT if lam is None else float(lam)
    if len(rows) <= 2 or lam >= 1.0:
        return list(rows)

    scores = [r.get("score") for r in rows if r.get("score") is not None]
    lo, hi = (min(scores), max(scores)) if scores else (0.0, 0.0)
    span = (hi - lo) or 1.0

    def rel(r: dict) -> float:
        s = r.get("score")
        return 0.0 if s is None else (float(s) - lo) / span

    sets = [set(tokenize(row_text(r))) for r in rows]
    remaining = set(range(len(rows)))
    picked: list[int] = []
    while remaining:
        best_i, best_val = None, None
        for i in remaining:
            div = max((_jaccard(sets[i], sets[j]) for j in picked), default=0.0)
            val = lam * rel(rows[i]) - (1.0 - lam) * div
            if best_val is None or val > best_val:
                best_i, best_val = i, val
        picked.append(best_i)
        remaining.discard(best_i)
    return [rows[i] for i in picked]
