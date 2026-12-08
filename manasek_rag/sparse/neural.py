"""رمزگذار Sparse عصبی: opensearch-neural-sparse-encoding-multilingual-v1.

طبق کارت مدل روی HuggingFace (کار با transformers به‌صورت مستقیم):
- اسناد: AutoModelForMaskedLM → لاجای خروجی روی [batch, seq, vocab] →
  مقدار بیشینه روی بُعد توکن (masked) → ``log(1 + relu(values))`` →
  حذف شناسه‌های توکن‌های ویژه → هرس «نسبتِ بیشینه» (max-ratio pruning).
- پرس‌وجو: بدون اجرای مدل؛ فقط توکنایز + وزن IDF از ``idf.json``.
- شباهت: ضرب داخلی (Dot).

مدل یک‌بار در ``models/opensearch-neural-sparse-encoding-multilingual-v1``
دانلود و نگه‌داری می‌شود؛ اجرای بعدی از همان مسیر محلی می‌خواند.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .config import NEURAL_CACHE_PATH, ROOT

MODEL_ID = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
MODEL_DIR = ROOT / "models" / MODEL_ID.split("/", 1)[1]

DEFAULT_PRUNE_RATIO = 0.1  # پیشنهاد کارت مدل: تقریباً بدون افت کیفیت
_MAX_LEN = 512


def ensure_model_local() -> str:
    """مسیر محلی مدل را برمی‌گرداند؛ اگر نبود یک‌بار دانلود می‌کند."""
    if not (MODEL_DIR / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL_ID,
            cache_dir=None,
            local_dir=str(MODEL_DIR),
            allow_patterns=[
                "config*.json", "*.safetensors", "tokenizer*.json",
                "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
                "idf.json", "*.txt",
            ],
        )
    return str(MODEL_DIR)


class NeuralSparseEncoder:
    """رمزگذار اسناد و پرس‌وجوهای Sparse با مدل OpenSearch چندزبانه."""

    method = "neural"

    def __init__(self, prune_ratio: float = DEFAULT_PRUNE_RATIO) -> None:
        self.prune_ratio = prune_ratio
        self._model = None
        self._tokenizer = None
        self._idf: dict[int, float] | None = None

    # ---------- بارگذاری محلی ----------
    def _load(self):
        if self._model is None:
            import torch  # noqa: F401  (نسخه CPU)
            from transformers import AutoModelForMaskedLM, AutoTokenizer

            path = ensure_model_local()
            self._tokenizer = AutoTokenizer.from_pretrained(path)
            self._model = AutoModelForMaskedLM.from_pretrained(path)
            self._model.eval()
        return self._model, self._tokenizer

    def _idf_map(self) -> dict[int, float]:
        if self._idf is None:
            with open(ensure_model_local() + "/idf.json", encoding="utf-8") as f:
                raw = json.load(f)
            tok = self._tokenizer
            self._idf = {tok.convert_tokens_to_ids(t): w for t, w in raw.items()}
        return self._idf

    # ---------- اسناد ----------
    def encode_docs(
        self,
        texts: list[str],
        batch_size: int = 16,
        chunk_ids: list[str] | None = None,
        on_progress=None,
    ) -> list[dict[int, float]]:
        """بردار Sparse هر سند: id → مقدار (log(1+relu(max-pooled logits))).

        اگر chunk_ids داده شود، نتیجه هر ۵۰ بچ در کش دیسک ذخیره می‌شود تا
        در صورت قطع‌شدن، ادامه از همان‌جا باشد.
        """
        import torch

        model, tokenizer = self._load()
        specials = set(tokenizer.all_special_ids)
        out: list[dict[int, float]] = []
        done = 0
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch, add_special_tokens=True, max_length=_MAX_LEN,
                padding=True, truncation=True, return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**enc)[0]          # [B, L, V]
                mask = enc["attention_mask"].unsqueeze(-1)
                values = (logits * mask).max(dim=1).values   # [B, V]
                values = torch.log1p(torch.clamp(values, min=0.0))
                bv, bi = torch.topk(values, k=1, dim=1)      # بیشینه هر سطر
                values = values * (values > bv * self.prune_ratio)
            for b in range(values.size(0)):
                nz = values[b].nonzero(as_tuple=True)[0]
                vec = {
                    int(idx): float(values[b, idx])
                    for idx in nz
                    if int(idx) not in specials
                }
                out.append(vec)
            done += len(batch)
            if on_progress:
                on_progress(done, len(texts))
            if chunk_ids is not None and (i // batch_size) % 50 == 49:
                self.save_doc_cache(chunk_ids[: len(out)], out)
        return out

    # ---------- پرس‌وجو (بدون مدل) ----------
    def encode_query(self, query: str) -> dict[int, float]:
        tokenizer = self._load()[1]
        idf = self._idf_map()
        enc = tokenizer(
            [query], add_special_tokens=True, max_length=_MAX_LEN,
            truncation=True, return_tensors="pt",
        )
        vec = {int(i): idf.get(int(i), 1.0) for i in enc["input_ids"][0] if int(i) in idf}
        return vec

    # ---------- کشِ بردارهای اسناد ----------
    def load_doc_cache(self) -> dict[str, dict[int, float]] | None:
        """بردارهای سندی کش‌شده (chunk_id → بردار) یا None اگر کش نیست."""
        p = Path(NEURAL_CACHE_PATH)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("model") != MODEL_ID:
            return None
        return {k: {int(i): w for i, w in v.items()} for k, v in raw["vectors"].items()}

    def save_doc_cache(self, chunk_ids: list[str], vectors: list[dict[int, float]]) -> None:
        Path(NEURAL_CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
        # ادغام با کش موجود تا ذخیره‌های میانی، قبلی‌ها را پاک نکنند
        merged: dict[str, dict] = {}
        old = self.load_doc_cache()
        if old:
            merged.update({k: {str(i): w for i, w in v.items()} for k, v in old.items()})
        merged.update({cid: {str(i): w for i, w in v.items()} for cid, v in zip(chunk_ids, vectors)})
        raw = {
            "model": MODEL_ID,
            "prune_ratio": self.prune_ratio,
            "vectors": merged,
        }
        with open(NEURAL_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(raw, f)
