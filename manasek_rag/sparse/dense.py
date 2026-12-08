"""رمزگذارهای Dense (عنبی) با sentence-transformers.

هر روش Dense یک Named Vector مستقل در همان کالکشن Qdrant دارد با بُعد
مدل خودش و فاصلۀ Dot؛ چون بردارها عادی‌شده (L2) ذخیره می‌شوند،
Dot == Cosine است.

- اسناد و پرس‌وجوها با پیشوندهای رسمی هر مدل (جدول DENSE_SPECS در
  config.py) رمزگذاری می‌شوند (تنظیم نامتقارن retrieval).
- مدل یک‌بار با huggingface_hub دانلود و در models/<dir> نگه‌داری می‌شود
  (فقط safetensors/config/tokenizer؛ فایل‌های GGUF/ONNX دانلود نمی‌شوند).
- بردارهای سندی در data/build/dense_cache_<method>.json کش می‌شوند.

توجه: Hakim (MCINext/Hakim) ثبت نشده؛ وزن‌هایش انتشار نیافته است
(closed-weight؛ مخزن فقط README دارد و API آزمایشی‌اش قطع شده).
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import DENSE_SPECS, ROOT, dense_cache_path

MODEL_ROOT = ROOT / "models"

_ALLOW = [
    "config*.json", "*.safetensors", "tokenizer*.json", "tokenizer_config.json",
    "vocab.txt", "vocab.json", "merges.txt", "special_tokens_map.json",
    "sentence_bert_config.json", "modules.json", "1_Pooling/*", "chat_template.jinja",
]


def ensure_model_local(method: str) -> str:
    """مسیر محلی مدل dense؛ اگر نبود یک‌بار دانلود می‌کند."""
    spec = DENSE_SPECS[method]
    dest = MODEL_ROOT / spec["dir"]
    has_st = (dest / "model.safetensors").exists()
    if not has_st:
        from huggingface_hub import snapshot_download

        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            spec["model_id"],
            local_dir=str(dest),
            allow_patterns=_ALLOW,
        )
    return str(dest)


class DenseEncoder:
    """رمزگذار Dense یک مدل sentence-transformers (کش‌دار، بارگذاری تنبل)."""

    def __init__(self, method: str) -> None:
        if method not in DENSE_SPECS:
            raise ValueError(f"مدل dense ناشناخته: {method}")
        self.method = method
        self.spec = DENSE_SPECS[method]
        self.dim = self.spec["dim"]
        self._model = None

    # ---------- بارگذاری ----------
    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_grad_enabled(False)
            path = ensure_model_local(self.method)
            kwargs = {"device": "cpu"}
            if self.spec.get("float32"):
                # bf16 روی CPU کند است؛ transformers خودش هشدار می‌دهد
                kwargs["model_kwargs"] = {"dtype": torch.float32}
            self._model = SentenceTransformer(path, **kwargs)
            self._model.max_seq_length = int(self.spec["max_seq"])
        return self._model

    # ---------- اسناد ----------
    def encode_docs(
        self,
        texts: list[str],
        chunk_ids: list[str],
        batch_size: int = 16,
        on_progress=None,
    ) -> list[list[float]]:
        """بردار عادی‌شده برای هر سند؛ هر ۲۵ بچ روی دیسک کش می‌شود."""
        model = self._load()
        prefix = self.spec.get("doc_prefix", "")
        inputs = [prefix + t for t in texts]
        out: list[list[float]] = []
        cache: dict[str, list[float]] = self.load_doc_cache() or {}
        for i in range(0, len(inputs), batch_size):
            vecs = model.encode(
                inputs[i : i + batch_size],
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            for cid, v in zip(chunk_ids[i : i + batch_size], vecs):
                cache[cid] = [float(x) for x in v]
                out.append(cache[cid])
            done = min(i + batch_size, len(inputs))
            if on_progress:
                on_progress(done, len(inputs))
            if (i // batch_size) % 25 == 24:
                self._save_cache(cache)
        self._save_cache(cache)
        return out

    # ---------- پرس‌وجو ----------
    def encode_query(self, query: str) -> list[float]:
        model = self._load()
        prefix = self.spec.get("query_prefix", "")
        vec = model.encode(
            [prefix + query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return [float(x) for x in vec]

    # ---------- کش دیسک ----------
    def load_doc_cache(self) -> dict[str, list[float]] | None:
        p = dense_cache_path(self.method)
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
        if raw.get("model") != self.spec["model_id"] or raw.get("dim") != self.dim:
            return None
        return raw["vectors"]

    def _save_cache(self, cache: dict[str, list[float]]) -> None:
        p = dense_cache_path(self.method)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(
                {"model": self.spec["model_id"], "dim": self.dim, "vectors": cache},
                f,
            )
