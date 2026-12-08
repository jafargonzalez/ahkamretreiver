# -*- coding: utf-8 -*-
"""Download the OpenSearch multilingual sparse-encoding model ONCE into models/.

Only this model is ever downloaded (project constraint). The snapshot lives in
`models/opensearch-neural-sparse-encoding-multilingual-v1` and every later use
loads from that local path (local_files_only=True), so nothing is re-fetched.

Usage:
    .venv/Scripts/python.exe scripts/download_sparse_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manasek_rag.sparse.neural import MODEL_ID, MODEL_DIR  # noqa: E402


def main() -> int:
    if MODEL_DIR.exists() and (MODEL_DIR / "model.safetensors").exists():
        print(f"already present: {MODEL_DIR}")
        return 0
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
        local_dir_use_symlinks=False,
        allow_patterns=[
            "config*.json", "*.safetensors", "tokenizer*", "vocab.txt",
            "special_tokens_map.json", "modules.json", "query_token_weights.txt",
            "idf.json", "router_config.json", "README.md",
        ],
    )
    print(f"downloaded to: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
