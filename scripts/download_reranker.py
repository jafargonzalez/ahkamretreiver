"""یک‌بار دانلود مدل Qwen3-Reranker-0.6B در models/Qwen3-Reranker-0.6B.

اجرا:  .venv\\Scripts\\python.exe scripts/download_reranker.py
پیشرفت دانلود در data/build/reranker_dl.txt نوشته می‌شود (کنسول cp1252 نیست).
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manasek_rag.sparse.rerank import ensure_reranker_local  # noqa: E402

LOG = ROOT / "data" / "build" / "reranker_dl.txt"


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    _log("download start (Qwen/Qwen3-Reranker-0.6B)")
    try:
        t0 = time.time()
        path = ensure_reranker_local(force=True)
        n = sum(1 for _ in Path(path).rglob("*") if _.is_file())
        size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
        _log(f"done in {time.time() - t0:.0f}s -> {path} ({n} files, {size / 1e6:.0f} MB)")
        return 0
    except Exception as exc:  # noqa: BLE001
        _log(f"ERROR: {exc}\n{traceback.format_exc(limit=8)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
