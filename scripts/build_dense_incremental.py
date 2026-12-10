# -*- coding: utf-8 -*-
"""ساخت افزایشی dense پس از اتمام neural.

صبر می‌کند تا روش `neural` روی کل corpus ساخته شود (کش + state)، سپس
`tooka` و بعد `jina_v5_small` را می‌سازد. هر دو افزایشی‌اند: فقط چانک‌های
جدید (q/question) رمزگذاری می‌شوند و کش دیسک دست‌نخورده می‌ماند.

نمونه:
    .\\.venv\\Scripts\\python.exe -X utf8 scripts/build_dense_incremental.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manasek_rag.sparse import service  # noqa: E402
from manasek_rag.sparse.config import ALL_METHODS, STATE_PATH  # noqa: E402
from manasek_rag.sparse.lexical import load_corpus  # noqa: E402


def n_docs() -> int:
    return len(load_corpus())


def wait_for(method: str, timeout_s: int = 4 * 3600) -> bool:
    """تا ساخته‌شدن کامل `method` روی کل corpus صبر می‌کند."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if st.get("built", {}).get(method, {}).get("docs", 0) >= n_docs():
                return True
        except Exception:
            pass
        print(f"waiting for {method}…", flush=True)
        time.sleep(30)
    return False


def main() -> int:
    total = n_docs()
    print(f"corpus={total}", flush=True)
    if not wait_for("neural"):
        print("TIMEOUT waiting for neural — aborting dense builds", flush=True)
        return 1
    for m in ("tooka", "jina_v5_small"):
        assert m in ALL_METHODS
        t0 = time.time()
        r = service.build_method(m)
        print(r, f"elapsed={time.time() - t0:.0f}s", flush=True)
    print("ALL DENSE DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
