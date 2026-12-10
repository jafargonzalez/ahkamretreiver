# -*- coding: utf-8 -*-
"""زنجیرۀ خودکار: پایان تولید سؤال qa ← build ← ایندکس کامل.

ترتیب (هر مرحله تا تمام‌شدن مرحلۀ قبلی صبر می‌کند؛ لاگ در
`data/build/chain.log`):
  ۱) «QA DONE» در gen_qa.log               (پایان gen_questions --source qa)
  ۲) jina_v5_small.docs == تعداد corpus فعلی در sparse_state.json
     (پایان jina دور قبل — ممانعت از دو فرایند هم‌زمان روی کش یک مدل)
  ۳) manasek_rag/build.py                  (سؤال‌های جدید → چانک question)
  ۴) حذف sparse_lex_stats.json + six lexical + neural
  ۵) tooka و jina (افزایشی از کش)

اجرا:  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\chain_after_gen.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BUILD = ROOT / "data" / "build"
LOG = BUILD / "chain.log"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _read_any(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def wait_for_line(path: Path, needle: str, timeout_s: int) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if path.exists():
            try:
                if needle in _read_any(path):
                    return True
            except OSError:
                pass
        time.sleep(20)
    return False


def wait_previous_dense(timeout_s: int) -> bool:
    """jina دور جاری باید به تعداد چانک‌های فعلی (chunks.jsonl) رسیده باشد."""
    from manasek_rag.sparse import store

    target = sum(1 for _ in open(ROOT / "data" / "build" / "chunks.jsonl", encoding="utf-8"))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            jina = store.load_state().get("built", {}).get("jina_v5_small", {}).get("docs", 0)
        except Exception:  # noqa: BLE001 - state در حال نوشتن
            jina = -1
        if jina >= target:
            return True
        time.sleep(30)
    return False


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="gen_qa.log", help="نام لاگ در data/build")
    ap.add_argument("--needle", default="QA DONE", help="علامت پایان در آن لاگ")
    args = ap.parse_args()

    log("chain start waiting " + args.log + " :: " + args.needle)
    if not wait_for_line(BUILD / args.log, args.needle, 3600 * 6):
        log(f"TIMEOUT waiting {args.needle!r} — abort")
        return 1
    log(f"{args.log} finished ({args.needle})")
    if not wait_previous_dense(3600 * 4):
        log("TIMEOUT waiting previous dense — abort")
        return 1
    log("previous dense build finished")

    time.sleep(5)  # flush کامل فایل‌ها
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "manasek_rag" / "build.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(f"build rc={r.returncode} out={(r.stdout or '').strip()[:200]} err={(r.stderr or '')[-200:]}")
    if r.returncode != 0:
        return 1

    from manasek_rag.sparse import service
    from manasek_rag.sparse.config import LEXICAL_METHODS
    from manasek_rag.sparse.lexical import LEX_STATS_PATH

    if LEX_STATS_PATH.exists():
        LEX_STATS_PATH.unlink()
        log("lex stats deleted (corpus grew → idf/vocab rebuild)")

    for m in LEXICAL_METHODS + ["neural"]:
        t0 = time.time()
        res = service.build_method(m)
        log(f"{m}: {res} elapsed={time.time() - t0:.0f}s")
    for m in ("tooka", "jina_v5_small"):
        t0 = time.time()
        res = service.build_method(m)
        log(f"{m}: {res} elapsed={time.time() - t0:.0f}s")

    from manasek_rag.sparse import store
    st = store.load_state().get("built", {})
    log("FINAL STATE " + str({k: v["docs"] for k, v in st.items()}))
    log("CHAIN DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
