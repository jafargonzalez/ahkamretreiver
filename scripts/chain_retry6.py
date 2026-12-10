# -*- coding: utf-8 -*-
"""پس از CHAIN DONE: رتای ۶ مسألۀ بی‌سؤال + مینی-بازسازی افزایشی.

اجرا:  .\\.venv\\Scripts\\python.exe -X utf8 scripts\\chain_retry6.py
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
    line = f"[{time.strftime('%H:%M:%S')}] retry6 {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _chain_done() -> int:
    raw = LOG.read_bytes() if LOG.exists() else b""
    txt = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", errors="replace")
    return txt.count("CHAIN DONE")


def main() -> int:
    base = _chain_done()
    t0 = time.time()
    while time.time() - t0 < 3600 * 5:
        if _chain_done() > base:
            break
        time.sleep(30)
    else:
        log("TIMEOUT waiting CHAIN DONE")
        return 1
    time.sleep(10)

    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "gen_questions.py"),
                        "--source", "issues", "--limit", "0", "--resume", "--sleep", "0.2"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    log(f"retry gen rc={r.returncode} {tail[0][:120]}")

    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "manasek_rag" / "build.py")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(f"build rc={r.returncode} {(r.stdout or '').strip()[:160]}")
    if r.returncode != 0:
        return 1

    from manasek_rag.sparse import service, store
    from manasek_rag.sparse.config import LEXICAL_METHODS
    from manasek_rag.sparse.lexical import LEX_STATS_PATH
    if LEX_STATS_PATH.exists():
        LEX_STATS_PATH.unlink()
    for m in LEXICAL_METHODS + ["neural"]:
        log(f"{m}: {service.build_method(m)}")
    for m in ("tooka", "jina_v5_small"):
        log(f"{m}: {service.build_method(m)}")
    st = store.load_state().get("built", {})
    log("RETRY6 FINAL " + str({k: v["docs"] for k, v in st.items()}))
    log("RETRY6 DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
