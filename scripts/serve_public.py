"""بالا آوردن سرویس بازیابی روی اینترنت (برای نشان دادن به دیگران).

یک تونل رایگان Cloudflare (quick tunnel، بدون اکانت) پشت سرویس محلی می‌زند:
    اینترنت → https://xxxx.trycloudflare.com → http://127.0.0.1:8090 (FastAPI)

اجرا (از ریشۀ پروژه):
    .venv\\Scripts\\python.exe scripts/serve_public.py            # فقط UI/API
    .venv\\Scripts\\python.exe scripts/serve_public.py --warm     # + گرم کردن ریرانکر

آدرس عمومی در کنسول و در data/build/public_url.txt نوشته می‌شود.
Ctrl+C هر دو پروسه را می‌بندد. (پیش‌نیاز: Qdrant روی 6333 بالا باشد.)

نکته: تونل quick فقط HTTP/HTTPS公网 می‌دهد و تا بستن این پنجره زنده است؛
Qdrant و API روی ماشین خودتان می‌مانند و چیزی deploy نمی‌شود.
"""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLOUDFLARED = ROOT / "tools" / "cloudflared" / "cloudflared.exe"
URL_FILE = ROOT / "data" / "build" / "public_url.txt"
API_PORT = 8090
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pump(pipe, tag: str, capture_url: callable | None = None) -> None:
    for line in iter(pipe.readline, ""):
        line = line.rstrip()
        if tag == "cloudflared":
            # فقط خط‌های مفید tunnel را نشان بده (پرش از انبوه handshake logs)
            m = URL_RE.search(line)
            if m and capture_url:
                capture_url(m.group(0))
            elif ("INF" in line and ("Registered" in line or "conn" in line.lower()
                                     or "error" in line.lower())):
                _log(f"tunnel: {line[:160]}")
        else:
            if line:
                _log(f"api: {line[:200]}")


def main() -> int:
    warm = "--warm" in sys.argv
    if not CLOUDFLARED.exists():
        _log(f"cloudflared نیست: {CLOUDFLARED}")
        return 1

    # 0) اختیاری: گرم کردن ریرانکر (بار ۲.۴ گیگ RAM + ~۱ دقیقه بارگذاری) تا
    #    اولین کاربرِ demo معطل load مدل نماند.
    if warm:
        _log("warmup: loading Qwen3-Reranker (یک‌بار، ~۱ دقیقه)…")
        sys.path.insert(0, str(ROOT))
        from manasek_rag.sparse.rerank import reranker_installed, score_pairs

        if reranker_installed():
            t0 = time.time()
            s = score_pairs("آیا نماز جمعه واجب است؟", ["اگر مسافر باشد نماز جمعه ساقط است."])
            _log(f"warmup done in {time.time() - t0:.0f}s (score={s[0]:.3f})")
        else:
            _log("مدل ریرانکر دانلود نشده — warmup رد شد.")

    # 1) API محلی
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "manasek_rag.sparse.api:app",
         "--host", "127.0.0.1", "--port", str(API_PORT), "--log-level", "info"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    threading.Thread(target=_pump, args=(api.stdout, "api"), daemon=True).start()
    _log(f"API: http://127.0.0.1:{API_PORT} (pid={api.pid})")

    # 2) تونل عمومی
    tun = subprocess.Popen(
        [str(CLOUDFLARED), "tunnel", "--url", f"http://127.0.0.1:{API_PORT}",
         "--no-autoupdate", "--loglevel", "info"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    public_url: list[str] = []

    def _capture(u: str) -> None:
        if u not in public_url:
            public_url.append(u)
            URL_FILE.parent.mkdir(parents=True, exist_ok=True)
            URL_FILE.write_text(u + "\n", encoding="utf-8")
            _log(f"*** آدرس عمومی: {u} ***")

    threading.Thread(target=_pump, args=(tun.stdout, "cloudflared", _capture),
                     daemon=True).start()
    _log("تونل در حال ساخت… (چند ثانیه)")

    try:
        while api.poll() is None and tun.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        _log("خروج (Ctrl+C)…")
    finally:
        for p in (tun, api):
            if p.poll() is None:
                p.terminate()
        _log("متوقف شد. آدرس عمومی دیگر کار نمی‌کند.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
