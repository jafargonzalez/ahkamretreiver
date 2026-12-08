"""اجرای بیلد روش عصبی (قابل ادامه؛ کش میانی روی دیسک ذخیره می‌شود)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manasek_rag.sparse import service

t0 = time.time()
result = service.build_method("neural")
print(result, f"elapsed={time.time() - t0:.1f}s", flush=True)
