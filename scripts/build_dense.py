"""ساخت بردارهای Dense مدل‌های دانلودشده و نوشتن آن‌ها در Qdrant.

هر روش Dense یک Named Vector مستقل در همان کالکشن manasek_sparse می‌گیرد
(اندازه = بُعد مدل، فاصلۀ Dot؛ بردارها L2-normalized هستند پس Dot==Cosine).
ورودی متن: فیلد text_norm با پیشوندهای رسمی هر مدل (سوال:/متن: برای Tooka
و Query:/Document: برای Jina) و بردار پرس‌وجو هنگام بازیابی ساخته می‌شود.

اگر کالکشن فعلی هنوز وکتور Dense نداشته باشد، store.ensure_collection
یک‌بار آن را با پیکربندی کامل (اسپارس + Dense) بازسازی می‌کند و فایل
وضعیت پاک می‌شود؛ بنابراین --with-sparse بعد از dense همه روش‌های اسپارس
را هم دوباره می‌سازد (اسپارس از آمار/کش موجود: چند ثانیه؛ neural از کش).

نمونه:
    python -X utf8 scripts/build_dense.py --all --with-sparse
    python -X utf8 scripts/build_dense.py --method tooka
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manasek_rag.sparse import service
from manasek_rag.sparse.config import ALL_METHODS, DENSE_METHODS, DENSE_SPECS
from manasek_rag.sparse.dense import MODEL_ROOT


def downloaded() -> list[str]:
    """روش‌های Dense که وزن مدل‌شان از قبل دانلود شده است."""
    return [
        m for m in DENSE_METHODS
        if (MODEL_ROOT / DENSE_SPECS[m]["dir"] / "model.safetensors").exists()
    ]


def _run(m: str) -> None:
    t0 = time.time()
    result = service.build_method(m)
    print(result, f"elapsed={time.time() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=DENSE_METHODS, help="نام روش Dense")
    p.add_argument("--all", action="store_true",
                   help="ساخت همه مدل‌های Dense که دانلود شده‌اند")
    p.add_argument("--with-sparse", action="store_true",
                   help="بعد از Dense، روش‌های اسپارس/عصبی را هم بسازد "
                        "(بعد از بازسازی کالکشن لازم است)")
    args = p.parse_args()

    if args.method:
        methods = [args.method]
    elif args.all:
        methods = downloaded()
        if not methods:
            p.error(
                "هیچ مدل Dense‌ای دانلود نشده؛ ابتدا ensure_model_local "
                "یا POST /build را اجرا کنید."
            )
    else:
        p.error("یا --method بدهید یا --all")

    print(f"dense methods to build: {methods}", flush=True)
    for m in methods:
        _run(m)

    if args.with_sparse:
        rest = [m for m in ALL_METHODS if m not in methods]
        print(f"rebuilding sparse methods: {rest}", flush=True)
        for m in rest:
            _run(m)


if __name__ == "__main__":
    main()
