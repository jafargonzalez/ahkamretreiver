"""ساخت بردارهای Sparse همه اسناد با روش(های) انتخابی.

نمونه:
    python -X utf8 scripts/build_sparse.py --method bm25
    python -X utf8 scripts/build_sparse.py --all
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manasek_rag.sparse import service
from manasek_rag.sparse.config import ALL_METHODS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=ALL_METHODS, help="نام روش Sparse")
    p.add_argument("--all", action="store_true", help="ساخت همه روش‌های واژگانی و عصبی")
    args = p.parse_args()

    methods = ALL_METHODS if args.all else ([args.method] if args.method else [])
    if not methods:
        p.error("یا --method بدهید یا --all")

    for m in methods:
        t0 = time.time()
        result = service.build_method(m)
        print(result, f"elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
