"""روش‌های Sparse واژگانی روی فیلد ``text_norm``.

ورودی متن همه روش‌ها: متن ``text_norm`` چانک‌ها (توکنایز با شکاف فاصله؛
خود متن از پیش در مرحله نرمال‌سازی یکسان‌سازی شده). پرس‌وجوها با
``normalize_query_variants`` از منطق نرمال‌سازی مشترک پروژه استفاده
می‌کنند و وزن‌ها بین واریانت‌های نیم‌فاصله ادغام می‌شوند (بیشینه وزن هر
ترm بین واریانت‌ها).

شناسه بُعد هر ترm، شناسه ترتیبی واژگان (vocab) است که هم برای اسناد و هم
برای پرس‌وجوها یکسان است و در فایل کناری ذخیره می‌شود.

فرمول وزن‌ها (امتیاز = ضرب داخلی بردار سند و پرس‌وجو در Qdrant):
- tfidf:    w_d(t) = 1 + log(tf)            w_q(t) = (1+log qtf)·idf
- bm25:     w_d(t) = tf·(k1+1)/(tf + k1·(1−b+b·dl/avgdl))   w_q(t) = idf·sat(qtf)
- bm25plus: w_d(t) = bm25 + delta           w_q(t) = idf·sat(qtf)
- bm25l:    نرمال‌ساز BM25 دو بار اعمال می‌شود (Lv & Zhai)
- bm25f:    tfِ ترکیبی وزن‌دار از دو فیلد سربرگ/بدنه با نرمال‌سازی طول
  هر فیلد، سپس اشباع BM25 با k1
- rm3:      بردار سندی = bm25؛ RM3 فقط رمزگذار پرس‌وجو را عوض می‌کند.

idf (نسخۀ Lucene): log(1 + (N−df+0.5)/(df+0.5)).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .config import CHUNKS_PATH, ROOT

LEX_STATS_PATH = ROOT / "data" / "build" / "sparse_lex_stats.json"

K1, B = 1.2, 0.75     # پارامترهای استاندارد BM25
DELTA = 1.0           # پارامتر BM25+ (کران پایین tf)
HEADER_WEIGHT = 2.0   # وزن فیلد سربرگ در BM25F
BODY_WEIGHT = 1.0     # وزن فیلد بدنه در BM25F
RM3_LAMBDA = 0.6      # وزن بازخورد در RM3 (مقدار مقاله اصلی)
RM3_MU = 1000.0       # هموارسازی زبان RM3
RM3_FEEDBACK_DOCS = 10
RM3_TOP_TERMS = 25


def tokenize(text: str) -> list[str]:
    return [t for t in text.split() if t and not t.startswith("[")]


@dataclass
class LexStats:
    """آمار مجموعه‌اسناد لازم برای رمزگذاری پرس‌وجو (بعد از build ذخیره می‌شود)."""

    n_docs: int = 0
    total_tokens: int = 0
    vocab: dict[str, int] = field(default_factory=dict)   # term -> dim id
    df: dict[str, int] = field(default_factory=dict)
    avg_dl: float = 0.0
    header_avg: float = 0.0
    body_avg: float = 0.0

    def idf(self, term: str) -> float:
        dfv = self.df.get(term, 0)
        if dfv == 0:
            return 0.0
        return math.log(1.0 + (self.n_docs - dfv + 0.5) / (dfv + 0.5))

    def save(self) -> None:
        LEX_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LEX_STATS_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_docs": self.n_docs,
                    "total_tokens": self.total_tokens,
                    "vocab": self.vocab,
                    "df": self.df,
                    "avg_dl": self.avg_dl,
                    "header_avg": self.header_avg,
                    "body_avg": self.body_avg,
                },
                f, ensure_ascii=False,
            )

    @classmethod
    def load(cls) -> "LexStats":
        with open(LEX_STATS_PATH, encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            n_docs=raw["n_docs"], total_tokens=raw["total_tokens"],
            vocab=raw["vocab"], df=raw["df"], avg_dl=raw["avg_dl"],
            header_avg=raw.get("header_avg", 0.0),
            body_avg=raw.get("body_avg", 0.0),
        )


def load_corpus() -> list[dict]:
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_header_norm_cache: dict[str, str] = {}


def _header_norm_text(rec: dict) -> str:
    """سربرگ با همان منطق نرمال‌سازی واژگانی پروژه (برای BM25F)."""
    raw = rec.get("header_text") or ""
    if raw not in _header_norm_cache:
        from manasek_rag.normalize import normalize_query

        _header_norm_cache[raw] = normalize_query(raw)
    return _header_norm_cache[raw]


def _body_and_header(rec: dict) -> tuple[list[str], list[str]]:
    """ترmهای بدنه (text_norm بدون خط مسیر [..]) و سربرگ نرمال‌شده."""
    toks = tokenize(rec.get("text_norm") or "")
    body = [t for t in toks if not t.endswith("]")]  # خط مسیر با ] تمام می‌شود
    header = tokenize(_header_norm_text(rec))
    return body, header


class LexicalBuilder:
    """ساخت آمار مجموعه‌اسناد و بردارهای سندی همه روش‌های واژگانی."""

    def __init__(self) -> None:
        self.records = load_corpus()
        self.stats = LexStats()
        self.doc_tf: list[dict[str, int]] = []
        self.doc_len: list[int] = []
        self.header_tf: list[dict[str, int]] = []
        self.header_len: list[int] = []
        self.body_tf: list[dict[str, int]] = []
        self.body_len: list[int] = []
        self._indexed = False

    def build_stats(self) -> LexStats:
        df: dict[str, int] = {}
        for rec in self.records:
            body, header = _body_and_header(rec)
            tf: dict[str, int] = {}
            for t in body:
                tf[t] = tf.get(t, 0) + 1
            htf: dict[str, int] = {}
            for t in header:
                htf[t] = htf.get(t, 0) + 1
            for t in set(tf) | set(htf):
                df[t] = df.get(t, 0) + 1
            self.doc_tf.append(tf)
            self.doc_len.append(len(body))
            self.header_tf.append(htf)
            self.header_len.append(len(header))
            self.body_tf.append(tf)
            self.body_len.append(len(body))
        vocab = {t: i for i, t in enumerate(sorted(df))}
        self.stats = LexStats(
            n_docs=len(self.records),
            total_tokens=sum(self.doc_len),
            vocab=vocab,
            df=df,
            avg_dl=sum(self.doc_len) / max(1, len(self.doc_len)),
            header_avg=sum(self.header_len) / max(1, len(self.header_len)),
            body_avg=sum(self.body_len) / max(1, len(self.body_len)),
        )
        self.stats.save()
        self._indexed = True
        return self.stats

    def ensure_index(self) -> LexStats:
        if not self._indexed:
            if LEX_STATS_PATH.exists():
                self.stats = LexStats.load()
                # tf های خام هم برای RM3 لازم‌اند
                for rec in self.records:
                    body, header = _body_and_header(rec)
                    tf: dict[str, int] = {}
                    for t in body:
                        tf[t] = tf.get(t, 0) + 1
                    htf: dict[str, int] = {}
                    for t in header:
                        htf[t] = htf.get(t, 0) + 1
                    self.doc_tf.append(tf)
                    self.doc_len.append(len(body))
                    self.header_tf.append(htf)
                    self.header_len.append(len(header))
                    self.body_tf.append(tf)
                    self.body_len.append(len(body))
            else:
                self.build_stats()
        return self.stats

    # ---------- بردارهای سندی ----------
    def doc_vectors(self, method: str) -> list[dict[int, float]]:
        st = self.ensure_index()
        out: list[dict[int, float]] = []
        for i, (tf, dl) in enumerate(zip(self.doc_tf, self.doc_len)):
            if method == "tfidf":
                vec = {st.vocab[t]: 1.0 + math.log(c) for t, c in tf.items()}
            elif method in ("bm25", "rm3"):
                vec = {st.vocab[t]: self._bm25_w(c, dl) for t, c in tf.items()}
            elif method == "bm25plus":
                vec = {st.vocab[t]: self._bm25_w(c, dl) + DELTA for t, c in tf.items()}
            elif method == "bm25l":
                vec = {st.vocab[t]: self._bm25l_w(c, dl) for t, c in tf.items()}
            elif method == "bm25f":
                vec = self._bm25f_doc_at(i)
            else:  # pragma: no cover
                raise ValueError(f"unknown lexical method: {method}")
            out.append(vec)
        return out

    def _bm25_w(self, tf: int, dl: int) -> float:
        norm = K1 * (1.0 - B + B * dl / max(1e-9, self.stats.avg_dl))
        return tf * (K1 + 1.0) / (tf + norm)

    def _bm25l_w(self, tf: int, dl: int) -> float:
        # BM25L (Lv & Zhai): نرمال‌ساز BM25 یک بار دیگر اعمال می‌شود تا
        # اشباع tf برای چانک‌های بلند پایین‌تر نرمال بماند.
        norm = K1 * (1.0 - B + B * dl / max(1e-9, self.stats.avg_dl))
        c = tf * (K1 + 1.0) / (tf + norm)
        return c * (K1 + 1.0) / (c + norm)

    def _bm25f_doc_at(self, i: int) -> dict[int, float]:
        st = self.stats
        tfb, lfb = self.body_tf[i], self.body_len[i]
        tfh, lfh = self.header_tf[i], self.header_len[i]
        vec: dict[int, float] = {}
        for t in set(tfb) | set(tfh):
            tf_f = (
                BODY_WEIGHT * tfb.get(t, 0) / (1.0 - B + B * lfb / max(1e-9, st.body_avg))
                + HEADER_WEIGHT * tfh.get(t, 0) / (1.0 - B + B * lfh / max(1e-9, st.header_avg))
            )
            vec[st.vocab[t]] = tf_f * (K1 + 1.0) / (tf_f + K1)
        return vec

    # ---------- بردار پرس‌وجو ----------
    def encode_query(self, method: str, variants: list[list[str]]) -> dict[int, float]:
        """variants: فهرست ترm‌های نرمال‌شده پرس‌وجو (واریانت‌های نیم‌فاصله).

        وزن هر بُعد، بیشینه وزن بین واریانت‌هاست (ادغام واریانت‌ها).
        """
        st = self.ensure_index()
        best: dict[int, float] = {}
        for toks in variants:
            qtf: dict[str, int] = {}
            for t in toks:
                if t in st.vocab:
                    qtf[t] = qtf.get(t, 0) + 1
            for t, c in qtf.items():
                d = st.vocab[t]
                if method == "tfidf":
                    w = (1.0 + math.log(c)) * max(st.idf(t), 1e-6)
                else:
                    sat = (K1 + 1.0) * c / (K1 + c)
                    w = max(st.idf(t), 1e-6) * sat
                if w > best.get(d, 0.0):
                    best[d] = w
        return best


class RM3Encoder:
    """توسعه پرس‌وجوی RM3 روی بردارهای سندی BM25.

    q_E(t) = λ·(1/|F| Σ_{d∈F} (tf(t,d)+μ·p_c(t))/(|d|+μ)) + (1−λ)·q0(t)
    سپس وزن نهایی = q_E(t)·idf(t) تا در فضای ضرب داخلی بردارهای bm25
    قابل استفاده باشد (q0 از بردار پرس‌وجوی bm25 معکوس idf می‌شود).
    """

    def __init__(self, builder: LexicalBuilder, stats: LexStats) -> None:
        self.builder = builder
        self.stats = stats

    def expand(self, base_q: dict[int, float], feedback_doc_ids: list[int]) -> dict[int, float]:
        st = self.stats
        inv = {i: t for t, i in st.vocab.items()}
        docs = feedback_doc_ids[: max(1, min(RM3_FEEDBACK_DOCS, len(feedback_doc_ids)))]

        # q0 نرمال‌شده: وزن‌های base_q (که idf در آن‌ها لحاظ شده) به
        # توزیع زبان پرس‌وجو برگردانده می‌شوند.
        q0: dict[str, float] = {}
        for d, w in base_q.items():
            t = inv.get(d)
            if t:
                q0[t] = w / max(st.idf(t), 1e-6)
        s = sum(q0.values()) or 1.0
        q0 = {t: v / s for t, v in q0.items()}

        lam_part: dict[str, float] = {}
        for i in docs:
            tf = self.builder.doc_tf[i]
            total = sum(tf.values()) or 1
            for t, c in tf.items():
                pc = st.df.get(t, 0) / max(1, st.n_docs)
                lam_part[t] = lam_part.get(t, 0.0) + (c + RM3_MU * pc) / (total + RM3_MU)
        for t in lam_part:
            lam_part[t] = lam_part[t] / len(docs) * RM3_LAMBDA + (1.0 - RM3_LAMBDA) * q0.get(t, 0.0)

        top = sorted(lam_part.items(), key=lambda kv: -kv[1])[:RM3_TOP_TERMS]
        return {
            st.vocab[t]: w * st.idf(t)
            for t, w in top
            if w > 0 and st.idf(t) > 0
        }
