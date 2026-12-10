# -*- coding: utf-8 -*-
"""مرحلۀ ۱: XML → دیتاستِ قابل‌ردیابی در `data/build/`.

خروجی‌ها (UTF-8، یک JSON در هر سطر):
    chunks.jsonl      یک رکورد برای هر مسأله (۱۱۴۶ تا)
    parents.jsonl     والد ساختاریِ SS — بدون خلاصه (مرحلۀ ۴ تعویق)
    refs.jsonl        یال‌های ارجاع (مسأله → مسأله / پاورقی)
    toc.json          سلسلۀ مراتب + ترتیب + شمارۀ فرزندان
    qc.txt            گزارش کنترل کیفیت (۱۰ بند مرحلۀ ۵)
    questions.jsonl   پرسش‌های مصنوعی (اگر ساخته شده باشند) → جدا از متن اصلی

هرگز فایل خام را نمی‌نویسد. کنسول این سیستم UTF-8 نیست؛ متن فارسی چاپ نمی‌شود.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from manasek_rag.chunk import (  # noqa: E402
    BOOK_TITLE,
    CHUNK_SCHEMA_VERSION,
    HEADER_SEP,
    build_chunk,
    build_parents,
)
from manasek_rag.extract import extract_blocks  # noqa: E402
from manasek_rag.extract_docx import extract_all as extract_qa_all  # noqa: E402
from manasek_rag.normalize import DEFAULT_CONFIG, normalize_block, structural_clean  # noqa: E402
from manasek_rag.qa_chunk import (  # noqa: E402
    build_qa_record,
    qa_parent_records,
    qa_question_records,
    synthetic_question_records,
)

OUT_DIR = ROOT / "data" / "build"
XML_PATH = ROOT / "Manasek Haj.xml"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=False))
            fh.write("\n")


# ------------------------------------------------------------------ build ----

def build_all(questions_path: Path | None = None) -> dict:
    blocks = extract_blocks(XML_PATH)

    # ترتیبِ سند = ترتیبِ استخراج (پیش‌تر‌عمق روی XML) ⇒ همان ترتیب چاپ کتاب.
    synthetic_seq = 0
    siblings: dict[str, int] = defaultdict(int)

    for b in blocks:
        siblings[HEADER_SEP.join(b.path)] += 1

    chunks = []
    positions: Counter[str] = Counter()
    for i, b in enumerate(blocks):
        if not b.has_id:
            synthetic_seq += 1
        key = HEADER_SEP.join(b.path)
        positions[key] += 1
        chunks.append(build_chunk(b, i, synthetic_seq if not b.has_id else 0,
                                  siblings=siblings[key], sibling_pos=positions[key]))
    parents = build_parents(chunks)

    # ---- refs → یال‌ها --------------------------------------------------
    known = {int(c.record["issue_no"]) for c in chunks if c.record["issue_no"] is not None}
    edges: list[dict] = []
    for c in chunks:
        r = c.record
        for ref in r["refs"]:
            tgt = ref["target"]
            tgt_int = int(tgt) if (tgt and tgt.isdigit()) else None
            edges.append({
                "from_chunk": r["chunk_id"],
                "from_issue_no": r["issue_no"],
                "kind": ref["kind"],
                "target_issue_no": tgt_int,
                "target_exists": (tgt_int in known) if tgt_int is not None else None,
                "surface": ref["surface"],
                "context": ref["context"],
            })
        for cited in c.facets.cited_issue_nos:
            edges.append({
                "from_chunk": r["chunk_id"], "from_issue_no": r["issue_no"],
                "kind": "facet_textual", "target_issue_no": cited,
                "target_exists": cited in known, "surface": f"مسئله {cited}", "context": "",
            })

    # ---- toc ------------------------------------------------------------
    toc_nodes: dict[str, dict] = {}
    for c in chunks:
        r = c.record
        for d in range(1, r["depth"] + 1):
            key = HEADER_SEP.join(r["path"][:d])
            node = toc_nodes.setdefault(key, {
                "path_string": key, "depth": d,
                "title": r["path"][d - 1],
                "parent": HEADER_SEP.join(r["path"][:d - 1]) or BOOK_TITLE,
                "child_paths": [], "child_chunks": [],
            })
        parent_key = HEADER_SEP.join(r["path"]) or BOOK_TITLE
        node = toc_nodes.setdefault(parent_key, {
            "path_string": parent_key, "depth": r["depth"], "title": r["path"][-1] if r["path"] else BOOK_TITLE,
            "parent": HEADER_SEP.join(r["path"][:-1]) or None,
            "child_paths": [], "child_chunks": [],
        })
        if r["chunk_id"] not in node["child_chunks"]:
            node["child_chunks"].append(r["chunk_id"])
            node.setdefault("child_issue_nos", []).append(r["issue_no"])
    for key, node in toc_nodes.items():
        kids = [k for k, n in toc_nodes.items() if n["parent"] == key and k != key]
        node["child_paths"] = sorted(kids)
        node["n_child_chunks"] = len(node["child_chunks"])
    toc = {
        "doc_id": "manasek-haj/v1",
        "schema_version": CHUNK_SCHEMA_VERSION,
        "book_title": BOOK_TITLE,
        "source_file": "Manasek Haj.xml",
        "n_issues": len(chunks),
        "n_paths": len(toc_nodes),
        "normalize_config_version": DEFAULT_CONFIG.version,
        "marja": "شبیری زنجانی",           # از مقدمۀ کتاب؛ نیازمند تأیید انسان (qc بند ۹)
        "marja_honorific_in_source": "حضرت آیت‌الله‌العظمی شبیرى زنجانى(مدّ ظلّه)",
        "author": "حاج سید محمد جواد شبیری",
        "publisher": "مرکز فقهی امام محمدباقر(علیه السلام)",
        "edition": None,
        "doc_needs_review": [
            "marja/author/publisher از مقدمۀ کتاب خوانده شده؛ انسان تأیید کند",
            "edition در فایل خام ذکر نشده = null",
        ],
        "toc": [toc_nodes[k] for k in sorted(toc_nodes)],
    }

    # ---- پرسش‌وپاسخ‌های docx → kind=qa + پرسش‌های ایندکس‌شدۀ جدا ----------
    qa_blocks = extract_qa_all(ROOT)
    qa_by_iid: dict[str, "object"] = {}
    qa_records: list[dict] = []
    qq_records: list[dict] = []
    for i, b in enumerate(qa_blocks):
        qrec = build_qa_record(b, i)
        qa_records.append(qrec)
        qa_by_iid[qrec["internal_id"]] = (qrec, b)
        qq_records.extend(qa_question_records(qrec, b))
        for ref in b.refs:
            t = int(ref["target"])
            edges.append({
                "from_chunk": qrec["chunk_id"], "from_issue_no": None,
                "kind": "qa_" + ref["kind"], "target_issue_no": t,
                "target_exists": t in known, "surface": ref["surface"], "context": "",
            })
    parents.extend(qa_parent_records(qa_records))

    # ---- پرسش‌های مصنوعی (مرحلۀ ۳) → در فیلد جدا --------------------------
    n_q = 0
    qfile = questions_path or (OUT_DIR / "questions.jsonl")
    if qfile.exists():
        by_issue: dict[str, dict] = {}
        for line in qfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = json.loads(line)
            by_issue.setdefault(q["internal_id"], []).append(q)
        for c in chunks:
            qs = by_issue.get(c.record["internal_id"], [])
            c.record["synthetic_questions"] = [
                {"question": q["question"], "style": q.get("style"),
                 "source": q.get("source", "llm"), "model": q.get("model"),
                 "generated_at": q.get("generated_at"),
                 "validated": False}          # هرگز بدون بازبینی انسانی True نشود
                for q in qs
            ]
            n_q += len(qs)
            # پرسش‌های مصنوعی → چانک مستقلِ قابل‌جست‌وجو (لفظی + عصبی + dense)
            qq_records.extend(synthetic_question_records(c.record))

        # پرسش‌های مصنوعیِ چانک‌های qa (internal_id = «estaat-12» و…)
        for iid, qs in by_issue.items():
            if iid not in qa_by_iid:
                continue
            qrec, _b = qa_by_iid[iid]
            qrec["synthetic_questions"] = [
                {"question": q["question"], "style": q.get("style"),
                 "source": q.get("source", "llm"), "model": q.get("model"),
                 "generated_at": q.get("generated_at"), "validated": False}
                for q in qs
            ]
            n_q += len(qs)
            qq_records.extend(synthetic_question_records(qrec))

    return {"blocks": blocks, "chunks": chunks, "parents": parents, "edges": edges,
            "toc": toc, "n_questions": n_q,
            "qa_records": qa_records, "qq_records": qq_records,
            "n_qa_blocks": len(qa_blocks)}


# ---------------------------------------------------------------------- qc ----

def qc_report(res: dict) -> str:
    blocks: list = res["blocks"]
    chunks = res["chunks"]
    recs = [c.record for c in chunks]
    L: list[str] = []
    add = L.append

    add("=" * 78)
    add("گزارش کنترل کیفیت — مرحلۀ ۱ (دیتاست) + مرحلۀ ۳ (پرسش) — ۱۰ بند")
    add(f"schema={CHUNK_SCHEMA_VERSION}  normalize={DEFAULT_CONFIG.version}")
    add("=" * 78)

    # ۱) شمارش
    n = len(recs)
    with_id = sum(1 for r in recs if r["has_official_id"])
    add("")
    add("[۱] شمارش و شمارۀ رسمی")
    add(f"    بلوک <M> در XML              : {len(blocks)}")
    add(f"    رکورد در chunks.jsonl         : {n}")
    add(f"    دارای شمارۀ رسمی (issue_no)   : {with_id}")
    add(f"    issue_no = null (شناسۀ مصنوعی): {n - with_id}")
    add(f"    id_origin=synthetic           : {sum(1 for r in recs if r['id_origin'] == 'synthetic')}")
    add(f"    شناسههای مصنوعی              : {[r['internal_id'] for r in recs if r['id_origin'] == 'synthetic']}")
    add(f"    xpath سه بی‌ID                : {[r['xpath'] for r in recs if not r['has_official_id']]}")

    # ۲) تکراری/جاافتاده
    ids = [r["issue_no"] for r in recs if r["issue_no"] is not None]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    missing = sorted(set(range(min(ids), max(ids) + 1)) - set(ids)) if ids else []
    dup_iid = [k for k, v in Counter(r["internal_id"] for r in recs).items() if v > 1]
    dup_cid = [k for k, v in Counter(r["chunk_id"] for r in recs).items() if v > 1]
    add("")
    add("[۲] شمارۀ تکراری / جاافتاده / شناسۀ تکراری")
    add(f"    issue_no range = {min(ids)}..{max(ids)}  پیوسته={not missing}  جاافتاده={missing}")
    add(f"    issue_no تکراری : {len(dup)} {dup}")
    add(f"    internal_id تکراری : {len(dup_iid)} {dup_iid[:10]}")
    add(f"    chunk_id تکراری : {len(dup_cid)} {dup_cid[:10]}")

    # ۳) ترتیب و مسیر
    order_ok = all(a["doc_index"] < b["doc_index"] for a, b in zip(recs, recs[1:]))
    seq_ok = all(a < b for a, b in zip(ids, ids[1:]))
    paths = {r["path_string"] for r in recs}
    depth_c = Counter(r["depth"] for r in recs)
    add("")
    add("[۳] ترتیب سند و درستی مسیر موضوعی")
    add(f"    doc_index صعودی          : {order_ok}")
    add(f"    issue_no صعودی در سند     : {seq_ok}  (خروج‌ازترتیب = ۰ انتظار)")
    add(f"    بخش‌های یکتا (والد)     : {len(paths)}  "
        f"(= تعداد والد ساخته‌شده: {len(res['parents'])})")
    add(f"    توزیع عمق                : {dict(sorted(depth_c.items()))}")
    add(f"    رکورد بی‌مسیر             : {sum(1 for r in recs if not r['path'])}")
    add(f"    رکورد بی‌عنوان            : {sum(1 for r in recs if not r['title'])}")
    bad_title = [r["internal_id"] for r in recs if r["title"] and (
        r["title"] != r["title"].strip() or "  " in r["title"])]
    add(f"    عنوان با فاصلۀ اضافی      : {len(bad_title)} {bad_title[:5]}")

    # ۴) ارجاعات
    kinds = Counter(e["kind"] for e in res["edges"])
    broken = [e for e in res["edges"] if e["target_issue_no"] is not None and not e["target_exists"]]
    ml = [e for e in res["edges"] if e["kind"] == "mlnk"]
    add("")
    add("[۴] درستی ارجاعات و پاورقی‌ها")
    add(f"    یال‌ها                    : {len(res['edges'])}  {dict(kinds)}")
    add(f"    MLnk (تگ واقعی XML)      : {len(ml)}  با مقصدِ گم‌شده: {sum(1 for e in ml if e['target_exists'] is False)}")
    add(f"    یال عددی با مقصد ناموجود : {len(broken)}")
    for e in broken[:10]:
        add(f"       {e['from_issue_no']} --{e['kind']}--> {e['target_issue_no']}  «{e['surface']}»")
    with_fn = sum(1 for r in recs if r["footnotes"])
    add(f"    رکورد دارای متن پاورقی   : {with_fn}  (یادآوری: ID پاورقی یکتا نیست ⇒ جفت‌شدن مکانی درون همان <M>)")
    add(f"    رکورد دارای citation      : {sum(1 for r in recs if r['citations'])}")
    add(f"    citation با source=null   : {sum(1 for r in recs for c in r['citations'] if not c['source'])}")

    # ۵) نمونۀ سه نسخۀ متن
    add("")
    add("[۵] نمونۀ display / embed / norm برای مسأله‌های واقعی")
    picks = [r for r in recs if r["issue_no"] in (1, 2, 559, 1000)] or recs[:4]
    for r in picks[:4]:
        add(f"    --- issue_no={r['issue_no']} internal={r['internal_id']} xpath={r['xpath']}")
        for k in ("header_text", "text_display", "text_embed", "text_norm"):
            v = r[k].replace("\n", " ⏎ ")
            add(f"    {k:14s}: {v[:300]}{'…' if len(v) > 300 else ''}")

    # ۶) اندازه‌ها
    body_chars = sorted(r["n_body_chars"] for r in recs)
    full_chars = sorted(r["n_chars"] for r in recs)
    toks = [r["n_tokens"] for r in recs if r["n_tokens"]]
    add("")
    add("[۶] چانک‌های کوتاه و بلند")
    add(f"    body chars  p50/p95/max : {body_chars[len(body_chars)//2]}/{body_chars[int(len(body_chars)*.95)]}/{body_chars[-1]}")
    add(f"    +header chars p50/p95   : {full_chars[len(full_chars)//2]}/{full_chars[int(len(full_chars)*.95)]}")
    if toks:
        add(f"    +header tokens med/p95  : {int(median(toks))}/{sorted(toks)[int(len(toks)*.95)]}  >1024: {sum(1 for t in toks if t > 1024)}")
    add(f"    کوتاه‌تر از ۳۰ کاراکتر (بدون هدر) : {sum(1 for c in body_chars if c < 30)}")
    add(f"    کوتاه‌تر از ۶۰ کاراکتر            : {sum(1 for c in body_chars if c < 60)}")
    add(f"    بلندتر از ۱۵۰۰ کاراکتر           : {sum(1 for c in body_chars if c > 1500)}")
    add(f"    سهم هدر از طول کل (میانه)        : "
        f"{sorted(r['n_header_chars']/max(1,r['n_chars']) for r in recs)[len(recs)//2]:.1%}")

    # ۷) مشکلات نرمال‌سازی
    add("")
    add("[۷] مشکلات نرمال‌سازی (نمونۀ قبل/بعد در data/reports/normalize_samples.txt)")
    # فقط بی‌توازنیِ واقعی گزارش می‌شود؛ شمارشِ اطلاعاتیِ «گیومه=n/n» نویز است
    unbal = {"ascii_quotes_unbalanced", "guillemets_unbalanced"}
    qflag = [(r["issue_no"], sorted(unbal & set(r["quote_flags"])))
             for r in recs if unbal & set(r["quote_flags"])]
    info = sum(1 for r in recs if r["quote_flags"]) - len(qflag)
    add(f"    رکورد با گیومۀ بی‌توازن (حذف نشد) : {len(qflag)}")
    for i, f in qflag:
        add(f"       issue_no={i} {f}")
    add(f"    (فقط شمارشِ گیومه، بی‌توازن نیست : {info})")
    add(f"    رکورد دارای القابِ ثبت‌شده        : {sum(1 for r in recs if r['honorifics'])}")
    add(f"    بلوک عربی (arabic_text غیر null) : {sum(1 for r in recs if r['arabic_text'])}")
    add(f"    همۀ نسخۀ عربی بدون fold/اعراب‌زدن: "
        f"{all(r['arabic_text'] == r['arabic_text_normalized'] for r in recs if r['arabic_text'])}")
    add(f"    template_id یکتا                : "
        f"{len({r['template_id'] for r in recs if r['template_id']})} "
        f"({dict(Counter(r['template_id'] for r in recs if r['template_id']))})")
    add(f"    normalize_config_version یکتا    : "
        f"{len({r['normalize_config_version'] for r in recs})}")

    # ۸) پرسش‌های مصنوعی
    add("")
    add("[۸] پرسش‌های مصنوعی (مرحلۀ ۳ — فقط ۵۰ مسأله تا تأیید شما)")
    with_q = [r for r in recs if r["synthetic_questions"]]
    add(f"    رکوردهای دارای پرسش        : {len(with_q)}")
    add(f"    مجموع پرسش‌ها               : {res['n_questions']}")
    if with_q:
        styles = Counter(q["style"] for r in with_q for q in r["synthetic_questions"])
        add(f"    سبک‌ها                     : {dict(styles)}")
        add(f"    پرسش به ازای مسأله (min/med/max): "
            f"{min(len(r['synthetic_questions']) for r in with_q)}/"
            f"{int(median([len(r['synthetic_questions']) for r in with_q]))}/"
            f"{max(len(r['synthetic_questions']) for r in with_q)}")
        for r in with_q[:3]:
            add(f"    --- issue_no={r['issue_no']} internal={r['internal_id']}")
            add(f"        text_display : {r['text_display'].replace(chr(10),' ⏎ ')[:170]}…")
            for q in r["synthetic_questions"]:
                add(f"        [{q['style']}] {q['question']}")
        # تنوع
        allq = [q["question"] for r in with_q for q in r["synthetic_questions"]]
        add(f"    پرسش یکتا / کل           : {len(set(allq))}/{len(allq)}")
        firstw = Counter(q.split()[0] for q in allq if q.split())
        add(f"    تنوع اولین کلمه           : {dict(firstw.most_common(8))}")
        lens = sorted(len(q) for q in allq if q)
        add(f"    طول پرسش min/med/max     : {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}")
        # پرسش نباید هرگز داخل متن اصلی رفته باشد (سیاست: فیلد جدا)
        leak = sum(1 for r in with_q for q in r["synthetic_questions"]
                   for f in ("text_display", "text_embed", "text_norm")
                   if q["question"] in r[f])
        add(f"    نشت پرسش داخل متن اصلی    : {leak}  (باید ۰ باشد)")
        add(f"    همۀ پرسش‌ها source=synthetic / validated=false : "
            f"{all(q['source'] == 'synthetic' and q['validated'] is False for r in with_q for q in r['synthetic_questions'])}")
        add(f"    رکورد بی‌IDِ دارای پرسش   : "
            f"{[r['internal_id'] for r in with_q if not r['has_official_id']]}")
    else:
        add("    پرسش ساخته نشده — ابتدا scripts/gen_questions.py اجرا شود (مرحلۀ ۳)")

    # ۹) موارد نیازمند بازبینی انسانی
    add("")
    add("[۹] مواردی که باید انسان بررسی/تأیید کند")
    nr = Counter()
    for r in recs:
        for t in r["suggested"]["needs_review"]:
            nr[t.split(":")[0]] += 1
    for k, v in nr.most_common():
        add(f"    {k:34s}: {v}")
    add(f"    مجموع رکوردهای دارای needs_review : "
        f"{sum(1 for r in recs if r['suggested']['needs_review'])}")
    add(f"    همۀ فیلدهای regex با validated=false : "
        f"{all(r['suggested']['validated'] is False for r in recs)}")
    add(f"    همۀ فیلدهای regex با suggested=true  : "
        f"{all(r['suggested']['suggested'] is True for r in recs)}")
    mismatch = [(r["issue_no"], r["suggested"]["self_issue_no_in_text"]) for r in recs
                if r["suggested"]["self_issue_no_in_text"] not in (None, r["issue_no"])]
    add(f"    «مسأله N» در متن ≠ شمارۀ خودِ مسأله : {len(mismatch)} {mismatch[:10]}")
    add("    marja/publisher از مقدمه = نیازمند تأیید؛ edition = null")

    # ۱۰) اثبات دست‌نخورده‌بودن متن کتاب
    add("")
    add("[۱۰] اثبات اینکه متن کتاب تغییر نکرده است")
    changed_display = 0
    lost_words = 0
    ar_lost = 0        # بلوک عربی که در text_embed عیناً نیست
    ar_folded = 0      # بلوک عربی که در text_norm عیناً نیست (fold/اعراب‌زدن)
    for c, r in zip(chunks, recs):
        raw = c.block.display_text
        disp = r["text_display"]
        body = disp.split("\n", 1)[1] if disp.startswith("[") else disp
        # display باید دقیقاً structural_clean(raw) باشد؛ پس raw را بدون NFC/فاصله
        # با بدنه مقایسه نمی‌کنیم، بلکه بررسی می‌کنیم هیچ واژه‌ای کم/زیاد نشده
        a = [w for w in raw.split() if w]
        b = [w for w in body.split() if w]
        if len(b) < len(a):
            lost_words += 1
        if body.replace(" ", "") != normalize_block(raw, ar_segments=list(c.block.ar_texts)).display.replace(" ", ""):
            changed_display += 1
        # عربی: باید تحت‌اللفظی در embed و در norm (بدون گیومه) موجود باشد.
        # مقایسه با نسخۀ تخت‌شده انجام می‌شود، چون متن اصلی تخت است و خامِ
        # `Arb` ممکن است newline داشته باشد.
        for seg in c.block.ar_texts:
            s = structural_clean(seg).strip("«» ")
            if len(s) < 3:
                continue
            if s not in r["text_embed"]:
                ar_lost += 1
            if s not in r["text_norm"]:
                ar_folded += 1
    n_ar_seg = sum(1 for c in chunks
                   for s in c.block.ar_texts if len(structural_clean(s).strip("«» ")) >= 3)
    add(f"    رکوردی که بدنه‌اش با structural_clean(raw) نمی‌خواند : {changed_display} / {n}")
    add(f"    رکوردی که واژۀ display در بدنه کم شده               : {lost_words} / {n}")
    add(f"    بلوک عربیِ دست‌خورده در text_embed                   : {ar_lost} / {n_ar_seg}")
    add(f"    بلوک عربیِ دست‌خورده در text_norm                    : {ar_folded} / {n_ar_seg}")
    add(f"    norm هیچ‌گاه بلندتر از display نیست                  : "
        f"{all(len(r['text_norm']) <= len(r['text_display']) for r in recs)}")
    add("    شمارۀ رسمی از خاصیت ID در XML می‌آید و در متن بازنویسی نمی‌شود "
        "(`issue_no` جدا از متن ذخیره شده است).")
    add("    فایل خام تغییر کرده؟  : هرگز نوشته نشد (read-only)")

    # ۱۱) پرسش‌وپاسخ‌های docx + چانک‌های پرسش
    add("")
    add("[۱۱] پرسش‌وپاسخ‌های docx (kind=qa) و پرسش‌های ایندکس‌شدۀ جدا (kind=question)")
    qa_recs = res["qa_records"]
    qq = res["qq_records"]
    add(f"    بلوک سؤال‌وجواب              : {len(qa_recs)}  "
        f"{dict(Counter(r['doc_id'] for r in qa_recs))}")
    add(f"    پرسش ایندکس‌شدۀ docx         : {sum(1 for r in qq if r['id_origin'] == 'docx')}")
    add(f"    پرسش ایندکس‌شدۀ مصنوعی       : {sum(1 for r in qq if r['id_origin'] == 'synthetic')}  "
        f"(= n_questions={res['n_questions']} ⇒ باید برابر باشد)")
    kinds = Counter(r["chunk_kind"] for r in [c.record for c in chunks] + qa_recs + qq)
    add(f"    توزیع kind در chunks.jsonl   : {dict(kinds)}")
    nr = Counter(t for r in qa_recs for t in r.get("qa_needs_review", []))
    add(f"    qa با needs_review            : {sum(1 for r in qa_recs if r.get('qa_needs_review'))}  {dict(nr)}")
    dup_qq = [k for k, v in Counter(r["chunk_id"] for r in qq).items() if v > 1]
    add(f"    chunk_id تکراری در پرسش‌ها     : {len(dup_qq)} {dup_qq[:5]}")
    issue_ids = {c.record["chunk_id"] for c in chunks}
    orphans = [r["chunk_id"] for r in qq
               if r["parent_chunk_id"] not in {x["chunk_id"] for x in qa_recs}
               and r["parent_chunk_id"] not in issue_ids]
    add(f"    پرسش یتیم (والد ناموجود)      : {len(orphans)} {orphans[:5]}")
    qa_edges = [e for e in res["edges"] if e["kind"].startswith("qa_")]
    qa_ref_kinds = Counter(e["kind"] for e in qa_edges)
    qa_broken = [e for e in qa_edges if e["target_issue_no"] is not None and not e["target_exists"]]
    add(f"    یال qa→کتاب                  : {len(qa_edges)}  {dict(qa_ref_kinds)}  "
        f"مقصد ناموجود: {len(qa_broken)}")
    add("    توجه: «[92]»/«39 مناسک» ممکن است شمارۀ صفحۀ چاپی باشد ⇒ validated=false تا بازبینی انسان")
    pol = sum(1 for r in qq if "پاسخ:" in r["text_display"])
    add(f"    نشت «پاسخ:» در چانک پرسش      : {pol}  (باید ۰ باشد)")
    if qa_recs:
        lens = sorted(r["n_body_chars"] for r in qa_recs)
        add(f"    طول بدنه qa p50/p95/max     : {lens[len(lens)//2]}/{lens[int(len(lens)*.95)]}/{lens[-1]}")

    add("")
    add("پایان گزارش.")
    return "\n".join(L)


# --------------------------------------------------------------------- cli ----

def main() -> int:
    ap = argparse.ArgumentParser(description="build manasek dataset")
    ap.add_argument("--questions", default=None, help="path to questions.jsonl")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    res = build_all(Path(args.questions) if args.questions else None)
    recs = [c.record for c in res["chunks"]]
    # چانک‌های جدید (docx qa + پرسش‌های ایندکس‌شدۀ جدا) در همان فایل؛
    # همه روش‌های بازیابی (لفظی/عصبی/dense) یکسان از همین فایل می‌خوانند.
    all_recs = recs + res["qa_records"] + res["qq_records"]

    write_jsonl(out / "chunks.jsonl", all_recs)
    write_jsonl(out / "parents.jsonl", res["parents"])
    write_jsonl(out / "refs.jsonl", res["edges"])
    (out / "toc.json").write_text(json.dumps(res["toc"], ensure_ascii=False, indent=1), encoding="utf-8")

    qc = qc_report(res)
    (out / "qc.txt").write_text(qc, encoding="utf-8")

    with (out / "chunks.jsonl").open("rb") as fh:
        size = sum(1 for _ in fh)
    print(f"chunks={len(all_recs)} issue={len(recs)} qa={len(res['qa_records'])} "
          f"question={len(res['qq_records'])} parents={len(res['parents'])} "
          f"refs={len(res['edges'])} toc={len(res['toc']['toc'])} "
          f"questions={res['n_questions']} lines={size} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
