# -*- coding: utf-8 -*-
"""تفسیر `Manasek Haj.xml` (منبع حقیقت) به «مسأله»های ساختارمند.

چرا XML و نه JSON؟
    فایل JSON صرفاً تبدیل XML→dict است (`@T`/`@ID`/`#text`) و دو چیز را از بین می‌برد:
      * ترتیب `<Arb>` نسبت به ترجمۀ فارسی (که در متن «بگوید: <Arb>…» معنا را کامل می‌کند)
      * مکان دقیق `<MLnk>` و `<FootnoteLnk>` داخل جمله (پس نوع ارجاع گم می‌شود)
    بنابراین این استخراج از XML انجام می‌شود و JSON فقط برای مقایسۀ یکپارچگی استفاده می‌شود.

خروجی هر بلوک: ساختار سلسله‌مراتبی + متن با `<Arb>` بازگردانده‌شدۀ درجا + ارجاعات + provenance.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# تگ‌های «محتوا» که در JSON گم می‌شوند
_INLINE_MARKERS = ("MLnk", "FootnoteLnk")


@dataclass(slots=True)
class Ref:
    target: str | None
    surface: str
    kind: str  # mlnk | footnote_link | textual
    context: str = ""


@dataclass(slots=True)
class Citation:
    source: str | None
    raw: str
    volume: str | None = None
    page: str | None = None
    item: str | None = None
    kind: str = "other"  # quran | hadith | other


@dataclass(slots=True)
class RawBlock:
    m_id: str | None
    path: list[str]
    ordinals: list[int | str | None]
    title: str
    display_text: str        # متن کامل، با عربیِ درجا (Arb) و بدون تگ
    ar_texts: list[str]
    refs: list[Ref]
    citations: list[Citation]
    footnote_texts: list[str]
    xpath: str
    char_start: int
    char_end: int
    lines: list[str]         # خطوط داخل <M> برای شکاف ثانویه
    has_id: bool
    source_file: str = "Manasek Haj.xml"


# ------------------------------------------------------------------- misc ----

_WS_RE = re.compile(r"[ \t\u00a0]+")


def _flat(text: str) -> str:
    return _WS_RE.sub(" ", text or "")


_CIT_QURAN = re.compile(r"^(سور[ۀه]\s*[\u0600-\u06FF]+|حج/|بقرة|بقره|نور/|احزاب|توبه)\s*[:/]?\s*")
_CIT_BOOKS = ("کافي", "کافی", "کافى", "بحار", "تهذيب", "تهذیب", "من لا يحضره", "استبصار",
              "وسائل", "مستدرک", "وافي", "مسئله", "جوامع", "مدارک", "جواهر")


def _parse_citation(raw: str) -> Citation:
    t = _flat(raw).strip()
    body = re.sub(r"^\d+\.\s*", "", t)
    kind = "other"
    source = None
    for b in _CIT_BOOKS:
        if b in body:
            source = "کافی" if b in {"کافي", "کافی", "کافى"} else ("بحارالانوار" if b == "بحار" else b)
            kind = "hadith"
            break
    if source is None and (_CIT_QURAN.match(body) or re.match(r"^[\u0600-\u06FF]+\s*/\s*\d", body)):
        source, kind = "قرآن", "quran"
    vol = (re.search(r"ج\s*:?\s*(\d+)", body) or [None, None])[1] if re.search(r"ج\s*:?\s*(\d+)", body) else None
    pag = None
    m = re.search(r"ص\s*:?\s*(\d+)", body)
    if m:
        pag = m.group(1)
    item = None
    m2 = re.search(r"(?:ح|رقم)\s*:?\s*(\d+)", body)
    if m2:
        item = m2.group(1)
    # شکل کوتاه «کافى 4: 549/ 1» یا «حج/ 27»
    if source == "کافی" and not vol:
        m3 = re.search(r"كاف|کاف|کافى", body)
        m4 = re.search(r"\s(\d+)\s*[:]\s*(\d+)\s*/\s*(\d+)", body)
        if m4:
            vol, pag, item = m4.group(1), m4.group(2), m4.group(3)
    if kind == "quran":
        m5 = re.search(r"(\d+)\s*[/:]\s*(\d+(?:\s*-\s*\d+)?)", body)
        if m5:
            pag, item = m5.group(1), m5.group(2).replace(" ", "")
    return Citation(source=source, raw=body, volume=vol, page=pag, item=item, kind=kind)


# -------------------------------------------------------------- extraction ----

def extract_blocks(xml_path: str | Path) -> list[RawBlock]:
    xml_path = Path(xml_path)
    raw = xml_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(raw)
    offsets = _offsets(root, raw)

    # ---- پاورقی‌ها: ID → متن
    footnotes: dict[str, str] = {}
    for f in root.iter("Footnote"):
        fid = (f.get("ID") or "").strip()
        # متن پاورقی بدون شمارهٔ پاورقی
        num = ""
        for fn in f.findall("FootnoteNum"):
            num = _flat(fn.text or "")
            fn.tail = _flat(fn.tail or "")
            fn.text = ""
        txt = _flat("".join(f.itertext())).strip()
        txt = re.sub(r"^\d+\.\s*", "", txt)
        footnotes[fid] = txt

    # ---- والد/عمق
    parent: dict[ET.Element, ET.Element | None] = {}
    for fa in root.iter():
        for ch in fa:
            parent[ch] = fa

    blocks: list[RawBlock] = []

    def title_of(el: ET.Element) -> str:
        return (el.get("T") or "").strip()

    def walk(el: ET.Element, path: list[str], ordinals: list[int | str | None], depth: int):
        for ch in list(el):
            if ch.tag == "M":
                blocks.append(_mk_block(ch, path, ordinals, offsets, footnotes, parent))
            elif ch.tag in ("S", "SS"):
                t = title_of(ch)
                new_path = path + [t] if t else path
                walk(ch, new_path, ordinals, depth + 1)
            else:
                walk(ch, path, ordinals, depth)

    walk(root, [], [], 0)
    return blocks


def _mk_block(m: ET.Element, path: list[str], ordinals, offsets, footnotes, parent) -> RawBlock:
    mid = (m.get("ID") or "").strip() or None

    # ---- بازسازی متن به‌همراه درج درجای Arb / MLnk / FootnoteLnk
    parts: list[str] = []
    ar_texts: list[str] = []
    refs: list[Ref] = []
    fn_texts: list[str] = []

    # پاورقی‌های زیر این بلوک را اول ببین تا MLnkِ داخل پاورقی هم ثبت شود
    for f in m.iter("Footnote"):
        for ml in f.iter("MLnk"):
            tgt = (ml.get("ID") or "").strip() or None
            surf = _flat("".join(ml.itertext())).strip()
            refs.append(Ref(target=tgt, surface=surf, kind="mlnk_in_footnote",
                            context=_flat("".join(f.itertext()))[:90]))

    def emit(node: ET.Element):
        if node.text:
            parts.append(node.text)
        for c in list(node):
            if c.tag == "Arb":
                ar = _flat("".join(c.itertext())).strip().strip('"').strip()
                ar_texts.append(ar)
                parts.append(f" «{ar}» ")
            elif c.tag == "MLnk":
                tgt = (c.get("ID") or "").strip() or None
                surf = _flat("".join(c.itertext())).strip()
                ctx = _flat("".join(parts))[-40:]
                refs.append(Ref(target=tgt, surface=surf, kind="mlnk", context=ctx))
                parts.append(surf)  # متن ارجاع در display می‌ماند
            elif c.tag == "FootnoteLnk":
                fid = (c.get("ID") or "").strip()
                txt = footnotes.get(fid, "")
                if txt and txt not in fn_texts:
                    fn_texts.append(txt)
                refs.append(Ref(target=None, surface=f"پاورقی {fid}",
                                kind="footnote_link", context=txt[:90]))
            elif c.tag in ("Footnote", "FootnoteNum"):
                pass  # متن پاورقی در display نمی‌آید؛ جدا در citations می‌نشیند
            else:
                emit(c)
            if c.tail:
                parts.append(c.tail)

    emit(m)

    # ---- خطوط داخلی <M>: شکاف ثانویه فقط روی فهرست‌های شماره‌دار
    kept = "".join(parts)
    lines = [ln.strip() for ln in kept.split("\n") if ln.strip()]

    display = _flat(kept).strip()
    display = re.sub(r"\s*«\s*»\s*", " ", display)

    # ---- پاورقی‌های متنیِ این بلوک
    for f in m.iter("Footnote"):
        txt = re.sub(r"^\s*\d+\.\s*", "", _flat("".join(f.itertext()))).strip()
        if txt and txt not in fn_texts:
            fn_texts.append(txt)

    citations = [_parse_citation(t) for t in fn_texts]

    # ---- ارجاعات متنیِ صریح («مسألۀ 102»، «مسألۀ قبل/بعد»)
    seen_targets = {r.target for r in refs}
    for mm in re.finditer(r"مسأ?ل[هۀ]\s*(قبل|بعد|گذشته|تر)?\s*(\d{1,4})?", display):
        surf = _flat(mm.group(0))
        num, rel = mm.group(2), mm.group(1)
        if num and num not in seen_targets:
            refs.append(Ref(target=num, surface=surf, kind="textual",
                            context=_flat(display[max(0, mm.start() - 40):mm.end() + 10])))
            seen_targets.add(num)
        elif rel:
            refs.append(Ref(target=None, surface=surf, kind="textual_relative",
                            context=_flat(display[max(0, mm.start() - 40):mm.end() + 10])))

    xpath, start, end = offsets.get(id(m), ("?", -1, -1))

    # عنوان: از SS والد
    p = parent.get(m)
    title = (p.get("T") or "").strip() if p is not None and p.tag == "SS" else (path[-1] if path else "")
    full_path = path + ([title] if title and (not path or path[-1] != title) else [])

    return RawBlock(
        m_id=mid,
        path=full_path,
        ordinals=list(ordinals),
        title=title,
        display_text=display,
        ar_texts=ar_texts,
        refs=refs,
        citations=citations,
        footnote_texts=fn_texts,
        xpath=xpath,
        char_start=start,
        char_end=end,
        lines=lines,
        has_id=mid is not None,
    )


# --------------------------------------------------------------- integrity ----

def integrity_report(xml_path: str | Path, json_path: str | Path | None = None) -> list[str]:
    """برازش JSON با XML: آیا اطلاعاتی در JSON از دست رفته است؟"""
    import json as _json

    out: list[str] = []
    blocks = extract_blocks(xml_path)
    ids = [int(b.m_id) for b in blocks if b.m_id]
    out.append(f"XML: M={len(blocks)} باID={len(ids)} محدوده={min(ids)}..{max(ids)} "
               f"یکتا={len(set(ids))} صعودی_در_ترتیب_سند={all(b > a for a, b in zip(ids, ids[1:]))}")
    missing = sorted(set(range(min(ids), max(ids) + 1)) - set(ids))
    out.append(f"XML: ID جاافتاده={len(missing)} {missing}")
    broken = [r.target for b in blocks for r in b.refs if r.kind == "mlnk" and r.target and r.target not in set(map(str, ids))]
    out.append(f"XML: MLnk با مقصد گم‌شده = {len(broken)} {sorted(set(broken))}")
    out.append(f"XML: بلوک بدون ID = {[b.xpath for b in blocks if not b.has_id]}")

    if json_path and Path(json_path).exists():
        obj = _json.loads(Path(json_path).read_text(encoding="utf-8"))

        def count_json(node):
            n = 0
            if isinstance(node, dict):
                if "M" in node:
                    n += len(node["M"]) if isinstance(node["M"], list) else 1
                for k, v in node.items():
                    if k != "M":
                        n += count_json(v)
            elif isinstance(node, list):
                for i in node:
                    n += count_json(i)
            return n

        jn = count_json(obj.get("book", {}))
        out.append(f"JSON: M={jn}  (اختلاف با XML: {jn - len(blocks):+d})")
        # چه چیزهایی در JSON نیست؟
        txt = Path(json_path).read_text(encoding="utf-8")
        out.append(f"JSON: حضور MLnk در کلیدها={'\"MLnk\"' in txt}، "
                   f"مکان FootnoteLnk داخل متن= از دست رفته (بدون tail/offset)، "
                   f"ترتیب Arb↔ترجمه= از دست رفته (آرایۀ `Arb` جدا از `#text`)")
    return out


def _offsets(root: ET.Element, raw: str) -> dict[int, tuple[str, int, int]]:
    """(xpath, char_start, char_end) برای هر عنصرِ book/S/SS/M در فایل خام.

    ElementTree آفست کاراکتری نمی‌دهد، اما ترتیب `iter()` (پیش‌تر‌عمق) با ترتیب
    ظهور تگ‌های باز در فایل خام یکی است؛ پس occurrence مرتبِ هر تگ را به عنصر
    هم‌نامِ متناظر وصل می‌کنیم. چون `<M>` هرگز تودرتو نیست، `</M>` بعد از آن
    پایانِ واقعی بلوک را می‌دهد.
    """
    wanted = ("book", "S", "SS", "M")
    occ: dict[str, list[tuple[int, int]]] = {t: [] for t in wanted}
    for m in re.finditer(r"<(book|S|SS|M)(?=[\s/>])", raw):
        occ[m.group(1)].append((m.start(), m.end()))

    counters: dict[str, int] = {t: 0 for t in wanted}
    xpath_of: dict[int, str] = {id(root): "/book"}

    def build(el: ET.Element, prefix: str):
        seen: dict[str, int] = {}
        for ch in el:
            if ch.tag not in wanted:
                continue
            seen[ch.tag] = seen.get(ch.tag, 0) + 1
            p = f"{prefix}/{ch.tag}[{seen[ch.tag]}]"
            xpath_of[id(ch)] = p
            build(ch, p)

    build(root, "")

    out: dict[int, tuple[str, int, int]] = {}
    idx: dict[str, int] = {t: 0 for t in wanted}
    for el in root.iter():
        if el.tag not in wanted:
            continue
        i = idx[el.tag]
        if i >= len(occ[el.tag]):
            break
        start, _ = occ[el.tag][i]
        idx[el.tag] = i + 1
        if el.tag == "M":
            close = raw.find("</M>", start)
            end = close + len("</M>") if close != -1 else -1
        elif el.tag == "SS":
            close = raw.find("</SS>", start)
            end = close + len("</SS>") if close != -1 else -1
        else:
            end = -1
        out[id(el)] = (xpath_of.get(id(el), "?"), start, end)
    counters.clear()
    return out
