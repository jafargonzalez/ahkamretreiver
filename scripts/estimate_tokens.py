# -*- coding: utf-8 -*-
"""برآورد توکن + شبیه‌سازی اندازه چانک برای چند استراتژی."""
from __future__ import annotations
import re, json, xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import tiktoken

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "token_report.txt"
L=[]
def p(s=""): L.append(str(s))

book = ET.parse(ROOT / "Manasek Haj.xml").getroot()
def txt_of(el):
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()

recs=[]
def walk(el, path):
    t=(el.get("T") or "").strip()
    np=path
    if el.tag in ("S","SS") and t: np=path+[t]
    if el.tag=="M":
        recs.append((np, txt_of(el))); return
    for c in el: walk(c,np)
walk(book,[])

encs={n:tiktoken.get_encoding(n) for n in ["cl100k_base","o200k_base"]}
try:
    from transformers import AutoTokenizer
    pass
except Exception:
    pass

def stats(name, arr):
    a=sorted(arr); q=lambda f:a[min(len(a)-1,int(f*len(a)))]
    p(f"  {name:34s} n={len(a):>5} median={q(.5):>6} p75={q(.75):>6} p90={q(.90):>6} p95={q(.95):>6} max={a[-1]:>7} total={sum(a):>9,}")

p("="*78); p("برآورد توکن (tiktoken) — فارسی معمولاً 1.6~2.5 برابر تخمین حرف/4 است"); p("="*78)
for n,e in encs.items():
    bodies=[len(e.encode(t,disallowed_special=())) for _,t in recs]
    stats(f"بدنۀ M تنها [{n}]", bodies)
    heads=[len(e.encode(" > ".join(pa),disallowed_special=())) for pa,_ in recs]
    stats(f"مسیر تیتر (header) [{n}]", heads)
    comb=[b+hl for b,hl in zip(bodies,heads)]
    stats(f"تیتر + بدنه [{n}]", comb)
    ratio=sum(bodies)/max(1,sum(len(t) for _,t in recs))
    p(f"  نسبت توکن/کاراکتر فارسی این corpus [{n}] = {ratio:.3f}   (یعنی ۱ توکن ≈ {1/ratio:.1f} کاراکتر)")
    # whole book
    whole=len(e.encode("\n".join(t for _,t in recs), disallowed_special=()))
    p(f"  کل کتاب (بدنه, بدون تیتر) [{n}] = {whole:,} توکن")
    # titles total
    p("")

p("")
p("="*78); p("شبیه‌سازی استراتژی‌های چانک‌بندی"); p("="*78)
e=encs["o200k_base"]
def tok(t): return len(e.encode(t, disallowed_special=()))

# 1) M only
m_only=[t for _,t in recs]
# 2) M + header path
m_head=[f"{' > '.join(pa)}\n{t}" for pa,t in recs]
# 3) SS-grouped (merge all M under one SS)
from collections import defaultdict
by_ss=defaultdict(list)
for pa,t in recs: by_ss[tuple(pa)].append(t)
ss_chunks=[f"{' > '.join(k)}\n" + "\n".join(v) for k,v in by_ss.items()]
# 4) S(sub-chapter)-grouped
by_s=defaultdict(list)
for pa,t in recs: by_s[tuple(pa[:3])].append(t)
s_chunks=[f"{' > '.join(k)}\n" + "\n".join(v) for k,v in by_s.items()]
# 5) sentence window 2
def sent_split(t):
    parts=re.split(r"(?<![\d۰-۹])\.\s+|،\s+(?=[A-ي\u0600-\u06FF])|؛\s+", t)
    return [s for s in parts if s.strip()]
sw=[]
for pa,t in recs:
    ss=sent_split(t)
    if len("".join(ss))<400: sw.append(f"{' > '.join(pa)}\n{t}"); continue
    for i in range(0,len(ss),2):
        sw.append(f"{' > '.join(pa)}\n"+"".join(ss[i:i+2]))
# 6) target 700-token packing with header, keeping M atomic, packing consecutive M under same SS
def pack(target):
    out=[]; cur=[]; curlen=0
    for pa,t in recs:
        hl=tok(" > ".join(pa))+4
        n=tok(t)
        if cur and curlen+hl+n>target:
            out.append("\n\n".join(cur)); cur=[]; curlen=0
        cur.append(f"{' > '.join(pa)}\n{t}"); curlen+=hl+n
    if cur: out.append("\n\n".join(cur))
    return out
packs={k:pack(k) for k in (512,900,1200)}

for name,ch in [("1) هر M به‌تنهایی (اتمیک)",m_only),
                ("2) M + مسیر تیتر",m_head),
                ("3) تجمیع زیر یک SS",ss_chunks),
                ("4) تجمیع زیر S-فرزند (فصل/بخش)",s_chunks),
                ("5) پنجرۀ 2 جمله‌ای (برای Mهای بلند)",sw)] + [(f"6) پک کردن تا {k} توکن",v) for k,v in packs.items()]:
    toks=[tok(c) for c in ch]
    stats(name, toks)
    over=sum(1 for x in toks if x>1024)
    tiny=sum(1 for x in toks if x<30)
    p(f"      چانک‌های >1024 tok = {over:>4} | چانک‌های <30 tok = {tiny:>4} | نسبت همپوشانی‌ناخواسته titles = {sum(tok(c.split(chr(10))[0]) for c in ch)/max(1,sum(toks))*100:5.1f}% از کل توکن‌ها")
    p("")

p("")
p("نتیجه: با توجه به median ≈ چند ده توکن، «هر M تنها» برای بی‌رکینگ ضعیف است؛"
  " بهترین نقطۀ شروع = M اتمیک + header path (استراتژی 2) برای retriever، و همان Mها به‌عنوان parent"
  " برای LLM (یعنی child= M, parent = SS یا S-فرزند).")

OUT.write_text("\n".join(L), encoding="utf-8")
print("written", OUT)
