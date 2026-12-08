# -*- coding: utf-8 -*-
"""نکات ریز نهایی: Mهای بدون ID، ساختار پاراگراف/خط داخل M، پاورقی‌ها، تیترهای گم‌شده."""
from __future__ import annotations
import re, xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "edge_report.txt"
L=[]
def p(s=""): L.append(str(s))
raw=(ROOT/"Manasek Haj.xml").read_text(encoding="utf-8",errors="replace")
book=ET.parse(ROOT/"Manasek Haj.xml").getroot()
def txt(el): return re.sub(r"[ \t]+"," ","".join(el.itertext())).strip()

p("== Mهای بدون ID ==")
for m in book.iter("M"):
    if not m.get("ID"):
        p("  - " + txt(m)[:180])

p("\n== آیا داخل <M> ساختار خط/پاراگراف وجود دارد؟ ==")
nl=Counter(len((m.text or "").split("\n")) for m in book.iter("M"))
p(f"  توزیع شمارۀ خطوط در M.text: {dict(sorted(nl.items()))}")
multi=[m for m in book.iter("M") if (m.text or "").count("\n")>=2]
p(f"  Mهای چندخطی: {len(multi)}")
if multi:
    p("  نمونه:\n" + "\n".join("    | "+x for x in (multi[0].text or "").split("\n")[:8]))
# enumerations inside M
p("\n== شمارۀ آیتم‌های فهرست داخل Mها ==")
c=Counter()
for m in book.iter("M"):
    t=txt(m)
    c["شامل «1.» یا «۱.»"] += 1 if re.search(r"(^|\s)[1-9][).]",t) else 0
    c["شامل «الف)»/«ب)»"] += 1 if re.search(r"[الفبجپتثجحخسشصضطظعغفقکگنموهی]\)",t) else 0
    c["شامل «اول:»/«دوم:»"] += 1 if re.search(r"(اول|دوم|سوم|چهارم|پنجم)[ه]?:",t) else 0
    c["شامل «احکام:»/شمارۀ شرط"] += 1 if re.search(r"(شرط|احکام|موارد|صور)[ :]",t) else 0
for k,v in c.items(): p(f"  {k:32s}: {v}")

p("\n== تیترها: آیا هر M زیر یک SS با تیتر است؟ ==")
miss=0
for m in book.iter("M"):
    pass
# parent map
parent={}
for fa in book.iter():
    for ch in fa: parent[ch]=fa
for m in book.iter("M"):
    pa=parent.get(m)
    if pa is None or pa.tag!="SS" or not (pa.get("T") or "").strip(): miss+=1
p(f"  Mهایی که والد SSِ تیتردار ندارند: {miss}")
lvl=Counter()
for m in book.iter("M"):
    chain=[]; n=parent.get(m)
    while n is not None:
        if n.tag in ("S","SS") and (n.get("T") or "").strip(): chain.append(n.get("T").strip())
        n=parent.get(n)
    lvl[len(chain)]+=1
p("  عمق زنجیرۀ تیتر هر M: " + str(dict(sorted(lvl.items()))))

p("\n== پاورقی‌ها ==")
for f in list(book.iter("Footnote"))[:20]:
    p("  " + txt(f)[:120])

p("\n== نمونه 12 M پراکنده (توزیع تصادفی) برای دیدن سبک ==")
Ms=list(book.iter("M"))
for i in [40,150,300,420,560,700,820,930,1010,1080,1120,1140]:
    m=Ms[i]; ch=[]; n=parent.get(m)
    while n is not None:
        if n.tag in ("S","SS") and (n.get("T") or "").strip(): ch.append(n.get("T").strip())
        n=parent.get(n)
    p(f"  [M{m.get('ID')}] {' < '.join(ch[:3])}")
    p(f"      {txt(m)[:300]}")

p("\n== نشانه‌های «نوبت/ترتیب اعمال» که برای chunk-aware sequencing مهم است ==")
pat={"ابتدا/سپس/بعد از آن":r"(ابتدا|سپس|بعد از آن|پس از آن| then|در ادامه)",
     "قبل از":r"(پیش از|قبل از)",
     "اعادة ارجاع به «مرحلۀ قبل»":r"(مرحلۀ قبل|مرحلۀ بعد|مرحلۀ )",
     "زمان/وقت":r"(وقت |زمان |تا قبل از|تا طلوع|تا غروب|نیمه‌شب|فجر)",
     "مکان":r"(مکه|منا|عرفات|مشعر|مزدلفه|مدینه|جمره|صفا|مروہ|حرم|مسجد)",
     "حکم":r"(واجب|حرام|مستحب|مکروه|جایز|نباید|باید|کفایت|باطل|صحیح|فاسد|کفّاره|دم|قضا)"}
for k,r in pat.items(): p(f"  {k:34s}: {len(re.findall(r,raw)):>5}")
OUT.write_text("\n".join(L),encoding="utf-8"); print("written",OUT)
