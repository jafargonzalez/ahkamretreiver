# -*- coding: utf-8 -*-
"""پروب نهایی: سؤال مصنوعی qa باید چانک والد (kind=qa) را با roll-up برگرداند."""
from __future__ import annotations

import json
import urllib.request

recs = [json.loads(l) for l in open("data/build/questions.jsonl", encoding="utf-8")]
qa = [r for r in recs if str(r.get("internal_id", "")).startswith(("estaat-", "ahram-"))]
print("n qa-synthetic:", len(qa), "keys:", sorted(qa[0].keys()))
rec = qa[120]
q = rec.get("questions") or rec.get("question") or rec.get("text") or rec.get("q")
q = q[0] if isinstance(q, list) else q
print("sample:", q)


def post(payload):
    req = urllib.request.Request(
        "http://127.0.0.1:8090/retrieve",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))


lines = [f"QUERY: {q}"]
for method in ("bm25", "tooka"):
    r = post({"query": q, "model": method, "top_k": 3})
    hits = r.get("hits") or r.get("results") or []
    lines.append(f"--- {method} keys={sorted(r.keys())}")
    for h in hits[:3]:
        mqs = h.get("matched_questions") or []
        lines.append(
            f"{h.get('score'):.2f} [{h.get('chunk_kind') or h.get('kind')}] "
            f"{(h.get('header') or '')[:60]} mq={len(mqs)}"
        )
        for m in mqs[:2]:
            lines.append(f"      Q[{m.get('source')}] {m.get('question')[:70]} {m.get('score'):.2f}")
open("data/build/final_probe.txt", "w", encoding="utf-8").write("\n".join(lines))
print("WROTE final_probe.txt")
