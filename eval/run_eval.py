import json
import re
import sys
import time
from pathlib import Path
from src.rag.naive import answer

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
MODE = sys.argv[2] if len(sys.argv) > 2 else "dense"
NUM = re.compile(r"\d[\d,]*\.?\d*")
CITE = re.compile(r"FY(\d{4})\s*,?\s*p\.\s?(\d+)")


def norm(s):
    return s.replace(",", "")


def numbers(s):
    out = [norm(n.rstrip(".,")) for n in NUM.findall(s)]
    return [n for n in out if n and not re.fullmatch(r"20\d\d", n)]


rows = []
for line in open("eval/gold_set.jsonl"):
    q = json.loads(line)
    t0 = time.time()
    ans, chunks = answer(q["question"], k=K, mode=MODE)
    secs = round(time.time() - t0, 1)

    ctx = norm(" ".join(c["text"] for c in chunks))
    refused = "not found in the documents" in ans.lower()
    row = {"id": q["id"], "type": q["type"], "question": q["question"],
           "gold": q["answer"], "answer": ans, "seconds": secs,
           "retrieved": [f"FY{c['meta']['year']} p.{c['meta']['page']}" for c in chunks]}

    if q["answer"] == "NOT_FOUND":
        row["correct"] = refused
    else:
        gold_nums = numbers(q["answer"])
        ret_nums = [norm(n) for n in q.get("retrieval_numbers", gold_nums)]
        accept = [norm(a) for a in q.get("accept_any", [])]
        if accept:  # several equally valid spellings of the same value
            ret_nums = accept
            row["retrieval_hit"] = any(a in ctx for a in accept)
            row["correct"] = any(a in norm(ans) for a in accept)
        else:
            row["retrieval_hit"] = all(n in ctx for n in ret_nums)
            row["correct"] = all(n in norm(ans) for n in gold_nums)

        page_text = {}
        for c in chunks:
            key = (c["meta"]["year"], c["meta"]["page"])
            page_text[key] = page_text.get(key, "") + norm(c["text"])
        cited = {(int(y), int(p)) for y, p in CITE.findall(ans)}
        if refused:
            row["citation_valid"] = None
        else:
            row["citation_valid"] = bool(cited) and all(k in page_text for k in cited) \
                and any(n in page_text[k] for k in cited for n in ret_nums)

    rows.append(row)
    print(q["id"], q["type"], "| hit:", row.get("retrieval_hit", "-"),
          "| correct:", row["correct"], "|", secs, "s", flush=True)

Path("eval/results").mkdir(parents=True, exist_ok=True)
json.dump(rows, open(f"eval/results/{MODE}_k{K}.json", "w"), indent=2, ensure_ascii=False)


def pct(xs):
    return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"


ans_rows = [r for r in rows if r["gold"] != "NOT_FOUND"]
un_rows = [r for r in rows if r["gold"] == "NOT_FOUND"]
cv = [r["citation_valid"] for r in ans_rows if r["citation_valid"] is not None]

print(f"\n===== RESULTS ({MODE}, k={K}) =====")
print(f"Retrieval hit@{K}:     {pct([r['retrieval_hit'] for r in ans_rows])}")
print(f"Answer correct:       {pct([r['correct'] for r in ans_rows])}")
print(f"Correct refusals:     {pct([r['correct'] for r in un_rows])}")
print(f"Valid citations:      {pct(cv)} (of {len(cv)} answered)")
print(f"Avg seconds/question: {sum(r['seconds'] for r in rows) / len(rows):.0f}")