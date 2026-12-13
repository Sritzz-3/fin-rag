import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval/results/hybrid_k5.json"
rows = json.load(open(path))
for r in rows:
    if r["gold"] != "NOT_FOUND" and not r["correct"]:
        print(f"\n=== {r['id']} | hit={r.get('retrieval_hit')} | citation_valid={r.get('citation_valid')}")
        print("Q:", r["question"])
        print("GOLD:", r["gold"])
        print("ANSWER:", r["answer"][:400])
        print("RETRIEVED:", ", ".join(r["retrieved"]))