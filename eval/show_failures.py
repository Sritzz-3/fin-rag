import json

rows = json.load(open("eval/results/baseline_k5.json"))
for r in rows:
    if r["gold"] != "NOT_FOUND" and not r["correct"]:
        print(f"\n=== {r['id']} | hit={r.get('retrieval_hit')} | citation_valid={r.get('citation_valid')}")
        print("Q:", r["question"])
        print("GOLD:", r["gold"])
        print("ANSWER:", r["answer"][:400])
        print("RETRIEVED:", ", ".join(r["retrieved"]))