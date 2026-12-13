import json
import re
import sys
import chromadb

path = sys.argv[1] if len(sys.argv) > 1 else "eval/gold_set.jsonl"
col = chromadb.PersistentClient(path="chroma_db").get_collection("fin_docs")
NUM = re.compile(r"\d[\d,]*\.?\d*")

for line in open(path):
    q = json.loads(line)
    if q["answer"] == "NOT_FOUND":
        continue
    res = col.get(where={"$and": [{"company": q["company"]},
                                  {"year": q["year"]},
                                  {"page": q["page"]}]})
    page_text = " ".join(res["documents"])
    nums = [n.rstrip(".,") for n in NUM.findall(q["answer"])]
    nums = [n for n in nums if not re.fullmatch(r"20\d\d", n)]  # ignore years
    missing = [n for n in nums if n not in page_text]
    status = "OK   " if not missing else "CHECK"
    print(status, q["id"], f"{q['company']} p.{q['page']}", "missing:", missing or "-")