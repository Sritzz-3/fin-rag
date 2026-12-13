import sys
import chromadb

company, year, keyword = sys.argv[1], int(sys.argv[2]), sys.argv[3].lower()
col = chromadb.PersistentClient(path="chroma_db").get_collection("fin_docs")
res = col.get(where={"$and": [{"company": company}, {"year": year}]},
              include=["documents", "metadatas"])
hits = 0
for doc, m in sorted(zip(res["documents"], res["metadatas"]), key=lambda x: x[1]["page"]):
    lines = [l for l in doc.split("\n") if keyword in l.lower()]
    if lines:
        hits += 1
        print(f"\n--- p.{m['page']} ({m['type']}) ---")
        for l in lines[:4]:
            print("  ", l[:220])
    if hits >= 8:
        break