import sys
from pathlib import Path
from collections import Counter
from src.ingestion.parse import parse_pdf

name = sys.argv[1]
keyword = sys.argv[2].lower() if len(sys.argv) > 2 else "gross npa"
records = list(parse_pdf(Path("data/raw") / name))

print("Total records:", len(records))
print(Counter(r["type"] for r in records))

for kind in ("table", "text"):
    hits = [r for r in records if r["type"] == kind and keyword in r["text"].lower()]
    print(f"\n##### {kind.upper()} records containing '{keyword}': {len(hits)}")
    for r in hits[:2]:
        print(f"--- page {r['page']} ---")
        print(r["text"][:1000])