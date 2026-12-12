import sys
import chromadb
from sentence_transformers import SentenceTransformer
from src.ingestion.chunk import MODEL_NAME

question = sys.argv[1]
year = int(sys.argv[2]) if len(sys.argv) > 2 else None

model = SentenceTransformer(MODEL_NAME, device="mps")
col = chromadb.PersistentClient(path="chroma_db").get_collection("fin_docs")

emb = model.encode([question], normalize_embeddings=True).tolist()
where = {"year": year} if year else None
res = col.query(query_embeddings=emb, n_results=5, where=where)

rows = zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
for rank, (doc, m, dist) in enumerate(rows, start=1):
    print(f"\n#{rank} | {m['company']} FY{m['year']} p.{m['page']} {m['type']} | distance {dist:.3f}")
    print(doc[:400])