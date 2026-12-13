import sys
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from src.ingestion.parse import parse_pdf
from src.ingestion.chunk import make_chunks, ntok, MODEL_NAME

model = SentenceTransformer(MODEL_NAME, device="mps")  # Apple GPU
model.max_seq_length = 1024
client = chromadb.PersistentClient(path="chroma_db")
col = client.get_or_create_collection("fin_docs", metadata={"hnsw:space": "cosine"})

BATCH = 16
names = sys.argv[1:]  # optional: only index these file names
files = [Path("data/raw") / n for n in names] if names else sorted(Path("data/raw").glob("*.pdf"))

for pdf in files:
    chunks = make_chunks(parse_pdf(pdf))
    sizes = sorted(ntok(c["text"]) for c in chunks)
    print(f"{pdf.name}: {len(chunks)} chunks | tokens min {sizes[0]}, "
          f"median {sizes[len(sizes)//2]}, max {sizes[-1]}")
    for i in tqdm(range(0, len(chunks), BATCH)):
        b = chunks[i:i + BATCH]
        embs = model.encode([c["text"] for c in b], normalize_embeddings=True)
        col.upsert(ids=[c["id"] for c in b], documents=[c["text"] for c in b],
                   embeddings=embs.tolist(), metadatas=[c["meta"] for c in b])

print("Done. Total chunks in database:", col.count())