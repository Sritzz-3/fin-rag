import chromadb
from sentence_transformers import SentenceTransformer
from src.ingestion.chunk import MODEL_NAME

_model = None
_col = None


def _load():
    global _model, _col
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device="mps")
        _col = chromadb.PersistentClient(path="chroma_db").get_collection("fin_docs")
    return _model, _col


def _to_chroma(where):
    """ChromaDB needs several conditions wrapped in $and."""
    if where and len(where) > 1:
        return {"$and": [{k: v} for k, v in where.items()]}
    return where


def retrieve(question, k=5, where=None):
    """Return the k closest chunks as a list of dicts."""
    model, col = _load()
    emb = model.encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=emb, n_results=k, where=_to_chroma(where))
    return [
        {"id": i, "text": d, "meta": m, "distance": dist}
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                 res["metadatas"][0], res["distances"][0])
    ]