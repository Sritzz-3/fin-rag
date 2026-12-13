from sentence_transformers import CrossEncoder
from src.retrieval.hybrid import hybrid_retrieve

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
_ce = None


def _load_ce():
    global _ce
    if _ce is None:
        _ce = CrossEncoder(RERANK_MODEL, max_length=1024, device="mps")
    return _ce


def rerank_retrieve(question, k=5, where=None, candidates=30):
    """Hybrid search gets `candidates` chunks; the cross-encoder keeps the best k."""
    cands = hybrid_retrieve(question, candidates, where)
    ce = _load_ce()
    scores = ce.predict([(question, c["text"]) for c in cands], batch_size=8)
    ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
    return [dict(c, rerank=float(s)) for c, s in ranked[:k]]