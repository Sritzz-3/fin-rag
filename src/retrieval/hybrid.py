import re
from rank_bm25 import BM25Okapi
from src.retrieval.dense import retrieve as dense_retrieve, _load

_bm25 = None
_docs = None
TOKEN = re.compile(r"\d[\d,]*\.?\d*|[a-z]+")


def tokenize(text):
    """Lowercase words and whole numbers (1.33 and 27,14,715 stay intact)."""
    return [t.rstrip(".,") for t in TOKEN.findall(text.lower())]


def _build():
    global _bm25, _docs
    if _bm25 is None:
        _, col = _load()
        res = col.get(include=["documents", "metadatas"])
        _docs = [{"id": i, "text": d, "meta": m}
                 for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
        _bm25 = BM25Okapi([tokenize(d["text"]) for d in _docs])
    return _bm25, _docs


def _match(meta, where):
    return not where or all(meta.get(k) == v for k, v in where.items())


def bm25_retrieve(question, k=30, where=None):
    bm25, docs = _build()
    scores = bm25.get_scores(tokenize(question))
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        if _match(docs[i]["meta"], where):
            out.append(dict(docs[i], bm25=float(scores[i])))
            if len(out) == k:
                break
    return out


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion: merge several ranked lists into one."""
    scores, items = {}, {}
    for lst in rank_lists:
        for rank, c in enumerate(lst, start=1):
            scores[c["id"]] = scores.get(c["id"], 0) + 1 / (k + rank)
            items.setdefault(c["id"], c)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [dict(items[i], rrf=scores[i]) for i in ordered]


def hybrid_retrieve(question, k=5, where=None, pool=30):
    dense = dense_retrieve(question, pool, where)
    sparse = bm25_retrieve(question, pool, where)
    return rrf([dense, sparse])[:k]