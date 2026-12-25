"""Hybrid search: dense + BM25 + RRF."""
import re
from rank_bm25 import BM25Okapi
import config
from data_engineering.store import embed, get_collection


def _tokens(text):
    return re.findall(r"\w+", text.lower())


def hybrid_search(query, collection, n=None):
    """Dense + BM25 results merged with Reciprocal Rank Fusion."""
    n = n or config.CANDIDATES
    col = get_collection(collection)
    data = col.get(include=["documents", "metadatas"])
    if not data["ids"]:
        return []
    res = col.query(query_embeddings=embed([query]), n_results=len(data["ids"]))
    dist = dict(zip(res["ids"][0], res["distances"][0]))
    bm25 = BM25Okapi([_tokens(d) or [""] for d in data["documents"]])
    scores = bm25.get_scores(_tokens(query))
    lexical = [data["ids"][i] for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0]
    fused = {}
    for ranking in (res["ids"][0][:n * 2], lexical[:n * 2]):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0) + 1 / (60 + rank + 1)
    rows = dict(zip(data["ids"], zip(data["documents"], data["metadatas"])))
    return [{"text": rows[c][0], "source": rows[c][1]["source"], "page": rows[c][1]["page"],
             "sub_id": rows[c][1].get("sub_id", c),
             "parent": rows[c][1].get("parent_text", rows[c][0]), "distance": dist.get(c, 1.0)}
            for c in sorted(fused, key=lambda c: -fused[c])[:n]]
