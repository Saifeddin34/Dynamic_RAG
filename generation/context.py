"""Prepare the search query, rerank, and choose the context."""
import re
from functools import lru_cache
import config
from retrieval.search import hybrid_search
from retrieval.rerank import rerank_scores
from generation.llm import generate
from generation.postprocess import fix_hepatitis

ARABIC = re.compile(r"[\u0600-\u06FF]")


@lru_cache(maxsize=256)          # earlier questions are translated again on every turn
def _search_query(question):
    """Search in English: translate Arabic questions (the answer still uses the original)."""
    if not ARABIC.search(question):
        return question
    out = generate(f"Translate this question into English. Reply with the translation only.\n\n{question}",
                   max_new_tokens=60).strip()
    return fix_hepatitis(question, out or question)


def retrieve(question, collection, top_k=None):
    """Hybrid search, then rerank. Returns candidates, best first."""
    hits = hybrid_search(question, collection, max(top_k or 0, config.CANDIDATES))
    if hits:
        for h, score in zip(hits, rerank_scores(question, [h["text"] for h in hits])):
            h["rerank_score"] = score
    return sorted(hits, key=lambda h: -h["rerank_score"])


def assemble(ranked, full=False):
    """One dominant paragraph is sent alone; otherwise (or if full) whole sub-topic sections."""
    top = ranked[0]
    second = ranked[1]["rerank_score"] if len(ranked) > 1 else 0.0
    if not full and top["rerank_score"] >= config.DOMINANT_SCORE and top["rerank_score"] - second >= config.DOMINANT_GAP:
        return [dict(top)]
    chosen, seen = [], set()
    for h in ranked:
        if h["rerank_score"] >= config.MIN_RERANK_SCORE and h["sub_id"] not in seen:
            seen.add(h["sub_id"])
            # a long section has several windows: keep the one around this paragraph
            chosen.append(dict(h, text=h["parent"]))
        if len(chosen) == config.FINAL_K:
            break
    return chosen
