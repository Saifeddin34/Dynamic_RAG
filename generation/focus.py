"""Context focusing: keep only the sentences that best match the question.

A 0.8B model gets distracted by long passages. Instead of sending 5 whole chunks, we split the
retrieved chunks into sentences, score each sentence against the question, and send only the best
few, each tagged with the number of the chunk it came from (so citations stay correct).
"""
import re
import numpy as np

SENT_SPLIT = re.compile(r"(?<=[.!?])\s*(?=[A-Z])")   # also splits "migraines?Migraines" (no space)
MIN_CHARS = 25


BOILERPLATE = ("medlineplus.gov", "not medical advice", "for education and demo")


def _useful(s):
    low = s.lower()
    if len(s) < MIN_CHARS or s.endswith("?"):          # too short, or a heading such as "How are strokes diagnosed?"
        return False
    return not (low.startswith(("source:", "nih:")) or any(b in low for b in BOILERPLATE))


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if _useful(s.strip())]


def pick_sentences(question, hits, embed_fn, n=8):
    """Return [(chunk_number, sentence, score), ...] in reading order and store them in hit['used']."""
    for h in hits:
        h["used"] = []
    items = [(ci, s) for ci, h in enumerate(hits, start=1) for s in split_sentences(h["text"])]
    if not items:
        return []
    vecs = np.array(embed_fn([s for _, s in items]))
    qvec = np.array(embed_fn([question])[0])
    scores = vecs @ qvec                              # embeddings are normalized: dot = cosine
    keep = sorted(np.argsort(-scores)[:n])            # sorted index = original reading order
    chosen = [(items[i][0], items[i][1], float(scores[i])) for i in keep]
    for ci, s, _ in chosen:
        hits[ci - 1]["used"].append(s)
    return chosen


def top_by_score(chosen, k=3):
    """The k best-scoring sentences, still in reading order."""
    if len(chosen) <= k:
        return chosen
    threshold = sorted((c[2] for c in chosen), reverse=True)[k - 1]
    return [c for c in chosen if c[2] >= threshold][:k]
