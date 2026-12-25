"""Answer a question with citations."""
import config
from data_engineering.store import embed, get_collection
from retrieval.context import ARABIC, _search_query, retrieve, assemble
from generation.translate import to_arabic
from generation.llm import generate
from generation.smalltalk import small_talk
from generation.postprocess import clean_answer, is_circular, quote_best, drop_bad_citations, IDK
from generation.focus import pick_sentences, top_by_score

IDK_AR = "لا أعرف بناءً على المستندات."

SYSTEM = (
    "You are a careful assistant. Answer the question using ONLY the context. Rules: "
    "1) Answer briefly. If the answer is a list, include every item. "
    "2) Use only facts that appear in the passages. Do not add details that are not there. Do not repeat yourself. "
    "3) Cite the sources you used like [1] or [2]. "
    "4) Look through ALL the context passages. Only if none of them is relevant to the question, reply only: I don't know based on the documents. "
    "5) The passages come from different documents (named in brackets). "
    "Ignore any passage about a different topic than the question. "
    "6) Never change the meaning: do not turn a recommendation into a warning, or a warning into a recommendation. "
    "7) Reply in the same language as the question. For Arabic, use Modern Standard Arabic only."
)


def _name(source):
    return source.rsplit(".", 1)[0].replace("_", " ")


def answer(question, collection, top_k=None, mode="generate", top_sentences=None, max_gap=None):
    """mode: 'generate' (the model writes the answer) or 'extract' (exact sentences, no model).

    max_gap is accepted so evaluate.py keeps working, but the reranker replaces it.
    """
    reply = small_talk(question, get_collection(collection).count())
    if reply:                                  # greetings etc.: no search, no model call
        return reply, []
    search = _search_query(question)
    ranked = retrieve(search, collection, top_k)
    if not ranked:
        return "No documents are indexed yet.", []
    refusal = IDK_AR if ARABIC.search(question) else IDK + "."
    too_far = config.MAX_BEST_DIST is not None and ranked[0]["distance"] > config.MAX_BEST_DIST
    if ranked[0]["rerank_score"] < config.MIN_RERANK_SCORE or too_far:
        for h in ranked[:config.FINAL_K]:
            h["used"] = []
        return refusal, ranked[:config.FINAL_K]

    hits = assemble(ranked)
    for h in hits:
        h["used"] = [h["text"]]                # everything here is sent to the model
    if mode == "extract":
        copies = [dict(h) for h in hits]
        top = top_by_score(pick_sentences(search, copies, embed, n=top_sentences or config.TOP_SENTENCES), 3)
        if not top:
            return refusal, hits
        return "From the documents:\n" + "\n".join(f"- {s} [{ci}]" for ci, s, _ in top), hits

    context = "\n\n".join(f"[{i}] ({_name(h['source'])}) {h['text']}" for i, h in enumerate(hits, 1))
    prompt = f"Context:\n{context}\n\nQuestion: {search}\n\nShort answer with citations:"
    raw = generate(prompt, system=SYSTEM, repetition_penalty=1.08)
    reply = drop_bad_citations(clean_answer(raw), len(hits))
    if is_circular(search, reply):             # quote the passage instead of repeating the question
        reply = quote_best(search, [h["text"] for h in hits]) or reply
    if ARABIC.search(question):                # the model answered in English: translate it
        reply = refusal if "don't know" in reply.lower() else to_arabic(reply)
    return reply, hits
