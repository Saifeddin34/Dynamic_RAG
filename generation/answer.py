"""Answer a question with citations."""
import config
from data_engineering.store import embed, get_collection
from generation.context import ARABIC, _search_query, retrieve, assemble
from generation.overview import explain_document
from generation.router import route
from conversation.memory import related_questions, standalone_question
from generation.translate import to_arabic
from generation.llm import generate
from generation.smalltalk import small_talk
from generation.postprocess import clean_answer, is_circular, quote_best, drop_bad_citations, IDK
from generation.focus import pick_sentences, top_by_score

IDK_AR = "لا أعرف بناءً على المستندات."

SYSTEM = (
    "You are a study assistant. You answer a student's question from the passages of their documents.\n"
    "- Read all the passages, then answer in your own simple words. A question may use different words "
    "than the passage: match the meaning, not the exact words.\n"
    "- For 'why' or 'how' questions, explain the steps or reasons that the passages give.\n"
    "- If the answer is a list, include every item.\n"
    "- Use only facts from the passages, and ignore passages about another topic.\n"
    "- Never turn a recommendation into a warning, or a warning into a recommendation.\n"
    "- Cite the passages you used, like [1] or [2].\n"
    "- Only if no passage helps, reply exactly: I don't know based on the documents."
)

EXPLAIN_RULES = (
    "\nThe student wants an explanation: give the main idea first, then go through the details "
    "step by step in simple words."
)


def _name(source):
    return source.rsplit(".", 1)[0].replace("_", " ")


def plan(question, history=None):
    """Decide what to read and what to search for.

    Returns (overview, search, explain). search is None when the whole file is read.
    """
    intent = route(question)
    previous = related_questions(history or [])
    topic = route(previous[0]) if previous else None      # what the current subject started as
    if intent == "overview" or (intent == "more" and topic in (None, "overview")):
        return True, None, False
    follows = intent in ("followup", "more") and topic not in (None, "overview")
    explain = intent in ("explain", "more") or (follows and topic == "explain")
    search = _search_query(question)
    if follows and config.MEMORY_METHOD == "rewrite":
        search = standalone_question(search, [_search_query(q) for q in previous])
    elif follows and config.MEMORY_METHOD == "concat":
        search = f"{_search_query(previous[0])} {search}"
    return False, search, explain


def answer(question, collection, top_k=None, mode="generate", top_sentences=None, max_gap=None,
           history=None, focus_file=None):
    """mode: 'generate' (the model writes the answer) or 'extract' (exact sentences, no model).

    max_gap is accepted so evaluate.py keeps working, but the reranker replaces it.
    history: the user's earlier questions (oldest first). focus_file: the last uploaded file.
    """
    reply = small_talk(question, get_collection(collection).count())
    if reply:                                  # greetings etc.: no search, no model call
        return reply, []
    overview, search, explain = plan(question, history)
    if overview:
        return explain_document(question, collection, focus_file, mode)
    ranked = retrieve(search, collection, top_k)
    if not ranked:
        return "No documents are indexed yet.", []
    refusal = IDK_AR if ARABIC.search(question) else IDK + "."
    too_far = config.MAX_BEST_DIST is not None and ranked[0]["distance"] > config.MAX_BEST_DIST
    if ranked[0]["rerank_score"] < config.MIN_RERANK_SCORE or too_far:
        for h in ranked[:config.FINAL_K]:
            h["used"] = []
        return refusal, ranked[:config.FINAL_K]

    hits = assemble(ranked, full=explain)     # an explanation needs whole sections
    for h in hits:
        h["used"] = [h["text"]]                # everything here is sent to the model
    if mode == "extract":
        copies = [dict(h) for h in hits]
        top = top_by_score(pick_sentences(search, copies, embed, n=top_sentences or config.TOP_SENTENCES), 3)
        if not top:
            return refusal, hits
        return "From the documents:\n" + "\n".join(f"- {s} [{ci}]" for ci, s, _ in top), hits

    context = "\n\n".join(f"[{i}] ({_name(h['source'])}) {h['text']}" for i, h in enumerate(hits, 1))
    prompt = f"Context:\n{context}\n\nQuestion: {search}\n\nAnswer with citations:"
    raw = generate(prompt, system=SYSTEM + EXPLAIN_RULES if explain else SYSTEM, repetition_penalty=1.08,
                   max_new_tokens=config.EXPLAIN_TOKENS if explain else None)
    reply = drop_bad_citations(clean_answer(raw), len(hits))
    if is_circular(search, reply):             # quote the passage instead of repeating the question
        reply = quote_best(search, [h["text"] for h in hits]) or reply
    if ARABIC.search(question):                # the model answered in English: translate it
        reply = refusal if "don't know" in reply.lower() else to_arabic(reply)
    return reply, hits
