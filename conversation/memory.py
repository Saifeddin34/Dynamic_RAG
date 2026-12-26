"""Conversation memory: turn a follow-up question into a standalone one before the search.

The history is a list of the user's earlier questions (oldest first). Previous answers are not
used, so a wrong answer cannot leak into the next search.
"""
import re
import config
from generation.llm import generate
from generation.router import route, SMALL_TALK


def related_questions(history, n=None):
    """The last question that started a topic, plus the latest follow-ups after it (n in total).

    The topic question is kept however long the chain of follow-ups gets.
    """
    n = config.HISTORY_TURNS if n is None else n
    if n <= 0:
        return []
    follow_ups = []
    for q in reversed(history):
        intent = route(q)
        if intent in SMALL_TALK:
            continue
        if intent not in ("followup", "more"):
            return [q] + follow_ups[::-1][max(0, len(follow_ups) - (n - 1)):]
        follow_ups.append(q)
    return follow_ups[::-1][-n:]


def _words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower())) - {"what", "about", "does", "this", "that", "more", "with", "the",
                                                      "are", "how", "can", "and", "for", "why", "when", "which"}


def standalone_question(question, previous):
    """Rewrite an English follow-up using the earlier English questions.

    A 0.8B model can rewrite badly, so the result is checked; if it fails the check we simply
    put the earlier topic in front of the new question.
    """
    if not previous:
        return question
    listed = "\n".join(f"- {q}" for q in previous)
    out = generate(
        f"Earlier questions:\n{listed}\n\nNew question: {question}\n\n"
        "Rewrite the new question so it can be understood alone, by naming the topic from the earlier "
        "questions. Reply with the rewritten question only.", max_new_tokens=60).strip()
    out = out.splitlines()[0].strip(" \"'") if out else ""
    topic = _words(previous[0])
    if out and len(out) <= 300 and (not topic or topic & _words(out)):
        return out
    return f"{previous[0]} {question}"
