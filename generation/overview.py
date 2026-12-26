"""'Explain / summarize this lecture': no search, read the whole file in order.

A search cannot answer these requests, because no paragraph looks like "explain this lecture".
"""
import re
import config
from data_engineering.store import get_collection
from generation.llm import generate
from generation.postprocess import clean_answer
from generation.translate import to_arabic

_ARABIC = re.compile(r"[\u0600-\u06FF]")
EXPLAIN_SYSTEM = (
    "You are a patient teacher. Explain the passage to a student in simple, clear words. "
    "Say what the main idea is, then the important points and how they connect. "
    "Use only what is in the passage; do not add facts. Do not copy it sentence by sentence."
)


def _order(chunk_id):
    m = re.search(r"-p(\d+)-c(\d+)$", chunk_id)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def choose_file(question, sources, focus_file=None):
    """The file named in the question, else the only one, else the last uploaded one."""
    asked = question.lower().replace("_", " ")
    for s in sorted(sources, key=len, reverse=True):
        stem = s.rsplit(".", 1)[0].lower().replace("_", " ")
        if re.search(rf"(?<!\w){re.escape(stem)}(?!\w)", asked):      # whole words only
            return s
    if len(sources) == 1:
        return sources[0]
    return focus_file if focus_file in sources else None


def build_blocks(rows):
    """rows = [(id, text, metadata)] of one file -> [{text, page}] in reading order."""
    blocks, cur, page, seen = [], [], None, set()
    for cid, text, meta in sorted(rows, key=lambda r: _order(r[0])):
        for line in text.splitlines():       # headings and overlaps repeat between chunks
            if not line.strip() or line in seen:
                continue
            seen.add(line)
            if cur and len("\n".join(cur)) + len(line) > config.OVERVIEW_BLOCK_CHARS:
                blocks.append({"text": "\n".join(cur), "page": page})
                cur = []
            if not cur:
                page = meta["page"]
            cur.append(line)
    if cur:
        blocks.append({"text": "\n".join(cur), "page": page})
    return blocks


def _spread(items, n):
    """At most n items, evenly spread from the first to the last."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def explain_document(question, collection, focus_file=None, mode="generate"):
    data = get_collection(collection).get(include=["documents", "metadatas"])
    if not data["ids"]:
        return "No documents are indexed yet.", []
    arabic = bool(_ARABIC.search(question))
    sources = sorted({m["source"] for m in data["metadatas"]})
    name = choose_file(question, sources, focus_file)
    if name is None:
        ask = "أي ملف تقصد؟ اكتب الطلب ومعه اسم الملف: " if arabic else "Which file? Ask again with its name: "
        return ask + ", ".join(sources), []

    rows = [r for r in zip(data["ids"], data["documents"], data["metadatas"]) if r[2]["source"] == name]
    blocks = build_blocks(rows)
    chosen = _spread(blocks, config.OVERVIEW_MAX_BLOCKS)
    hits, parts = [], []
    for i, b in enumerate(chosen, 1):
        hits.append({"source": name, "page": b["page"], "text": b["text"], "used": [b["text"]],
                     "rerank_score": 1.0, "distance": 0.0})   # no search here: the whole file is read
        if mode == "extract":
            parts.append(f"- {b['text'][:250]} [{i}]")
            continue
        out = clean_answer(generate(f"Passage:\n{b['text']}\n\nExplanation:", system=EXPLAIN_SYSTEM,
                                    max_new_tokens=config.OVERVIEW_TOKENS, repetition_penalty=1.1))
        out = re.sub(r"\[\d+\]", "", out).strip()
        if arabic and not _ARABIC.search(out):
            out = to_arabic(out)
        parts.append(f"{out} [{i}]")
    reply = "\n\n".join(parts)
    if len(blocks) > len(chosen):
        reply += (f"\n\n(الملف طويل: هذا الشرح يغطي {len(chosen)} أجزاء من {len(blocks)}.)" if arabic else
                  f"\n\n(Long file: this covers {len(chosen)} of its {len(blocks)} parts.)")
    return reply, hits
