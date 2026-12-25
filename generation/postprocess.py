"""Clean up the small model's answers."""
import re

from generation.focus import split_sentences

IDK = "I don't know based on the documents"


def clean_answer(text):
    text = text.strip()
    if text.lower().startswith(IDK.lower()):
        return IDK + "."                     # drop any rambling after a refusal
    if IDK.lower() in text.lower():          # a real answer followed by a contradictory refusal
        text = re.sub(re.escape(IDK) + r"\.?", "", text, flags=re.I).strip()
    # remove exact repeated paragraphs/sentences
    seen, out = set(), []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        key = part.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(part.strip())
    return " ".join(out)


# --- circular answers ("Sleep apnea is the most common type of sleep apnea") ---
_FILLER = set("a an the is are was were be of in on to for and or as it its this that which what who "
              "with by from does do type types form kind described called known therefore thus so "
              "answer source sources".split())


def _words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _FILLER and not w.isdigit()]


def is_circular(question, reply):
    """True if a which/what answer ends in a sentence that only repeats the question."""
    if not re.match(r"\s*(which|what)\b", question, re.I):
        return False                        # yes/no answers may rightly reuse the question's words
    body = re.sub(r"\[\d+\]|Sources?:[\s,]*", "", reply)
    parts = [p for p in re.split(r"(?<=[.!?])[\"”]?\s+", body) if _words(p)]
    return bool(parts) and set(_words(parts[-1])) <= set(_words(question))


def quote_best(question, passages):
    """The sentence that best matches the question, plus the one after it, quoted with its [n].

    Words that appear in few sentences count for more. No model call.
    """
    items = [(n, i, sents) for n, p in enumerate(passages, 1)
             for sents in [[s for line in p.splitlines() for s in split_sentences(line)]] for i in range(len(sents))]
    if not items:
        return None
    bags = [set(_words(s[i])) for _, i, s in items]
    wanted = set(_words(question))
    scores = [sum(1 / sum(w in b for b in bags) for w in wanted & bag) for bag in bags]
    n, i, sents = items[scores.index(max(scores))]
    return " ".join(sents[i:i + 2]) + f" [{n}]"


# --- citations that point to no passage ---
def drop_bad_citations(text, n):
    """Remove [k] when there is no passage k (only n passages were sent)."""
    def keep(m):
        return m.group(0) if 1 <= int(m.group(1)) <= n else ""
    text = re.sub(r"(?:,[ \t]*|[ \t]+and[ \t]+|[ \t]*)\[(\d+)\]", keep, text)
    return re.sub(r"Sources?:[ \t]*(?:,[ \t]*)?(?=\[)", "Sources: ", re.sub(r"Sources?:[ \t]*[,.]?[ \t]*$", "", text)).strip()


# --- hepatitis letter in Arabic questions (the small model can swap B and C) ---
_HEPATITIS = re.compile(
    r"(?:الكبد|فيروس)(?:\s+(?:الوبائي|الوبائى|الفيروسي|من|النوع|نوع))*\s+"
    r"(سي|سى|ج|جيم|بي|بى|ب|باء|أ|ايه)(?![\u0621-\u064A])")
_LETTER = {"سي": "C", "سى": "C", "ج": "C", "جيم": "C", "بي": "B", "بى": "B", "ب": "B", "باء": "B",
           "أ": "A", "ايه": "A"}


def fix_hepatitis(arabic, english):
    """Make the translated question name the same hepatitis letters as the Arabic one."""
    letters = list(dict.fromkeys(_LETTER[x] for x in _HEPATITIS.findall(arabic)))
    if len(letters) != 1:                     # none, or a comparison: leave the translation alone
        return english
    name = "hepatitis " + letters[0]
    fixed, count = re.subn(r"\bhepatitis(?:[ -](?:virus )?[A-E]\b)?", name, english, flags=re.I)
    return fixed if count else f"{english} ({name})"
