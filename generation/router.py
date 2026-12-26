"""Understand what a message asks for, by meaning, and so how much of the documents to read.

bge-m3 (already used for search, multilingual) embeds the message and compares it with example
messages of each intent. The examples are not keywords: a wording that is not listed still lands
near the examples that mean the same thing. To fix a wrong decision, add an example.
"""
import config

EXAMPLES = {
    # answered directly, nothing is read
    "greet": ["hello", "good morning", "السلام عليكم", "اهلا يا صاحبي", "صباح الفل"],
    "how": ["how are you?", "how is it going?", "ازيك عامل ايه", "كيف حالك"],
    "thanks": ["thank you so much", "great, thanks", "شكرا جدا", "تسلم ايدك", "الله ينور عليك"],
    "bye": ["goodbye", "see you later", "مع السلامة", "يلا سلام"],
    "who": ["who are you?", "what can you do?", "انت مين", "بتعرف تعمل ايه"],
    # the whole file is read
    "overview": ["explain this lecture", "summarize the whole document", "what is this file about?",
                 "give me the main points of the chapter", "اشرح المحاضرة دي", "لخصلي الملف كله",
                 "المحاضرة بتتكلم عن ايه", "انا مش فاهم المحاضرة خالص، فهمهالي", "عايز اهم النقط في المحاضرة"],
    # whole sections about one topic are read
    "explain": ["explain how asthma is treated", "walk me through the process of digestion",
                "help me understand photosynthesis", "اشرحلي الجزء بتاع الضغط",
                "فهمني ازاي القلب بيشتغل", "وضحلي الفرق بين النوعين"],
    # a fact: the best paragraph is enough
    "question": ["what are the symptoms of asthma?", "when was it discovered?", "how many types are there?",
                 "define hypertension", "ما هي أعراض الربو؟", "ايه علاج السكر؟", "كام نوع من الالتهاب الكبدي؟",
                 "يعني ايه انيميا"],
    # cannot be understood without the conversation
    "followup": ["what about its treatment?", "and the causes?", "why does that happen?",
                 "طب وعلاجه ايه؟", "وأعراضها؟", "وده بيحصل ليه؟", "طب والنوع التاني؟"],
    "more": ["explain more", "I didn't get it, say it again in a simpler way", "give me an example",
             "اشرح اكتر", "مش فاهم، بسطها", "وضح تاني", "اديني مثال"],
}
SMALL_TALK = ("greet", "how", "thanks", "bye", "who")


def scores(message):
    """{intent: similarity of the closest example}."""
    from data_engineering.store import embed         # here, so importing the router stays light
    labelled = [(intent, e) for intent, examples in EXAMPLES.items() for e in examples]
    vecs = embed([e for _, e in labelled])           # cached after the first call
    query = embed([message])[0]
    best = {}
    for (intent, _), vec in zip(labelled, vecs):
        sim = sum(a * b for a, b in zip(query, vec))  # normalized vectors: dot = cosine
        best[intent] = max(sim, best.get(intent, -1.0))
    return best


def route(message):
    """The intent of a message. When unsure it is 'question', which searches the documents."""
    try:
        found = scores(message)
    except Exception as e:                           # embedding model missing or not downloaded yet
        print(f"router unavailable: {e!r}", flush=True)
        return "question"
    intent = max(found, key=found.get)
    if intent == "question":
        return intent
    needed = config.SMALL_TALK_MIN_SCORE if intent in SMALL_TALK else config.ROUTER_MIN_SCORE
    if found[intent] < needed or found[intent] - found["question"] < config.ROUTER_MARGIN:
        return "question"
    return intent
