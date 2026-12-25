"""Rule-based small talk (greetings, thanks, bye, 'who are you').

These messages are answered directly, without searching the documents or calling the model.
Anything that is not clearly small talk goes through the normal RAG pipeline.
"""
import re

_ARABIC = re.compile(r"[\u0600-\u06FF]")

_PATTERNS = {
    "greet": r"(hi+|hello+|hey+|hiya|yo|good (morning|afternoon|evening)|greetings|salam|"
             r"مرحبا|مرحبا بك|اهلا|اهلا وسهلا|اهلا بك|السلام عليكم|السلام عليكم ورحمة الله|صباح الخير|مساء الخير)"
             r"( (there|everyone|all|again|team|bot|assistant))?",
    "how": r"(how are you( doing| today)?|how r u|hows it going|how s it going|what s up|whats up|sup|"
           r"كيف حالك|ازيك|عامل ايه|كيف الحال)",
    "thanks": r"(thanks|thank you|thank you very much|thanks a lot|many thanks|thx|ty|"
              r"شكرا|شكرا جزيلا|شكرا لك|متشكر|تسلم)",
    "bye": r"(bye|goodbye|good bye|see you|see you later|cya|take care|مع السلامة|وداعا)",
    "who": r"(who are you|what are you|what can you do|what do you do|how do you work|help|"
           r"مين انت|من انت|ماذا تفعل|ماذا يمكنك ان تفعل)",
}
_COMPILED = {k: re.compile(v) for k, v in _PATTERNS.items()}

_REPLIES = {
    "en": {
        "greet": "Hello! 👋 I answer questions using only the documents you've indexed. "
                 "Try asking something like “What are the main symptoms of asthma?”",
        "how": "I'm doing well, thank you! Ask me anything about your documents.",
        "thanks": "You're welcome! Ask me anything else about your documents.",
        "bye": "Goodbye! Come back any time.",
        "who": "I'm a small local assistant (Qwen3.5-0.8B) that answers questions from the documents "
               "you upload, and shows the sources. I don't use outside knowledge, so I may say "
               "\"I don't know\" when the answer isn't in your documents.",
        "empty": " (No documents are indexed yet. Click “Index demo medical data” or upload files in the sidebar.)",
    },
    "ar": {
        "greet": "أهلاً بك! 👋 أجيب عن أسئلتك اعتماداً على المستندات التي تمت فهرستها فقط. "
                 "جرّب مثلاً: ما أعراض الربو؟",
        "how": "أنا بخير، شكراً! اسألني أي شيء عن مستنداتك.",
        "thanks": "عفواً! اسألني أي شيء آخر عن مستنداتك.",
        "bye": "مع السلامة! أهلاً بك في أي وقت.",
        "who": "أنا مساعد محلي صغير (Qwen3.5-0.8B) أجيب عن الأسئلة من المستندات التي ترفعها وأعرض المصادر. "
               "لا أستخدم معلومات من خارجها، لذلك قد أقول إنني لا أعرف إذا لم تكن الإجابة فيها.",
        "empty": " (لا توجد مستندات مفهرسة بعد. اضغط «Index demo medical data» أو ارفع ملفات من الشريط الجانبي.)",
    },
}


def _normalize(text):
    text = re.sub(r"[^\w\s]", " ", text.lower())       # drop punctuation, emoji, Arabic diacritics
    return re.sub(r"\s+", " ", text).strip()


def small_talk(question, n_indexed_chunks):
    """Return a reply if the message is small talk, otherwise None."""
    q = _normalize(question)
    for kind, pattern in _COMPILED.items():
        if pattern.fullmatch(q):
            lang = "ar" if _ARABIC.search(question) else "en"
            reply = _REPLIES[lang][kind]
            if n_indexed_chunks == 0 and kind in ("greet", "who"):
                reply += _REPLIES[lang]["empty"]
            return reply
    return None
