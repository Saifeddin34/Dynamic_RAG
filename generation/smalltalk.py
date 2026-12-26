"""Ready replies for greetings, thanks, bye and 'who are you' (no search, no language model).

generation/router.py decides from the meaning whether a message is small talk.
"""
import re

from generation.router import route

_ARABIC = re.compile(r"[\u0600-\u06FF]")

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


def small_talk(question, n_indexed_chunks):
    """Return a reply if the message is small talk, otherwise None."""
    kind = route(question)
    if kind not in _REPLIES["en"] or kind == "empty":
        return None
    lang = "ar" if _ARABIC.search(question) else "en"
    reply = _REPLIES[lang][kind]
    if n_indexed_chunks == 0 and kind in ("greet", "who"):
        reply += _REPLIES[lang]["empty"]
    return reply
