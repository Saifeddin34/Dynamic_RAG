"""Memory and 'explain this lecture' logic, with the models and the database mocked."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

FAKES = {"generation.llm": SimpleNamespace(generate=lambda *a, **k: ""),
         "generation.translate": SimpleNamespace(to_arabic=lambda t: "شرح"),
         "data_engineering.store": SimpleNamespace(get_collection=None, embed=None),
         "retrieval.search": SimpleNamespace(hybrid_search=None),
         "retrieval.rerank": SimpleNamespace(rerank_scores=None)}

with patch.dict(sys.modules, FAKES):
    from conversation import memory
    from generation import overview, router, smalltalk, answer as pipeline

INTENTS = {"اشرح المحاضرة دي": "overview", "explain this lecture": "overview", "thanks": "thanks",
           "what about its treatment?": "followup"}


def fake_route(message):
    return INTENTS.get(message, "question")


for module in (memory, smalltalk, pipeline):       # the real router needs the embedding model
    module.route = fake_route


def collection(*sources):
    ids, docs, metas = [], [], []
    for s in sources:
        for n in (1, 0):                      # stored out of order on purpose
            ids.append(f"{s}-p1-c{n}")
            docs.append(f"Topic\nParagraph number {n} of {s}.")
            metas.append({"source": s, "page": 1})
    return Mock(get=lambda include: {"ids": ids, "documents": docs, "metadatas": metas}, count=lambda: len(ids))


class MemoryTest(unittest.TestCase):
    def test_new_topic_drops_old_memory(self):
        history = ["What is asthma?", "thanks", "What is diabetes mellitus?", "what about its treatment?"]
        self.assertEqual(memory.related_questions(history), history[2:])

    def test_long_chain_keeps_the_topic(self):
        history = ["What is asthma?"] + ["what about its treatment?"] * 6
        self.assertEqual(memory.related_questions(history, 3)[0], "What is asthma?")
        self.assertEqual(len(memory.related_questions(history, 3)), 3)
        self.assertEqual(memory.related_questions(history, 0), [])

    def test_methods(self):
        history = ["What is asthma?"]
        with patch.object(memory, "generate", lambda *a, **k: "What is the treatment of asthma?"):
            for method, expected in (("none", "what about its treatment?"),
                                     ("concat", "What is asthma? what about its treatment?"),
                                     ("rewrite", "What is the treatment of asthma?")):
                with patch.object(pipeline.config, "MEMORY_METHOD", method):
                    self.assertEqual(pipeline.plan("what about its treatment?", history)[1], expected)

    def test_bad_rewrite_falls_back(self):
        with patch.object(memory, "generate", lambda *a, **k: "What is the weather?"):
            self.assertEqual(memory.standalone_question("and its treatment?", ["What is asthma?"]),
                             "What is asthma? and its treatment?")


class RouterTest(unittest.TestCase):
    def route(self, **similar):
        base = {intent: 0.0 for intent in router.EXAMPLES}
        with patch.object(router, "scores", lambda m: {**base, **similar}):
            return router.route("x")

    def test_decision(self):
        self.assertEqual(self.route(overview=0.8, question=0.6), "overview")
        self.assertEqual(self.route(overview=0.5, question=0.4), "question")   # too weak
        self.assertEqual(self.route(greet=0.65, question=0.5), "question")     # small talk is stricter
        self.assertEqual(self.route(explain=0.71, question=0.70), "question")  # too close to call


class OverviewTest(unittest.TestCase):
    def test_reads_the_requested_file_in_order_without_search(self):
        col = collection("a.pdf", "b.pdf")
        with patch.object(overview, "get_collection", lambda _: col), \
             patch.object(pipeline, "get_collection", lambda _: col), \
             patch.object(overview, "generate", lambda *a, **k: "An explanation."):
            reply, hits = pipeline.answer("اشرح المحاضرة دي", "c", focus_file="b.pdf")
            self.assertEqual(reply, "شرح [1]")
            self.assertEqual({h["source"] for h in hits}, {"b.pdf"})
            self.assertLess(hits[0]["text"].index("number 0"), hits[0]["text"].index("number 1"))
            reply, hits = pipeline.answer("explain this lecture", "c")   # two files, none chosen
            self.assertIn("Which file", reply)

    def test_long_file_keeps_first_and_last_part(self):
        self.assertEqual(overview._spread(list(range(20)), 5)[::4], [0, 19])


if __name__ == "__main__":
    unittest.main()
