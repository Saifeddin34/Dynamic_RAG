"""API contract tests. Heavy RAG operations are mocked; no model downloads needed."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from fastapi.testclient import TestClient

TMP = tempfile.TemporaryDirectory()
os.environ["ZAKERLY_DATA"] = TMP.name
from backend.main import app, STATE

class ApiTest(unittest.TestCase):
    def setUp(self):
        STATE.unlink(missing_ok=True)
        self.client = TestClient(app)
    def create(self):
        r = self.client.post("/api/chats", json={})
        self.assertEqual(r.status_code, 201)
        return r.json()["id"]
    def test_conversation_persistence_and_isolation(self):
        a,b = self.create(),self.create()
        r = self.client.post(f"/api/chats/{a}/ask", json={"question":"What is NLP?"})
        self.assertEqual(r.status_code,200)
        self.assertIn("Attach a document",r.json()["messages"][1]["text"])
        items = self.client.get("/api/chats").json()
        self.assertEqual(next(c for c in items if c["id"] == b)["messages"], [])
        self.assertEqual(self.client.patch(f"/api/chats/{a}",json={"title":"NLP notes"}).json()["title"],"NLP notes")
        self.assertEqual(self.client.delete(f"/api/chats/{a}").status_code,200)
        self.assertEqual(len(self.client.get("/api/chats").json()),1)
    def test_clear_conversation_keeps_the_chat(self):
        a = self.create()
        self.client.post(f"/api/chats/{a}/ask", json={"question": "What is NLP?"})
        r = self.client.delete(f"/api/chats/{a}/messages")
        self.assertEqual((r.status_code, r.json()["messages"]), (200, []))
        self.assertEqual(len(self.client.get("/api/chats").json()), 1)
        self.assertEqual(self.client.delete("/api/chats/missing/messages").status_code, 404)
    def test_validation(self):
        a=self.create()
        self.assertEqual(self.client.post(f"/api/chats/{a}/ask",json={"question":"x","model":"unknown"}).status_code,422)
        self.assertEqual(self.client.post(f"/api/chats/{a}/files",files={"file":("test.exe",b"test")}).status_code,400)
        self.assertEqual(self.client.post("/api/chats/missing/ask",json={"question":"hello"}).status_code,404)
    def test_upload_and_answer_contract(self):
        a=self.create()
        observed={}
        def add(path,collection):
            observed["collection"]=collection
            self.assertEqual(Path(path).read_text(),"NLP notes")
            return 2
        def answer(text,col,mode,**memory):
            self.assertEqual(col,observed["collection"])
            self.assertEqual(mode,"extract")
            return "NLP notes [1]", [{"source":"notes.txt","page":1,"text":"NLP notes","rerank_score":.9,"used":["NLP notes"]}]
        with patch.dict("sys.modules", {"data_engineering.store":SimpleNamespace(add_document=add), "generation.answer":SimpleNamespace(answer=answer)}), patch("backend.main.select_model"):
            r=self.client.post(f"/api/chats/{a}/files",files={"file":("notes.txt",b"NLP notes")})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["files"][0]["chunks"],2)
            r=self.client.post(f"/api/chats/{a}/ask",json={"question":"What is NLP?","mode":"extract"})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()["messages"][-1]["sources"][0]["name"],"notes.txt")
    def test_module_paths_and_delete(self):
        import data_engineering
        import generation
        from backend.main import select_model, DEFAULT_MODEL
        from backend import main as backend
        fake_col = Mock()
        fake_client = Mock()
        fake_store = SimpleNamespace(add_document=lambda path, col: 2,
                                    get_collection=lambda col: fake_col, _client=fake_client)
        fake_llm = SimpleNamespace(_model=object(), _proc=object(),
                                   torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
        with patch.dict("sys.modules", {"data_engineering.store": fake_store, "generation.llm": fake_llm}), patch.object(data_engineering, "store", fake_store, create=True), patch.object(generation, "llm", fake_llm, create=True):
            try:
                select_model("test/alternate")
                self.assertEqual(backend.config.LLM_MODEL, "test/alternate")
                self.assertIsNone(fake_llm._model)
                self.assertIsNone(fake_llm._proc)
            finally:
                select_model(DEFAULT_MODEL)
            a = self.create()
            r = self.client.post(f"/api/chats/{a}/files",files={"file":("notes.txt",b"NLP notes")})
            self.assertEqual(r.status_code, 200)
            f = r.json()["files"][0]["id"]
            self.assertEqual(self.client.delete(f"/api/chats/{a}/files/{f}").status_code, 200)
            fake_col.delete.assert_called_once_with(where={"source":"notes.txt"})
            self.client.post(f"/api/chats/{a}/files",files={"file":("notes.txt",b"NLP notes")})
            self.assertEqual(self.client.delete(f"/api/chats/{a}").status_code, 200)
            fake_client.delete_collection.assert_called_once_with("chat_" + a)

    def test_damaged_file_gives_clear_error(self):
        from document_ai.errors import DocumentError
        def add(path, collection):
            raise DocumentError("bad.pdf: the PDF is damaged or not really a PDF.")
        a = self.create()
        with patch.dict("sys.modules", {"data_engineering.store": SimpleNamespace(add_document=add)}), patch("backend.main.select_model"):
            r = self.client.post(f"/api/chats/{a}/files", files={"file": ("bad.pdf", b"junk")})
        self.assertEqual(r.status_code, 422)
        self.assertIn("damaged", r.json()["detail"])

    def test_static_frontend(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Zakerly", r.text)
        self.assertIn("assets/", r.text)

    def test_evaluation(self):
        r=self.client.get("/api/evaluation")
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()["historical"])
        self.assertGreater(len(r.json()["rows"]),0)

if __name__ == "__main__":
    unittest.main()
