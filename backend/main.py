"""Local, single-user web API for the existing Dynamic RAG pipeline."""
import csv
import json
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
import config
from document_ai.errors import DocumentError

DATA = Path(os.getenv("ZAKERLY_DATA", ROOT / "data" / "zakerly")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
config.DATA_DIR = DATA / "rag"
STATE = DATA / "chats.json"
LOCK = threading.RLock()
ENGINE = threading.RLock()
ALLOWED = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_FILE = 25 * 1024 * 1024
DEFAULT_MODEL = config.LLM_MODEL
# Optional compatible multimodal checkpoints, configured by the operator, not the browser.
MODELS = [DEFAULT_MODEL] + [m.strip() for m in os.getenv("ZAKERLY_EXTRA_MODELS", "").split(",") if m.strip() and m.strip() != DEFAULT_MODEL]

app = FastAPI(title="Zakerly API", version="1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")

def now():
    return datetime.now(timezone.utc).isoformat()

def read_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}

def save_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE)

def lookup(state, chat_id):
    if chat_id not in state:
        raise HTTPException(404, "Chat not found")
    return state[chat_id]

def collection(chat_id):
    return "chat_" + chat_id

class ChatCreate(BaseModel):
    title: str = Field(default="", max_length=100)

class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=100)

class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=6000)
    mode: str = "generate"
    model: str = DEFAULT_MODEL

def select_model(model):
    from generation import llm
    if config.LLM_MODEL != model:
        llm._model = None
        llm._proc = None
        config.LLM_MODEL = model
        if llm.torch.cuda.is_available():
            llm.torch.cuda.empty_cache()

def engine_error(exc):
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, DocumentError):     # damaged / locked file, missing Tesseract: message is safe to show
        return HTTPException(422, str(exc))
    # Don't fabricate answers or silently replace the real pipeline.
    return HTTPException(503, f"RAG engine unavailable: {type(exc).__name__}. Check the server log, install requirements and download models.")

@app.get("/api/health")
def health():
    import importlib.util
    required = ["torch", "transformers", "chromadb", "sentence_transformers", "fitz", "docx", "rank_bm25", "sentencepiece", "pytesseract", "numpy"]
    missing = [p for p in required if importlib.util.find_spec(p) is None]
    return {"api": "online", "dependencies_ready": not missing, "missing": missing, "models": MODELS,
            "note": "Checkpoints load on first use.", "max_file_mb": 25}

@app.get("/api/chats")
def chats():
    with LOCK:
        return sorted(read_state().values(), key=lambda c: c["updated"], reverse=True)

@app.post("/api/chats", status_code=201)
def create_chat(body: ChatCreate):
    with LOCK:
        state = read_state()
        cid = uuid4().hex
        chat = {"id": cid, "title": body.title.strip(), "messages": [], "files": [], "updated": now()}
        state[cid] = chat
        save_state(state)
        return chat

@app.patch("/api/chats/{chat_id}")
def rename(chat_id: str, body: Rename):
    if not body.title.strip():
        raise HTTPException(422, "Title cannot be empty")
    with LOCK:
        state = read_state()
        c = lookup(state, chat_id)
        c["title"] = body.title.strip()
        save_state(state)
        return c

@app.delete("/api/chats/{chat_id}/messages")
def clear_messages(chat_id: str):
    """Forget the conversation (and so the memory); the files stay."""
    with ENGINE, LOCK:
        state = read_state()
        c = lookup(state, chat_id)
        c["messages"] = []
        c["updated"] = now()
        save_state(state)
        return c

@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    with ENGINE, LOCK:
        state = read_state()
        c = lookup(state, chat_id)
        if c["files"]:
            try:
                from data_engineering.store import get_collection
                get_collection(collection(chat_id))
                from data_engineering import store
                store._client.delete_collection(collection(chat_id))
            except Exception as e:
                print(repr(e), flush=True)
                raise engine_error(e)
        shutil.rmtree(DATA / "uploads" / chat_id, ignore_errors=True)
        del state[chat_id]
        save_state(state)
        return {"ok": True}

@app.post("/api/chats/{chat_id}/files")
def upload(chat_id: str, file: UploadFile = File(...)):
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name or Path(name).suffix.lower() not in ALLOWED or len(name) > 180:
        raise HTTPException(400, "Unsupported filename or file type")
    with ENGINE:
        with LOCK:
            lookup(read_state(), chat_id)
        content = file.file.read(MAX_FILE + 1)
        if len(content) > MAX_FILE:
            raise HTTPException(413, "File exceeds 25 MB")
        if not content:
            raise HTTPException(400, "Empty file")
        folder = DATA / "uploads" / chat_id
        staging = folder / ".staging"
        staging.mkdir(parents=True, exist_ok=True)
        path = staging / name
        path.write_bytes(content)
        try:
            from data_engineering.store import add_document
            select_model(DEFAULT_MODEL)
            chunks = add_document(str(path), collection(chat_id))
            if chunks == 0:
                raise HTTPException(422, "No readable text found")
            path.replace(folder / name)
        except Exception as e:
            print(repr(e), flush=True)
            raise engine_error(e) from e
        finally:
            path.unlink(missing_ok=True)
        with LOCK:
            state = read_state()
            c = lookup(state, chat_id)
            f = {"id": uuid4().hex, "name": name, "size": len(content), "chunks": chunks}
            c["files"] = [x for x in c["files"] if x["name"] != name] + [f]
            c["updated"] = now()
            save_state(state)
            return c

@app.delete("/api/chats/{chat_id}/files/{file_id}")
def delete_file(chat_id: str, file_id: str):
    with ENGINE, LOCK:
        state = read_state()
        c = lookup(state, chat_id)
        f = next((x for x in c["files"] if x["id"] == file_id), None)
        if not f:
            raise HTTPException(404, "File not found")
        try:
            from data_engineering.store import get_collection
            get_collection(collection(chat_id)).delete(where={"source": f["name"]})
        except Exception as e:
            print(repr(e), flush=True)
            raise engine_error(e)
        (DATA / "uploads" / chat_id / f["name"]).unlink(missing_ok=True)
        c["files"].remove(f)
        save_state(state)
        return c

@app.post("/api/chats/{chat_id}/ask")
def ask(chat_id: str, body: Ask):
    question = body.question.strip()
    if not question or body.mode not in ("generate", "extract") or body.model not in MODELS:
        raise HTTPException(422, "Invalid question, mode or model")
    with ENGINE:
        with LOCK:
            c = lookup(read_state(), chat_id)
            files = c["files"]
            history = [m["text"] for m in c["messages"] if m["role"] == "user"]
        start = time.monotonic()
        from generation.smalltalk import small_talk
        # Small talk and empty collection handling require no downloaded weights.
        reply = small_talk(question, sum(f["chunks"] for f in files))
        hits = []
        actual_model = "Rule-based"
        if reply and not files:
            reply = reply.split(" (No documents are indexed yet.")[0].split(" (لا توجد مستندات مفهرسة بعد.")[0]
            reply += (" أرفق مستنداتك من زر الإرفاق." if any("\u0600" <= x <= "\u06ff" for x in question) else " Attach your documents using the paperclip.")
        if not reply:
            if not files:
                reply = ("ارفع مستنداً أولاً حتى أتمكن من الإجابة من محتواه." if any("\u0600" <= x <= "\u06ff" for x in question)
                         else "Attach a document first so I can answer using its contents.")
            else:
                try:
                    select_model(body.model if body.mode == "generate" else DEFAULT_MODEL)
                    from generation.answer import answer
                    reply, hits = answer(question, collection(chat_id), mode=body.mode,
                                         history=history, focus_file=files[-1]["name"])
                    actual_model = body.model if body.mode == "generate" else "Extractive"
                except Exception as e:
                    print(repr(e), flush=True)
                    raise engine_error(e)
        sources = [{"number": i, "name": h["source"], "page": h["page"], "text": h["text"],
                    "score": float(h["rerank_score"]), "used": bool(h.get("used"))} for i, h in enumerate(hits, 1)]
        with LOCK:
            state = read_state()
            c = lookup(state, chat_id)
            c["messages"].extend([
                {"id": uuid4().hex, "role": "user", "text": question},
                {"id": uuid4().hex, "role": "assistant", "text": reply, "sources": sources, "mode": body.mode,
                 "model": actual_model, "seconds": round(time.monotonic()-start, 2)}
            ])
            if not c["title"]:
                c["title"] = question[:55]
            c["updated"] = now()
            save_state(state)
            return c

@app.get("/api/evaluation")
def evaluation():
    with (ROOT / "evaluation" / "baseline_results" / "eval_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {"source": "evaluation/baseline_results/eval_results.csv", "historical": True, "rows": rows}

@app.get("/api/demo-files")
def demo_files():
    return {"files": [p.name for p in sorted(config.DEMO_DIR.glob("*.txt"))]}

@app.post("/api/chats/{chat_id}/demo")
def load_demo(chat_id: str):
    files = sorted(config.DEMO_DIR.glob("*.txt"))
    if not files:
        raise HTTPException(404, "Run python download_demo_data.py first")
    with ENGINE:
        with LOCK:
            lookup(read_state(), chat_id)
        try:
            from data_engineering.store import add_document
            select_model(DEFAULT_MODEL)
            folder = DATA / "uploads" / chat_id
            folder.mkdir(parents=True, exist_ok=True)
            for path in files:
                n = add_document(str(path), collection(chat_id))
                if not n:
                    continue
                shutil.copyfile(path, folder / path.name)
                with LOCK:
                    state = read_state()
                    c = lookup(state, chat_id)
                    c["files"] = [f for f in c["files"] if f["name"] != path.name] + [
                        {"id": uuid4().hex, "name": path.name, "size": path.stat().st_size, "chunks": n}]
                    c["updated"] = now()
                    save_state(state)
        except Exception as e:
            print(repr(e), flush=True)
            raise engine_error(e)
        with LOCK:
            return lookup(read_state(), chat_id)

DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
