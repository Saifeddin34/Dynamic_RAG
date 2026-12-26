"""Embeddings and Chroma storage."""
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
import config
from document_ai.ingest import load_document
from data_engineering.chunking import build_3tier_chunks

_embedder = None

_client = None

_cache = {}


def embed(texts):
    """Embed texts (cached: the evaluation asks for the same sentences many times)."""
    global _embedder
    missing = list(dict.fromkeys(t for t in texts if t not in _cache))
    if missing:
        if _embedder is None:
            _embedder = SentenceTransformer(config.EMBED_MODEL, device=config.EMBED_DEVICE)
        vecs = _embedder.encode(missing, normalize_embeddings=True, batch_size=16).tolist()
        if len(_cache) > 50000:
            _cache.clear()
        _cache.update(zip(missing, vecs))
    return [_cache[t] for t in texts]


def get_collection(name):
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(config.DATA_DIR / "chroma"))
    return _client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})


def add_document(path, collection):
    """Index one file. Re-uploading the same filename replaces the old version."""
    col = get_collection(collection)
    name = Path(path).name
    ids, docs, metas = [], [], []
    for p in load_document(path):
        for i, c in enumerate(build_3tier_chunks(p["text"])):
            ids.append(f"{name}-p{p['page']}-c{i}")
            docs.append(f"{c['path']}\n{c['text']}" if c["path"] else c["text"])
            parent = f"{c['path']}\n{c['parent']}" if c["path"] else c["parent"]
            metas.append({"source": name, "page": p["page"], "parent_text": parent,
                          "sub_id": f"{name}-p{p['page']}-s{c['sub']}"})
    if not docs:
        return 0
    vectors = embed(docs)
    col.delete(where={"source": name})
    col.add(ids=ids, documents=docs, embeddings=vectors, metadatas=metas)
    return len(docs)


def list_sources(collection):
    data = get_collection(collection).get(include=["metadatas"])
    return sorted({m["source"] for m in data["metadatas"]})
