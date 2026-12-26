# Zakerly | ذاكرلي — NLP II

A bilingual local study assistant built on the updated, modular Dynamic RAG code, with a React/Vite frontend and a FastAPI backend. The original Streamlit application and evaluation scripts are retained.

## Quick start (Windows / PowerShell)

Extract the ZIP, open the **Zakerly** folder in VS Code, then run from the project root. Python 3.11 or 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-web.txt
python -m deployment.download_models
python run_web.py
```

Open **http://127.0.0.1:8000**. The production frontend is already built in `frontend/dist`, so Node.js is not required just to run the website. First-time model downloads require internet, several GB of storage, and may take time. The Arabic translation model is downloaded on first Arabic generative answer.

If PowerShell blocks virtual environment activation, use the virtual environment python explicitly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m deployment.download_models
.\.venv\Scripts\python.exe run_web.py
```

If the GPU is unsupported or memory runs out, set `LLM_DEVICE = "cpu"` in `config.py`. CPU inference can be slow. For an older GPU, use the original project's compatible PyTorch setup instructions.

## Tesseract (required for images and scanned PDFs)

OCR uses Tesseract by default, which is a separate program (pip does not install it):

- Windows: install the UB Mannheim build and select the **Arabic** language data during setup.
- Linux: `sudo apt install tesseract-ocr tesseract-ocr-ara`
- macOS: `brew install tesseract tesseract-lang`

To use Qwen vision instead, set the environment variable `OCR_BACKEND=qwen`. Details: `document_ai/GUIDE.md`.

## Upgrade from the previous Zakerly ZIP

The React source and production build are unchanged. The supplied new Dynamic RAG archive reorganizes the pipeline into packages; its config still specifies Qwen/Qwen3.5-0.8B and the same embedding/reranking/translation models. No new weights are bundled. The existing Python 3.12 environment and downloaded checkpoints can be reused if they are working. For a new folder, recreate the virtual environment rather than moving it. To preserve your old chats, stop the old server and copy the old project's `data/zakerly/` into the same relative location in this release (keep a backup and do not run both servers against the same database).

For the RTX 3050 Windows setup, if torch is not installed yet, install the previously selected CUDA wheel before the remaining dependencies:

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-web.txt
```

The old root commands `python download_models.py` and `python download_demo_data.py` still work through compatibility entry points. The original evaluation question files omitted from the new archive have been restored from the previous Zakerly archive under `evaluation/data/`.

## Development

Terminal 1 (project root):
```powershell
python -m uvicorn backend.main:app --reload --port 8000
```
Terminal 2:
```powershell
cd frontend
npm ci
npm run dev
```
Open the URL printed by Vite (usually http://localhost:5173). To rebuild the static frontend:
```powershell
npm run build
```

## Demo in front of the TA

1. Open the site, switch Arabic/English and light/dark.
2. Create a chat and click the paperclip. Upload `samples/nlp_notes.txt`.
3. Wait for indexing to finish. The knowledge base shows the chunk count.
4. Select Qwen and ask: **What are the three stages of a RAG system?**
5. Open the retrieved sources and compare the answer against the original passage.
6. Change to Extractive mode and ask the same question. Compare exact quotations versus generated language.
7. Try an unrelated question to show the original retrieval-based refusal mechanism.
8. Create a second chat: it has a separate knowledge base. Previous messages are persisted on disk.
9. Open Evaluation to show the original project’s saved evaluation CSV; these scores are historical, not measured by this web release.

For the original medical demo dataset (educational only), run:
```powershell
python -m deployment.download_demo_data
```
Then use **Index demo dataset** in a chat’s knowledge base.

## Architecture

Browser (React) → FastAPI → original Python RAG pipeline

- `document_ai/ingest.py`: PyMuPDF, DOCX and PDF tables, text, OCR with Tesseract (Qwen optional).
- `data_engineering/chunking.py` and `data_engineering/store.py`: hierarchical chunking, BGE-M3 embeddings and Chroma collections.
- `retrieval/search.py` and `generation/context.py`: BM25, RRF, reranking and context selection.
- `generation/answer.py`: search, reranking, evidence threshold, extractive or generative response, citations.
- `generation/llm.py`: Qwen multimodal generation.
- `generation/translate.py`: Arabic translation.
- `backend/main.py`: REST endpoints, chat persistence, file ingestion, evidence and historical evaluation.
- `frontend/src/`: React source, styles, Arabic/English labels, responsive layout.
- `data/zakerly/`: local JSON chat histories, uploads and Chroma storage, created automatically.
- `tests/test_api.py`: API contract tests using mocked model calls.

API documentation: http://127.0.0.1:8000/api/docs

## Model selector

Qwen3.5-0.8B is the default generative model supplied by the original project; Extractive is a retrieval strategy, not a second LLM. Embedding, reranking, OCR and translation remain separate pipeline components. Optional additional **compatible** multimodal Hugging Face checkpoints can be configured via the environment variable `ZAKERLY_EXTRA_MODELS` (comma-separated repo IDs). Download and verify compatibility and available memory before enabling them. If `OCR_BACKEND=qwen`, OCR uses the default model. The backend serializes inference and unloads the previous model when switching.

## Scope / limitations

- Single-user, local project; no authentication or public deployment configuration. Do not expose the API directly to the internet.
- Each question is independent: the chat stores visible history but the original RAG engine does not include conversational history in model prompts.
- Document limit: 25 MB per file. A same-name re-upload replaces that file's indexed data; a failed indexing attempt is reported rather than returning fake answers.
- Model weights and the original medical dataset are not included in the ZIP. Real generation/OCR/reranking require the original model dependencies and compatible hardware.
- Evaluation displays original recorded rows; to run a new evaluation use the original `python -m evaluation.evaluate` or Streamlit application and its own collections. Original score claims are not independently validated by this UI.
- Extractive responses can be English even for Arabic questions, because extraction preserves the original text. The original pipeline's retrieval and translation limitations remain.
- Uploaded files stay local. Do not upload sensitive data on shared devices.

## Test

```powershell
python -m unittest discover -s tests -v
python -m pytest document_ai/tests
```

The tests verify chat persistence/isolation, request validation, upload/answer API contracts using mocked RAG operations, and historical evaluation retrieval. Model inference isn't tested by them.
