from pathlib import Path

LLM_MODEL = "Qwen/Qwen3.5-0.8B"      # generation + vision (OCR of scanned pages/images)
EMBED_REPO = "BAAI/bge-m3"           # multilingual embeddings (Hugging Face repo to download)
# After convert_embedding_weights.py runs, a local safetensors copy lives in ~/.rag_project_models/<name>
# and is used instead of the cache (needed on PyTorch < 2.6, which refuses old .bin files).
LOCAL_EMBED = Path.home() / ".rag_project_models" / EMBED_REPO.split("/")[-1]   # in your home folder
EMBED_MODEL = str(LOCAL_EMBED) if (LOCAL_EMBED / "model.safetensors").exists() else EMBED_REPO

DATA_DIR = Path("data")              # chroma db + uploaded files live here
CHUNK_CHARS = 1500                   # max size of one paragraph/list chunk (long ones split between sentences)
CHUNK_OVERLAP = 300                  # up to this many characters of whole sentences repeated when splitting
PARENT_CHARS = 2500                  # max size of the sub-topic section given to the model
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_DEVICE = "cpu"                # keep the GPU for the LLM
CANDIDATES = 10                      # hybrid-search results that get reranked
FINAL_K = 2                          # sections given to the model
MIN_RERANK_SCORE = 0.12              # below this the answer is "I don't know" (check on your own data)
DOMINANT_SCORE = 0.88                # a top paragraph this strong ...
DOMINANT_GAP = 0.12                  # ... and this far ahead is sent alone
TOP_K = 5
MAX_DIST_GAP = 0.12                  # drop chunks clearly less similar than the best one
MAX_BEST_DIST = None                 # e.g. 0.45: if even the best chunk is farther than this, answer "I don't know" without the model
TOP_SENTENCES = 8                    # best sentences sent to the model (out of the TOP_K chunks)
MAX_NEW_TOKENS = 250
ROUTER_MIN_SCORE = 0.55              # intent router: similarity needed to leave the normal search
SMALL_TALK_MIN_SCORE = 0.70          # stricter: a real question must never get just a greeting
ROUTER_MARGIN = 0.02                 # ... and how much closer than to "a normal question"
EXPLAIN_TOKENS = 400                 # length of an explanation of one topic
MEMORY_METHOD = "rewrite"            # "rewrite", "concat" or "none" (compare: evaluation/eval_conversations.py)
HISTORY_TURNS = 3                    # earlier questions used to understand a follow-up (0 = no memory)
OVERVIEW_BLOCK_CHARS = 2500          # "explain this lecture": size of each part that is explained
OVERVIEW_MAX_BLOCKS = 5              # more parts = more coverage, but slower
OVERVIEW_TOKENS = 220                # length of each part's explanation
MIN_PAGE_CHARS = 30                  # PDF pages with less text are treated as scanned
MAX_IMAGE_SIDE = 896                 # smaller images = less GPU memory (4 GB card)

DEMO_DIR = Path("demo_data") / "medical"   # filled by download_demo_data.py

# --- hardware (tuned for a 4 GB Maxwell GPU such as Quadro M2000M) ---
LLM_DEVICE = "auto"        # "auto" = GPU if available; set to "cpu" if you get CUDA errors/out-of-memory
LLM_DTYPE = "float16"      # Maxwell has no bfloat16; float16 halves memory vs float32
EMBED_DEVICE = "cpu"       # keep the embedding model off the GPU so the LLM has all 4 GB
