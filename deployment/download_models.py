"""Download the three models once, so the app starts without waiting.
Safe to re-run: files already downloaded are skipped and partial ones resume."""
import torch
from huggingface_hub import snapshot_download
import config

# bge-m3 ships extra ONNX copies (about 2.3 GB) that we never use, so only fetch what we need.
BGE_M3_FILES = ["*.json", "*.model", "1_Pooling/*", "pytorch_model.bin"]

for name in (config.LLM_MODEL, config.EMBED_REPO):
    print(f"Downloading {name} ...", flush=True)
    patterns = BGE_M3_FILES if name == "BAAI/bge-m3" else None
    path = snapshot_download(name, allow_patterns=patterns)
    print("  saved in", path)

print(f"Downloading {config.RERANK_MODEL} ...", flush=True)
print("  saved in", snapshot_download(config.RERANK_MODEL, allow_patterns=["*.json", "*.model", "model.safetensors"]))

# PyTorch < 2.6 cannot open .bin weights, so make a safetensors copy.
major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if (major, minor) < (2, 6):
    print("Old PyTorch detected: converting embedding weights to safetensors ...", flush=True)
    from deployment.convert_embedding_weights import convert
    convert()
print("Done.")
