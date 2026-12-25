"""Make a local safetensors copy of the embedding model (no new download).

Why: transformers refuses to open old 'pytorch_model.bin' files on PyTorch < 2.6, but it
opens 'safetensors' files fine. This copies the already-downloaded model from the Hugging
Face cache to  ~/.rag_project_models/<name>/  and converts the weights there.
config.py then uses that folder automatically.

Safe to re-run: it skips work that is already done, and it never leaves a half-written file.
Only run it on models you downloaded yourself from the official repo.
"""
import os
import shutil
from pathlib import Path

import config


def convert():
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors.torch import save_file

    probe = try_to_load_from_cache(config.EMBED_REPO, "config.json")
    if not isinstance(probe, str):
        raise SystemExit(f"{config.EMBED_REPO} is not in the cache. Run: python -m deployment.download_models")
    snap = Path(probe).parent                      # the cached snapshot folder
    out = config.LOCAL_EMBED
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "model.safetensors"
    src = snap / "pytorch_model.bin"
    has_safetensors = (snap / "model.safetensors").exists()

    # small files (config, tokenizer, ...): copy only what is missing
    for f in snap.rglob("*"):
        if f.is_dir() or f.name == "pytorch_model.bin":
            continue
        target = out / f.relative_to(snap)
        if target.exists() and target.stat().st_size == f.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)                 # follows the cache symlinks

    if has_safetensors:
        print("Model already has safetensors weights; nothing to convert.")
        return
    if not src.exists():
        raise SystemExit(f"{src} not found. Run: python -m deployment.download_models")

    # already converted (and complete)?
    if dst.exists() and dst.stat().st_size >= 0.9 * src.stat().st_size:
        print("Already converted:", dst)
        return

    need = int(src.stat().st_size * 1.1)
    free = shutil.disk_usage(out).free
    if free < need:
        raise SystemExit(
            f"Not enough disk space in {out}: {free/1e9:.1f} GB free, about {need/1e9:.1f} GB needed.\n"
            "Free some space and run this again."
        )

    print("Loading old weights (about a minute) ...", flush=True)
    state = torch.load(src, map_location="cpu", weights_only=True)
    state = {k: v.contiguous().clone() for k, v in state.items() if isinstance(v, torch.Tensor)}
    print(f"Saving {len(state)} tensors ...", flush=True)
    tmp = out / "model.safetensors.tmp"
    try:
        save_file(state, str(tmp), metadata={"format": "pt"})
        os.replace(tmp, dst)                       # only a complete file gets the final name
    finally:
        if tmp.exists():
            tmp.unlink()
    print("Saved", dst)


if __name__ == "__main__":
    convert()
