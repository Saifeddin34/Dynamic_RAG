"""Qwen3.5-0.8B wrapper: text and (optionally) one image per call."""
import re
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
import config

_model = None
_proc = None


def _load():
    global _model, _proc
    if _model is None:
        _proc = AutoProcessor.from_pretrained(config.LLM_MODEL)
        use_gpu = torch.cuda.is_available() and config.LLM_DEVICE != "cpu"
        dtype = getattr(torch, config.LLM_DTYPE) if use_gpu else torch.float32
        _model = AutoModelForMultimodalLM.from_pretrained(
            config.LLM_MODEL, dtype=dtype, device_map="auto" if use_gpu else "cpu"
        )
    return _model, _proc


def generate(prompt, image=None, system=None, max_new_tokens=None, repetition_penalty=1.0):
    model, proc = _load()
    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})

    messages = []
    if system:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append({"role": "user", "content": content})

    inputs = proc.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,   # no long reasoning; faster for a 0.8B model
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=repetition_penalty,
        )
    text = proc.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def read_image(image):
    """Transcribe all text in an image/scanned page."""
    w, h = image.size
    scale = config.MAX_IMAGE_SIDE / max(w, h)
    if scale < 1:
        image = image.resize((int(w * scale), int(h * scale)))
    return generate(
        "Transcribe all the text in this image exactly as written. "
        "Keep tables as simple rows. If there is no text, describe the image in 2 sentences.",
        image=image.convert("RGB"),
        max_new_tokens=700,
    )
