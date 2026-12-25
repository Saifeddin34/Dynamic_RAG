"""English to Arabic with a small dedicated translation model (runs on CPU)."""
import re
from huggingface_hub import snapshot_download
from transformers import MarianMTModel, MarianTokenizer

_model = None
_tok = None


def _load():
    global _model, _tok
    if _model is None:
        # refs/pr/3 is the branch of the model repo that adds model.safetensors
        path = snapshot_download("Helsinki-NLP/opus-mt-en-ar", revision="refs/pr/3",
                                 allow_patterns=["*.json", "*.spm", "model.safetensors"])
        _tok = MarianTokenizer.from_pretrained(path)
        _model = MarianMTModel.from_pretrained(path, use_safetensors=True).eval()


def expand_viruses(text):
    """Write HCV/HBV out in words: the translator can turn HCV into HIV/AIDS."""
    return re.sub(r"\bH([ABC])V\b", r"the hepatitis \1 virus", text)


def to_arabic(text):
    """Translate sentence by sentence; citation numbers are moved to the end."""
    _load()
    text = expand_viruses(text)
    cites = sorted(set(re.findall(r"\[\d+\]", text)))
    text = re.sub(r"\[\d+\]|Sources?:|\*\*", "", text)
    parts = [p.strip(" *-\t,") for p in re.split(r"(?<=[.!?:])\s+|\n|\s\*\s", text)]
    parts = [p for p in parts if re.search(r"[A-Za-z]", p)]
    if not parts:
        return " ".join(cites)
    codes = getattr(_tok, "supported_language_codes", None) or []
    prefix = ">>ara<< " if ">>ara<<" in codes else ""
    batch = _tok([prefix + p for p in parts], return_tensors="pt", padding=True, truncation=True)
    out = _model.generate(**batch, max_new_tokens=200, num_beams=4)
    arabic = "\n".join(_tok.batch_decode(out, skip_special_tokens=True))
    return (arabic + " " + " ".join(cites)).strip()
