"""Cross-encoder reranker: relevance score from 0 to 1 for (question, passage)."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import config

_model = None
_tok = None


def rerank_scores(question, passages):
    global _model, _tok
    if _model is None:
        _tok = AutoTokenizer.from_pretrained(config.RERANK_MODEL)
        _model = AutoModelForSequenceClassification.from_pretrained(config.RERANK_MODEL)
        _model.to(config.RERANK_DEVICE).eval()
    inputs = _tok([question] * len(passages), passages, padding=True, truncation=True,
                  max_length=1024, return_tensors="pt").to(config.RERANK_DEVICE)
    with torch.no_grad():
        return torch.sigmoid(_model(**inputs).logits.view(-1).float()).tolist()
