"""Optional local Transformer embeddings for the five-score research model."""

from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


@lru_cache(maxsize=1)
def _load(name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModel.from_pretrained(name, local_files_only=True)
    except OSError as exc:
        raise RuntimeError(f"وزن‌های مدل {name} محلی نیستند؛ مدل کامل را از پیش دریافت کنید.") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


class TransformerFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, model_name, batch_size=8, max_length=256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length

    def fit(self, texts, y=None):
        _load(self.model_name)  # fail early if local weights are unavailable
        return self

    def transform(self, texts):
        import torch

        tokenizer, model, device = _load(self.model_name)
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            encoded = tokenizer(batch, padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                hidden = model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(vectors) * 0.05
