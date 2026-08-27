"""BGE query encoder + MiniLM cross-encoder. Lazy HF imports."""

from __future__ import annotations

from typing import Sequence

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class QueryEncoder:
    def __init__(self, name: str = "BAAI/bge-base-en-v1.5", device: str = "cpu", revision: str | None = None):
        from sentence_transformers import SentenceTransformer
        import torch
        import torch.nn.functional as F

        self._torch = torch
        self._F = F
        self.name = name
        self.revision = revision
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        kwargs = {"revision": revision} if revision else {}
        self.model = SentenceTransformer(name, **kwargs)
        self.model = self.model.to(self.device)
        self.model.eval()

    def _encode(self, texts: Sequence[str], batch: int) -> np.ndarray:
        rows = []
        torch = self._torch
        F = self._F
        for s in range(0, len(texts), batch):
            chunk = list(texts[s:s + batch])
            with torch.no_grad():
                emb = self.model.encode(chunk, convert_to_tensor=True, device=str(self.device), show_progress_bar=False)
                emb = F.normalize(emb.float(), p=2, dim=-1)
            rows.append(emb.detach().cpu().numpy())
        return np.concatenate(rows, 0).astype(np.float32)

    def encode_queries(self, texts: Sequence[str], batch: int = 32) -> np.ndarray:
        return self._encode([BGE_QUERY_PREFIX + t for t in texts], batch)

    def encode_passages(self, texts: Sequence[str], batch: int = 32) -> np.ndarray:
        return self._encode(texts, batch)


class CrossEncoderTeacher:
    def __init__(
        self,
        name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        max_length: int = 256,
        revision: str | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        kw = {"revision": revision} if revision else {}
        self.tok = AutoTokenizer.from_pretrained(name, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, **kw).to(self.device).eval()
        self.max_length = max_length
        self._torch = torch
        self.revision = revision

    def score(self, pairs: Sequence[tuple[str, str]], batch: int = 16) -> np.ndarray:
        torch = self._torch
        out = []
        for s in range(0, len(pairs), batch):
            chunk = pairs[s:s + batch]
            enc = self.tok(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            if logits.shape[-1] == 1:
                vals = logits[:, 0]
            else:
                vals = logits[:, -1] - logits[:, 0]
            out.append(vals.cpu().numpy())
        return np.concatenate(out, 0).astype(np.float32)
