"""Trainable query encoder + frozen document index protocol.

Document embeddings are never refreshed during V12 training. MiniLM is a
shared-tower init: after the index is built, the same weights are trained
only as a query encoder. Retrieval scores are q_theta^T v_d with v_d frozen.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from opera.v12._opera_code import ensure_opera_code
from opera.v12.config import V12Config

ensure_opera_code()
from encode import PROMPTS  # noqa: E402


def prompt_cfg(model_name: str) -> dict:
    return dict(PROMPTS.get(model_name, {}))


class QueryEncoder:
    """fp32 master weights. Retrieval/eval always eval()+no_grad; OPD loss uses train()."""

    def __init__(self, name: str, max_seq_length: int, device: str):
        self.name = name
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.cfg = prompt_cfg(name)
        # fp32 master weights: bf16 AdamW updates vanish below epsilon (OPERA P2).
        tok_kw = {"padding_side": "left"} if ("Qwen" in name and "Embedding" in name) else None
        st_kw = {"trust_remote_code": True}
        if tok_kw:
            st_kw["tokenizer_kwargs"] = tok_kw
        self.model = SentenceTransformer(name, **st_kw)
        cap = self.model.max_seq_length or max_seq_length
        self.model.max_seq_length = min(max_seq_length, cap)
        self.model = self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.tok = self.model.tokenizer
        self._query_prefix = self.cfg.get("query_prefix") or ""
        pname = self.cfg.get("query_prompt_name")
        if pname and getattr(self.model, "prompts", None) and pname in self.model.prompts:
            self._query_prefix = self.model.prompts[pname]
        self._doc_prefix = self.cfg.get("doc_prefix") or ""
        self.role = "query"

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def prefixed(self, texts: list[str], kind: str = "query") -> list[str]:
        prefix = self._query_prefix if kind == "query" else self._doc_prefix
        return [prefix + t for t in texts] if prefix else list(texts)

    def tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tok(
            texts, padding=True, truncation=True,
            max_length=self.model.max_seq_length, return_tensors="pt",
        )
        return {k: v.to(self.device, non_blocking=True) for k, v in dict(enc).items()}

    def _forward(self, texts: list[str], training: bool) -> torch.Tensor:
        feats = self.tokenize(self.prefixed(texts, "query"))
        if training:
            self.model.train()
            out = self.model(feats)["sentence_embedding"]
        else:
            self.model.eval()
            with torch.no_grad():
                out = self.model(feats)["sentence_embedding"]
        return F.normalize(out.float(), p=2, dim=-1)

    def encode_queries_train(self, texts: list[str]) -> torch.Tensor:
        """Dropout-on query embeddings for the OPD loss graph. Not for retrieval."""
        return self._forward(texts, training=True)

    def encode_queries_eval(self, texts: list[str]) -> torch.Tensor:
        """Dropout-off query embeddings for candidate retrieval and probe utility."""
        return self._forward(texts, training=False)

    @torch.no_grad()
    def encode_documents(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        self.model.eval()
        parts = []
        docs = self.prefixed(texts, "doc")
        for s in range(0, len(docs), batch_size):
            feats = self.tokenize(docs[s:s + batch_size])
            parts.append(F.normalize(self.model(feats)["sentence_embedding"].float(), p=2, dim=-1))
        return torch.cat(parts, 0)

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def freeze_as_document_tower_(self) -> "QueryEncoder":
        """In-place: this copy is θ_D = θ_0. Never trained. Index must match it."""
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
            p.grad = None
        self.role = "frozen_document_tower"
        return self

    def frozen_document_clone(self) -> "QueryEncoder":
        """Second encoder copy at the same θ_0. Query training must not touch it."""
        other = QueryEncoder(self.name, int(self.model.max_seq_length), str(self.device))
        other.model.load_state_dict(self.model.state_dict())
        return other.freeze_as_document_tower_()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))

    def load(self, path: str | Path) -> None:
        self.model = SentenceTransformer(str(path), trust_remote_code=True).to(self.device)
        self.tok = self.model.tokenizer
        for p in self.model.parameters():
            p.requires_grad_(True)


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[v12] CUDA requested but unavailable; falling back to CPU", flush=True)
        return "cpu"
    return requested


def make_student(cfg: V12Config) -> QueryEncoder:
    device = resolve_device(cfg.compute_device)
    cfg.compute_device = device
    return QueryEncoder(cfg.student, cfg.max_seq_length, device)
