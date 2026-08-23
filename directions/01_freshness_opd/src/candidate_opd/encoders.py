from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


class MeanPoolingEncoder:
    """A local Transformers encoder with Sentence-Transformers mean pooling."""

    def __init__(self, model_path: str | Path, *, device: str, max_length: int = 256) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], *, batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        batches: list[np.ndarray] = []
        use_amp = self.device.type == "cuda"
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            batches.append(pooled.cpu().numpy().astype(np.float32, copy=False))
        if not batches:
            raise ValueError("Cannot encode an empty collection")
        return np.concatenate(batches, axis=0)


class CrossEncoderTeacher:
    """A local sequence-classification reranker used only for candidate scores."""

    def __init__(self, model_path: str | Path, *, device: str, max_length: int = 256) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path), local_files_only=True
        )
        self.model.to(self.device)
        self.model.eval()

    def score(self, pairs: Sequence[tuple[str, str]], *, batch_size: int = 128) -> np.ndarray:
        torch = self.torch
        outputs: list[np.ndarray] = []
        use_amp = self.device.type == "cuda"
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            queries = [query for query, _ in batch]
            documents = [document for _, document in batch]
            tokens = self.tokenizer(
                queries,
                documents,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = self.model(**tokens).logits
            if logits.shape[-1] == 1:
                scores = logits[:, 0]
            elif logits.shape[-1] == 2:
                scores = logits[:, 1] - logits[:, 0]
            else:
                raise ValueError(f"Unsupported teacher output shape: {tuple(logits.shape)}")
            outputs.append(scores.float().cpu().numpy())
        if not outputs:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(outputs).astype(np.float32, copy=False)


class Qwen3Embedder:
    """Qwen3-Embedding encoder: last-token (EOS) pooling, instruction-aware queries, MRL-truncatable.

    Queries take the prefix ``Instruct: {task}\\nQuery: {query}``; documents take no
    prefix. Embeddings are L2-normalized; MRL truncation slices the first ``dim``
    dimensions *then* renormalizes. Loaded with ``local_files_only=True`` per repo
    convention. Left padding is required for the fast last-token path.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str,
        task: str = "Given a web search query, retrieve relevant passages that answer the query",
        max_length: int = 8192,
        dtype: str = "float16",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.task = task
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, padding_side="left"
        )
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        self.model = AutoModel.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=torch_dtype
        )
        self.model.to(self.device)
        self.model.eval()
        self._native_dim = int(self.model.config.hidden_size)

    @staticmethod
    def _last_token_pool(last_hidden, attention_mask):
        import torch

        left_padding = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden.shape[0]
        return last_hidden[torch.arange(batch_size, device=last_hidden.device), sequence_lengths]

    def _instruct(self, query: str) -> str:
        return f"Instruct: {self.task}\nQuery: {query}"

    @property
    def native_dim(self) -> int:
        return self._native_dim

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        is_query: bool = False,
        dim: int | None = None,
    ) -> np.ndarray:
        torch = self.torch
        if not texts:
            raise ValueError("Cannot encode an empty collection")
        if dim is None:
            dim = self._native_dim
        if not 0 < dim <= self._native_dim:
            raise ValueError(f"dim must be in (0, {self._native_dim}], got {dim}")
        prepared = [self._instruct(t) if is_query else t for t in texts]
        batches: list[np.ndarray] = []
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
                pooled = self._last_token_pool(hidden, tokens["attention_mask"])
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            batches.append(pooled.cpu().numpy().astype(np.float32, copy=False))
        full = np.concatenate(batches, axis=0)
        # MRL: slice first ``dim`` columns then renormalize (Matryoshka).
        sliced = full[:, :dim]
        norms = np.linalg.norm(sliced, axis=1, keepdims=True).clip(min=1e-12)
        return (sliced / norms).astype(np.float32, copy=False)


class Qwen3RerankerTeacher:
    """Qwen3-Reranker pair scorer: chat-formatted prompt, ``logit("yes") - logit("no")`` at the final position.

    Loaded as ``AutoModelForCausalLM`` (causal LM, *not* a sequence classifier) with
    left padding. Score is the raw logit difference at the final position — monotonic in
    P(yes) and used only for ranking candidates.
    """

    _SYSTEM = (
        'Judge whether the Document meets the requirements based on the Query and the '
        'Instruct provided. Note that the answer can only be "yes" or "no".'
    )

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str,
        task: str = "Given a web search query, retrieve relevant passages that answer the query",
        max_length: int = 8192,
        dtype: str = "float16",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.task = task
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, padding_side="left"
        )
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=torch_dtype
        )
        self.model.to(self.device)
        self.model.eval()
        self._token_true = self.tokenizer.convert_tokens_to_ids("yes")
        self._token_false = self.tokenizer.convert_tokens_to_ids("no")
        if self._token_true == self.tokenizer.unk_token_id or self._token_false == self.tokenizer.unk_token_id:
            raise ValueError("Could not resolve yes/no token ids for the reranker")
        self._pad_token_id = self.tokenizer.pad_token_id
        if self._pad_token_id is None:
            self._pad_token_id = self.tokenizer.eos_token_id

    def _format_user(self, query: str, document: str) -> str:
        return f"<Instruct>: {self.task}\n<Query>: {query}\n<Document>: {document}"

    def _build_prompt_ids(self, queries: Sequence[str], documents: Sequence[str]) -> list[list[int]]:
        # Build system|user then the assistant generation prompt; the final token is
        # just before where "yes"/"no" is generated. apply_chat_template(render-only)
        # produces the canonical Qwen3 turn markers as a string, which we then encode.
        out: list[list[int]] = []
        for query, document in zip(queries, documents):
            messages = [
                {"role": "system", "content": self._SYSTEM},
                {"role": "user", "content": self._format_user(query, document)},
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > self.max_length:
                ids = ids[: self.max_length]
            out.append(ids)
        return out

    def score(self, pairs: Sequence[tuple[str, str]], *, batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        if not pairs:
            return np.empty(0, dtype=np.float32)
        queries = [q for q, _ in pairs]
        documents = [d for _, d in pairs]
        all_ids = self._build_prompt_ids(queries, documents)
        outputs: list[np.ndarray] = []
        for start in range(0, len(all_ids), batch_size):
            chunk = all_ids[start : start + batch_size]
            maxlen = max(len(row) for row in chunk)
            padded = np.full((len(chunk), maxlen), self._pad_token_id, dtype=np.int64)
            attn = np.zeros((len(chunk), maxlen), dtype=np.int64)
            for i, row in enumerate(chunk):
                padded[i, -len(row):] = row  # left padding
                attn[i, -len(row):] = 1
            ids_t = torch.as_tensor(padded, device=self.device)
            attn_t = torch.as_tensor(attn, device=self.device)
            with torch.inference_mode():
                # logits_to_keep=1 projects only the final position through lm_head,
                # holding OOM at bay (full-vocab logits over all positions are huge).
                logits = self.model(
                    input_ids=ids_t, attention_mask=attn_t, logits_to_keep=1
                ).logits
            last = logits[:, -1, :].float()  # final position predicts yes/no
            scores = last[:, self._token_true] - last[:, self._token_false]
            outputs.append(scores.cpu().numpy())
        return np.concatenate(outputs).astype(np.float32, copy=False)

