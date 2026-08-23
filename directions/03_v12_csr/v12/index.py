"""Frozen full-corpus document index. Exact inner-product search, no ANN."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from opera.v12.config import V12Config, slug
from opera.v12.data import iter_corpus_jsonl, load_corpus_ids
from opera.v12.student import QueryEncoder


class FrozenIndex:
    def __init__(self, emb_path: Path, ids: list[str], device: str = "cpu",
                 chunk: int = 250_000):
        self.emb_path = Path(emb_path)
        self.ids = ids
        self.chunk = chunk
        self.device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
        self._mmap = np.load(self.emb_path, mmap_mode="r")
        self.n, self.dim = int(self._mmap.shape[0]), int(self._mmap.shape[1])
        if self.n != len(ids):
            raise ValueError(f"index rows {self.n} != n_ids {len(ids)}")

    def doc_emb(self, rows: np.ndarray) -> torch.Tensor:
        """rows: (B, K) int64 -> (B, K, D) float32 on compute device later."""
        flat = self._mmap[rows.reshape(-1)]
        arr = np.ascontiguousarray(flat, dtype=np.float32).reshape(*rows.shape, self.dim)
        return torch.from_numpy(arr)

    @torch.no_grad()
    def search(self, queries: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k. queries: (B, D) float, already L2-normalized.

        Returns (scores, rows) as numpy, each (B, k).
        """
        q = queries.detach().float()
        if q.device.type == "cpu" and self.device.type == "cuda":
            q = q.to(self.device)
        elif q.device.type == "cuda" and self.device.type == "cpu":
            pass
        b = q.shape[0]
        best_v = best_i = None
        search_dev = q.device if q.device.type == "cuda" else (
            self.device if self.device.type == "cuda" else torch.device("cpu")
        )
        if q.device != search_dev:
            q = q.to(search_dev)
        for start in range(0, self.n, self.chunk):
            sl = self._mmap[start:start + self.chunk]
            cc = torch.from_numpy(np.ascontiguousarray(sl)).to(search_dev).float()
            sims = q @ cc.T
            kk = min(k, sims.shape[1])
            v, i = torch.topk(sims, kk, dim=1)
            i = i + start
            del sims, cc
            if best_v is None:
                best_v, best_i = v, i
            else:
                vcat = torch.cat([best_v, v], 1)
                icat = torch.cat([best_i, i], 1)
                best_v, sel = torch.topk(vcat, min(k, vcat.shape[1]), dim=1)
                best_i = torch.gather(icat, 1, sel)
        assert best_v is not None
        return best_v.cpu().numpy(), best_i.cpu().numpy().astype(np.int64)


def index_paths(cfg: V12Config) -> tuple[Path, Path]:
    name = slug(cfg.student)
    return cfg.index_dir / f"{name}.corpus.fp16.npy", cfg.index_dir / f"{name}.meta.json"


def build_index(cfg: V12Config, student: QueryEncoder) -> FrozenIndex:
    cfg.ensure_dirs()
    emb_path, meta_path = index_paths(cfg)
    ids = load_corpus_ids(cfg)
    if cfg.max_docs:
        ids = ids[: cfg.max_docs]
    if emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("n_docs") == len(ids) and meta.get("student") == cfg.student:
            print(f"[v12-index] reusing {emb_path} n={len(ids)} dim={meta.get('dim')}", flush=True)
            return FrozenIndex(emb_path, ids, cfg.index_device, cfg.retrieve_chunk)

    dim = student.dim
    print(f"[v12-index] encoding {len(ids)} docs dim={dim} student={cfg.student}", flush=True)
    t0 = time.time()
    mmap = np.lib.format.open_memmap(
        str(emb_path), mode="w+", dtype=np.float16, shape=(len(ids), dim)
    )
    buf: list[str] = []
    row = 0
    corpus_path = cfg.data_dir / "corpus.jsonl"
    for did, text in iter_corpus_jsonl(corpus_path, max_docs=cfg.max_docs):
        buf.append(text)
        if len(buf) >= cfg.encode_batch:
            e = student.encode_documents(buf, batch_size=len(buf))
            mmap[row:row + len(buf)] = e.cpu().numpy().astype(np.float16)
            row += len(buf)
            buf = []
            if row % 50_000 == 0 or row == len(ids):
                print(f"[v12-index] {row}/{len(ids)} {(time.time()-t0)/60:.1f} min", flush=True)
    if buf:
        e = student.encode_documents(buf, batch_size=len(buf))
        mmap[row:row + len(buf)] = e.cpu().numpy().astype(np.float16)
        row += len(buf)
    mmap.flush()
    del mmap
    meta = {
        "student": cfg.student,
        "n_docs": len(ids),
        "dim": dim,
        "dtype": "float16",
        "frozen": True,
        "minutes": round((time.time() - t0) / 60, 2),
        "note": "document encoder snapshot at index build; never refreshed in V12 primary protocol",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v12-index] DONE {meta}", flush=True)
    return FrozenIndex(emb_path, ids, cfg.index_device, cfg.retrieve_chunk)


def load_index(cfg: V12Config) -> FrozenIndex:
    emb_path, meta_path = index_paths(cfg)
    if not emb_path.exists():
        raise FileNotFoundError(f"missing index {emb_path}; run build-index")
    ids = load_corpus_ids(cfg)
    if cfg.max_docs:
        ids = ids[: cfg.max_docs]
    return FrozenIndex(emb_path, ids, cfg.index_device, cfg.retrieve_chunk)
