"""Collect single-query virtual-update transfer pairs ρ_ij. No qrels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from opera.r10.config import PACK_CHUNK, R10Config
from opera.v12.config import V12Config
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import (
    SlatePack,
    eval_scores,
    opd_loss,
    pack_slates,
    train_scores,
)
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.routability import (
    FrozenSlate,
    boundary_utility,
    reverse_kl,
    score_margin,
    softmax_entropy,
)
from opera.v12.teacher_cache import make_teacher
from opera.v12.train import load_taus
from opera.v12.virtual_optim import apply_params_, functional_step_from_live, restore_params_

FEATURE_NAMES = (
    "h_teacher",
    "h_student",
    "kl",
    "margin_teacher",
    "margin_student",
    "n_inversions",
    "empty_inv",
    "delta_scores_mean",
    "delta_scores_std",
    "score_cosine",
    "top1_disagree",
    "topn_jaccard",
)


def as_v12(cfg: R10Config) -> V12Config:
    return V12Config(
        root=str(cfg.v12_root_path),
        teacher=cfg.teacher,
        student=cfg.student,
        pair_name=cfg.pair_name,
        k=cfg.k,
        n=cfg.n,
        batch_queries=64,
        split_a=32,
        split_b=32,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        max_seq_length=cfg.max_seq_length,
        teacher_max_length=cfg.teacher_max_length,
        seed=cfg.seed,
        arm="vanilla",
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        index_device=cfg.index_device,
        compute_device=cfg.device,
        method_tag="r10_reuse",
        fake_teacher=cfg.fake_teacher,
        tau_r=cfg.tau_r,
    )


def ckpt_path(v12: V12Config, step: int) -> Path | None:
    if step <= 0:
        return None
    p = v12.root_path / "runs" / "vanilla_s13" / "ckpt" / f"step_{step:06d}"
    return p if p.exists() else None


def split_utility_queries(qids: list[str], qtexts: list[str], cfg: R10Config) -> dict:
    """Query-disjoint source/probe × train/test from hypothesis_confirm."""
    n_need = cfg.n_src + cfg.n_probe
    if len(qids) < n_need:
        raise RuntimeError(f"hypothesis_confirm too small: {len(qids)} < {n_need}")
    rng = np.random.default_rng(cfg.seed + 10100)
    perm = rng.permutation(len(qids))
    i = 0

    def take(n: int) -> list[int]:
        nonlocal i
        sl = perm[i:i + n].tolist()
        i += n
        return sl

    src_tr = take(cfg.n_src_train)
    src_te = take(cfg.n_src_test)
    pr_tr = take(cfg.n_probe_train)
    pr_te = take(cfg.n_probe_test)
    return {
        "src_train_idx": src_tr,
        "src_test_idx": src_te,
        "probe_train_idx": pr_tr,
        "probe_test_idx": pr_te,
        "src_train_qids": [qids[j] for j in src_tr],
        "src_test_qids": [qids[j] for j in src_te],
        "probe_train_qids": [qids[j] for j in pr_tr],
        "probe_test_qids": [qids[j] for j in pr_te],
        "src_qids": [qids[j] for j in src_tr + src_te],
        "src_texts": [qtexts[j] for j in src_tr + src_te],
        "probe_qids": [qids[j] for j in pr_tr + pr_te],
        "probe_texts": [qtexts[j] for j in pr_tr + pr_te],
        "n_src_train": cfg.n_src_train,
        "n_src_test": cfg.n_src_test,
        "n_probe_train": cfg.n_probe_train,
        "n_probe_test": cfg.n_probe_test,
        "partition": "hypothesis_confirm",
    }


def slice_pack(pack: SlatePack, idx: int) -> SlatePack:
    sl = pack.slate
    empty = float(len(sl.inversions[idx]) == 0)
    return SlatePack(
        slate=FrozenSlate(
            qids=[sl.qids[idx]],
            qtexts=[sl.qtexts[idx]],
            doc_rows=sl.doc_rows[idx:idx + 1],
            doc_ids=[sl.doc_ids[idx]],
            teacher_logits=sl.teacher_logits[idx:idx + 1],
            student_scores0=sl.student_scores0[idx:idx + 1],
            inversions=[sl.inversions[idx]],
            empty_inv_frac=empty,
        ),
        doc_emb=pack.doc_emb[idx:idx + 1],
    )


def _topn_jaccard(t: torch.Tensor, s: torch.Tensor, n: int) -> torch.Tensor:
    n = int(min(max(n, 1), t.shape[-1]))
    _, ti = torch.topk(t, n, dim=-1)
    _, si = torch.topk(s, n, dim=-1)
    out = t.new_empty(t.shape[0])
    for i in range(t.shape[0]):
        a = set(ti[i].tolist())
        b = set(si[i].tolist())
        u = a | b
        out[i] = (len(a & b) / len(u)) if u else 1.0
    return out


def source_features(pack: SlatePack, tau_s: float, tau_t: float, n: int) -> np.ndarray:
    s = pack.slate.student_scores0
    t = pack.slate.teacher_logits
    ds = t - s
    kl = reverse_kl(s, t, tau_s, tau_t)
    ht = softmax_entropy(t, tau_t)
    hs = softmax_entropy(s, tau_s)
    mt = score_margin(t, n)
    ms = score_margin(s, n)
    n_inv = torch.tensor(
        [len(p) for p in pack.slate.inversions], device=s.device, dtype=s.dtype,
    )
    empty = (n_inv == 0).to(s.dtype)
    cos = F.cosine_similarity(t, s, dim=-1)
    top1_t = torch.argmax(t, dim=-1)
    top1_s = torch.argmax(s, dim=-1)
    disagree = (top1_t != top1_s).to(s.dtype)
    jac = _topn_jaccard(t, s, n)
    cols = [
        ht, hs, kl, mt, ms, n_inv, empty,
        ds.mean(dim=-1), ds.std(dim=-1), cos, disagree, jac,
    ]
    return torch.stack(cols, dim=-1).detach().cpu().float().numpy().astype(np.float32)


def _virtual_params(student, opt, source, tau_s, tau_t, grad_clip):
    params = student.trainable_parameters()
    opt.zero_grad(set_to_none=True)
    loss = opd_loss(train_scores(student, source), source, tau_s, tau_t)
    loss.backward()
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
    virt = functional_step_from_live(params, opt, clip_norm=grad_clip)
    opt.zero_grad(set_to_none=True)
    l0 = float(opd_loss(eval_scores(student, source), source, tau_s, tau_t).item())
    return virt, params, l0


def collect_ckpt(
    cfg: R10Config,
    v12: V12Config,
    step: int,
    split: dict,
) -> dict:
    ckpt = ckpt_path(v12, step)
    student, opt, loaded = _load_student_at_ckpt(v12, ckpt)
    assert int(loaded) == step or (step == 0 and int(loaded) == 0)
    tau_t, tau_s = load_taus(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=v12.fake_teacher)

    src_qids: list[str] = split["src_qids"]
    src_texts: list[str] = split["src_texts"]
    pr_qids: list[str] = split["probe_qids"]
    pr_texts: list[str] = split["probe_texts"]
    n_src, n_pr = len(src_qids), len(pr_qids)

    probe_pack = pack_slates(v12, student, index, corpus, teacher, pr_qids, pr_texts)
    z_prb = student.encode_queries_eval(pr_texts).detach().cpu().float().numpy().astype(np.float32)
    device = next(student.model.parameters()).device
    u0 = boundary_utility(
        probe_pack.slate.student_scores0.to(device),
        probe_pack.slate.inversions,
        cfg.tau_r,
    )

    z_src = np.zeros((n_src, z_prb.shape[1]), dtype=np.float32)
    F_src = np.zeros((n_src, len(FEATURE_NAMES)), dtype=np.float32)
    delta_l = np.full(n_src, np.nan, dtype=np.float64)
    rho = np.full((n_src, n_pr), np.nan, dtype=np.float64)
    local_u0 = np.full(n_src, np.nan, dtype=np.float64)
    local_u1 = np.full(n_src, np.nan, dtype=np.float64)

    for start in range(0, n_src, PACK_CHUNK):
        end = min(start + PACK_CHUNK, n_src)
        pack = pack_slates(
            v12, student, index, corpus, teacher,
            src_qids[start:end], src_texts[start:end],
        )
        z_chunk = student.encode_queries_eval(src_texts[start:end])
        z_src[start:end] = z_chunk.detach().cpu().float().numpy().astype(np.float32)
        F_src[start:end] = source_features(pack, tau_s, tau_t, cfg.n)
        for loc in range(end - start):
            i = start + loc
            src_i = slice_pack(pack, loc)
            u_src0 = boundary_utility(
                src_i.slate.student_scores0.to(device),
                src_i.slate.inversions,
                cfg.tau_r,
            )
            local_u0[i] = float(u_src0[0].item()) if torch.isfinite(u_src0[0]) else float("nan")
            virt, params, l0 = _virtual_params(
                student, opt, src_i, tau_s, tau_t, cfg.grad_clip,
            )
            backup = apply_params_(params, virt)
            try:
                s_src = eval_scores(student, src_i)
                l1 = float(opd_loss(s_src, src_i, tau_s, tau_t).item())
                delta_l[i] = l0 - l1
                u_src1 = boundary_utility(s_src, src_i.slate.inversions, cfg.tau_r)
                local_u1[i] = float(u_src1[0].item()) if torch.isfinite(u_src1[0]) else float("nan")
                s_prb = eval_scores(student, probe_pack)
                u1 = boundary_utility(s_prb, probe_pack.slate.inversions, cfg.tau_r)
                rho[i] = (u1 - u0).detach().cpu().float().numpy().astype(np.float64)
            finally:
                restore_params_(params, backup)
                opt.zero_grad(set_to_none=True)
        print(f"[r10] ckpt={step} sources {end}/{n_src}", flush=True)

    return {
        "ckpt_step": np.full(n_src, step, dtype=np.int32),
        "z_src": z_src,
        "z_prb": z_prb,
        "F_src": F_src,
        "delta_l": delta_l,
        "rho": rho,
        "local_u0": local_u0,
        "local_u1": local_u1,
        "local_success": (delta_l > 1e-8).astype(np.int32),
        "src_qids": np.asarray(src_qids),
        "probe_qids": np.asarray(pr_qids),
        "tau_s": tau_s,
        "tau_t": tau_t,
    }


def flatten_pairs(blob: dict, split: dict) -> dict:
    """Expand (n_src, n_pr) rho into pair rows with split flags."""
    rho = blob["rho"]
    n_src, n_pr = rho.shape
    n_st = int(split["n_src_train"])
    n_pt = int(split["n_probe_train"])
    src_i, pr_j = np.meshgrid(np.arange(n_src), np.arange(n_pr), indexing="ij")
    src_i = src_i.reshape(-1)
    pr_j = pr_j.reshape(-1)
    ckpt = int(blob["ckpt_step"][0])
    F = blob["F_src"][src_i]
    z_i = blob["z_src"][src_i]
    z_j = blob["z_prb"][pr_j]
    src_split = np.where(src_i < n_st, "train", "test")
    pr_split = np.where(pr_j < n_pt, "train", "test")
    return {
        "ckpt_step": np.full(src_i.size, ckpt, dtype=np.int32),
        "src_i": src_i.astype(np.int32),
        "probe_j": pr_j.astype(np.int32),
        "rho": rho.reshape(-1),
        "delta_l": blob["delta_l"][src_i],
        "local_success": blob["local_success"][src_i],
        "local_du": (blob["local_u1"] - blob["local_u0"])[src_i],
        "F_src": F,
        "z_src": z_i,
        "z_prb": z_j,
        "src_split": src_split,
        "probe_split": pr_split,
        "src_qids": blob["src_qids"][src_i],
        "probe_qids": blob["probe_qids"][pr_j],
        "ckpt_norm": np.full(src_i.size, ckpt / 5000.0, dtype=np.float32),
    }


def concat_pairs(parts: list[dict]) -> dict:
    keys = [
        "ckpt_step", "src_i", "probe_j", "rho", "delta_l", "local_success",
        "local_du", "F_src", "z_src", "z_prb", "ckpt_norm",
    ]
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    out["src_split"] = np.concatenate([p["src_split"] for p in parts], axis=0)
    out["probe_split"] = np.concatenate([p["probe_split"] for p in parts], axis=0)
    out["src_qids"] = np.concatenate([p["src_qids"] for p in parts], axis=0)
    out["probe_qids"] = np.concatenate([p["probe_qids"] for p in parts], axis=0)
    return out


def _safe_split(split: dict) -> dict:
    out = {}
    for k, v in split.items():
        if not (k.endswith("_qids") or k.endswith("_idx") or k.startswith("n_") or k == "partition"):
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, list):
            out[k] = [int(x) if isinstance(x, (np.integer,)) else x for x in v]
        else:
            out[k] = v
    return out


def save_pairs(path: Path, pairs: dict, split: dict, feature_names: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ckpt_step=pairs["ckpt_step"],
        src_i=pairs["src_i"],
        probe_j=pairs["probe_j"],
        rho=pairs["rho"],
        delta_l=pairs["delta_l"],
        local_success=pairs["local_success"],
        local_du=pairs["local_du"],
        F_src=pairs["F_src"],
        z_src=pairs["z_src"],
        z_prb=pairs["z_prb"],
        ckpt_norm=pairs["ckpt_norm"],
        src_split=pairs["src_split"],
        probe_split=pairs["probe_split"],
        src_qids=pairs["src_qids"],
        probe_qids=pairs["probe_qids"],
        feature_names=np.asarray(feature_names),
        split_json=np.asarray(json.dumps(_safe_split(split))),
    )
