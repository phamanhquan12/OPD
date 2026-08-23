"""R15-A0b: cross-probe functional consistency. Not a rerun of A0. No B1."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from opera.r12.a1_config import A1Config, PROTOCOL_CLAIM
from opera.r12.train_a1 import load_taus
from opera.r13.metrics import json_clean
from opera.r13.train_b1 import ensure_local_teacher_cache, persist_local_teacher_cache
from opera.r15.a0 import (
    diagnostic_queries,
    encode_Z,
    retrieve,
    score_rows,
    score_shared,
    v12_for_a0,
)
from opera.r15.analyze_a0b import decide_a0b
from opera.r15.config import (
    A0B_ANCHOR_SEED,
    A0B_HYPOTHESIS,
    DECILE,
    M_A,
    METHOD_LONG,
    METHOD_NAME,
    N_BOOT,
    N_SHUFFLE,
    NN_KS,
    NN_PRIMARY_K,
    STUDENT_KEY,
    TEACHER_KEY,
    R15Config,
)
from opera.r15.metrics import (
    bootstrap_decile_delta,
    bootstrap_triu_spearman,
    column_shuffle_null,
    cosine_gram,
    decile_contrast,
    pick_disjoint_anchors,
    row_zscore,
    shuffle_nn_overlap,
    summarize_offdiag,
    triu_spearman,
)
from opera.v12.data import load_corpus_texts
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher

RETRIEVE_BS = 16


def _pulse(msg: str) -> None:
    p = Path(os.environ.get("V12_ROOT", "/tmp")) / "r15_heartbeat.txt"
    try:
        p.write_text(f"{time.strftime('%H:%M:%S')} {msg}\n", encoding="utf-8")
    except OSError:
        pass


def local_kl_grads(z: np.ndarray, doc_emb: torch.Tensor, teacher: np.ndarray,
                   tau_s: float, tau_t: float, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """∇_{z_i} reverse-KL on each query's own Top-K. Encoder is not in the graph."""
    parts_g, parts_kl = [], []
    t_all = np.asarray(teacher, dtype=np.float32)
    for s in range(0, z.shape[0], RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, z.shape[0])
        zi = torch.from_numpy(z[s:e]).to(device).float().requires_grad_(True)
        emb = doc_emb[s:e].to(device).float()
        tt = torch.from_numpy(t_all[s:e]).to(device).float()
        sc = torch.einsum("bd,bkd->bk", zi, emb)
        log_ps = F.log_softmax(sc / tau_s, dim=-1)
        ps = log_ps.exp()
        log_pt = F.log_softmax(tt / tau_t, dim=-1)
        kl = (ps * (log_ps - log_pt)).sum(dim=-1)
        g = torch.autograd.grad(kl.sum(), zi)[0]
        parts_g.append(g.detach().cpu().numpy())
        parts_kl.append(kl.detach().cpu().numpy())
    return np.concatenate(parts_g, 0), np.concatenate(parts_kl, 0)


def run_a0b(cfg: R15Config) -> dict:
    cfg.ensure_dirs()
    ensure_local_teacher_cache(cfg.v12_root)
    v12 = v12_for_a0(cfg)
    a1 = A1Config(v12_root=cfg.v12_root, r12_root=cfg.r12_root, device=cfg.device,
                  index_device=cfg.index_device, encode_batch=cfg.encode_batch,
                  teacher_batch=cfg.teacher_batch, seed=cfg.seed, k=cfg.k,
                  smoke=cfg.smoke)
    taus = load_taus(a1, STUDENT_KEY, TEACHER_KEY)
    tau_s, tau_t = taus.tau_s, taus.tau_t
    m_a = 8 if cfg.smoke else M_A
    m_b = cfg.m_b
    n_boot = 32 if cfg.smoke else N_BOOT
    n_shuffle = 20 if cfg.smoke else N_SHUFFLE
    qids, qtexts = diagnostic_queries(v12, cfg)
    print(
        f"[r15-a0b] {METHOD_NAME} n={len(qids)} |A|={m_a} |B|={m_b} k={cfg.k} "
        f"anchor_seed={A0B_ANCHOR_SEED} tau_s={tau_s:.4f} tau_t={tau_t:.4f}",
        flush=True,
    )
    print(f"[r15-a0b] hypothesis={A0B_HYPOTHESIS}", flush=True)
    _pulse(f"a0b start n={len(qids)}")

    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12)
    t_calls0 = int(teacher.n_scored)

    z = encode_Z(student, qtexts)
    _, rows = retrieve(student, index, qtexts, cfg.k)
    union = int(len(np.unique(rows)))
    anchors_a, anchors_b = pick_disjoint_anchors(rows, m_a, m_b, A0B_ANCHOR_SEED)
    if set(anchors_a.tolist()) & set(anchors_b.tolist()):
        raise RuntimeError("A ∩ B nonempty — anchors were not disjoint")
    print(
        f"[r15-a0b] union={union} |A|={len(anchors_a)} |B|={len(anchors_b)} "
        f"disjoint=yes (picked before teacher scoring)",
        flush=True,
    )

    t_local = score_rows(teacher, index, corpus, qids, qtexts, rows, "local")
    t_a = score_shared(teacher, index, corpus, qids, qtexts, anchors_a, tag="A")
    t_b = score_shared(teacher, index, corpus, qids, qtexts, anchors_b, tag="B")

    r_a = cosine_gram(row_zscore(t_a))
    r_b = cosine_gram(row_zscore(t_b))
    r_a_null = cosine_gram(row_zscore(column_shuffle_null(t_a, A0B_ANCHOR_SEED + 1)))
    rho = triu_spearman(r_a, r_b)
    rho_boot = bootstrap_triu_spearman(r_a, r_b, n_boot, A0B_ANCHOR_SEED + 2)

    nn = {str(k): shuffle_nn_overlap(r_a, r_b, k, n_shuffle, A0B_ANCHOR_SEED + 3) for k in NN_KS}

    print("[r15-a0b] local reverse-KL gradients wrt query embeddings", flush=True)
    doc_emb = index.doc_emb(rows)
    g_vec, kl = local_kl_grads(z, doc_emb, t_local, tau_s, tau_t, student.device)
    r_g = cosine_gram(g_vec)
    rho_g = triu_spearman(r_a, r_g)
    dec = decile_contrast(r_a, r_g, DECILE)
    dec_boot = bootstrap_decile_delta(r_a, r_g, n_boot, A0B_ANCHOR_SEED + 4, DECILE)

    print(
        f"[r15-a0b] rho_crossprobe={rho:.4f} boot=[{rho_boot.get('p025')}, {rho_boot.get('p975')}] "
        f"NN@{NN_PRIMARY_K}={nn[str(NN_PRIMARY_K)]['obs']:.4f} "
        f"null_p95={nn[str(NN_PRIMARY_K)]['null_p95']:.4f} "
        f"G_decile Δ={dec.get('delta')} CI=[{dec_boot.get('p025')}, {dec_boot.get('p975')}]",
        flush=True,
    )

    raw = {
        "stage": "R15-A0b",
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "hypothesis": A0B_HYPOTHESIS,
        "protocol": PROTOCOL_CLAIM,
        "a0_status": "KILL_R15_A0 remains registered; this is not a relabel of A0",
        "n_queries": len(qids),
        "m_a": int(len(anchors_a)),
        "m_b": int(len(anchors_b)),
        "k": int(cfg.k),
        "query_seed": int(cfg.seed),
        "anchor_seed": int(A0B_ANCHOR_SEED),
        "disjoint": True,
        "smoke": bool(cfg.smoke),
        "tau_s": tau_s,
        "tau_t": tau_t,
        "teacher_new": int(teacher.n_scored - t_calls0),
        "union_size": union,
        "R_A": summarize_offdiag(r_a),
        "R_B": summarize_offdiag(r_b),
        "R_A_null": summarize_offdiag(r_a_null),
        "rho_crossprobe": rho,
        "rho_crossprobe_boot": rho_boot,
        "nn_overlap": nn,
        "rho_RA_G": rho_g,
        "kl_local_mean": float(kl.mean()) if kl.size else float("nan"),
        "g_decile": dec,
        "g_decile_boot": dec_boot,
        "n_boot": n_boot,
        "n_shuffle": n_shuffle,
    }
    gate = decide_a0b(raw)
    raw["decision"] = gate
    out = cfg.reports / "r15_a0b.json"
    out.write_text(json.dumps(json_clean(raw), indent=2), encoding="utf-8")
    (cfg.reports / "r15_a0b_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    np.savez_compressed(
        cfg.reports / "r15_a0b_arrays.npz",
        T_A=t_a.astype(np.float32),
        T_B=t_b.astype(np.float32),
        R_A=r_a.astype(np.float32),
        R_B=r_b.astype(np.float32),
        G=r_g.astype(np.float32),
        anchors_a=anchors_a.astype(np.int64),
        anchors_b=anchors_b.astype(np.int64),
    )
    teacher.close()
    persist_local_teacher_cache(cfg.v12_root)
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    print(f"[r15-a0b] wrote {out} decision={gate.get('fork')}", flush=True)
    return raw
