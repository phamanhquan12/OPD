"""R14-A0: retain Top-32 stage banks and score the forgetting matrix. No replay."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from opera.r12.a1_config import (
    D_HIGH,
    FIT_N,
    PROTOCOL,
    PROTOCOL_CLAIM,
    STUDENTS,
    TEACHERS,
    A1Config,
)
from opera.r12.exposure import nested_stages
from opera.r12.metrics_a1 import slate_dist_stats
from opera.r12.train_a1 import fingerprint, load_taus, preflight_or_die, train_on_bank
from opera.r12.v12wrap import v12_cfg
from opera.r13.config import R13Config, STUDENT_KEY, TEACHER_KEY
from opera.r13.metrics import json_clean
from opera.r13.train_b1 import (
    _bank_kl,
    _student_scores,
    collect_arm_bank,
    collect_top32_bank,
    ensure_local_teacher_cache,
    persist_local_teacher_cache,
)
from opera.r14.config import (
    A0_D_ON,
    A0_HYPOTHESIS,
    A0_SEEDS,
    ARM,
    METHOD_LONG,
    METHOD_NAME,
    R14Config,
    cell_id,
)
from opera.r14.metrics import (
    correction_mask,
    correction_retained,
    f_agree,
    f_hat,
    jaccard_and_overlap,
    pair_agreement,
)
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.index import index_paths, load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.virtual_optim import make_adamw

RETRIEVE_BS = 16


def _pulse(msg: str) -> None:
    p = Path(os.environ.get("V12_ROOT", "/tmp")) / "r14_heartbeat.txt"
    try:
        p.write_text(f"{time.strftime('%H:%M:%S')} {msg}\n", encoding="utf-8")
    except OSError:
        pass


def as_r13(cfg: R14Config) -> R13Config:
    return R13Config(
        v12_root=cfg.v12_root,
        r12_root=cfg.r12_root,
        r13_root=cfg.r14_root,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        seed=cfg.seed,
        m=cfg.m,
        k=cfg.k,
        h=8,
        smoke=cfg.smoke,
    )


def a1_view(cfg: R14Config, seed: int) -> A1Config:
    return A1Config(
        v12_root=cfg.v12_root,
        r12_root=cfg.r12_root,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        seed=seed,
        k=cfg.k,
        smoke=cfg.smoke,
    )


def retrieve_overlap(student, index, bank, k: int) -> dict:
    _pulse(f"overlap n={len(bank.qids)} k={k}")
    packs = []
    for s in range(0, len(bank.qids), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(bank.qids))
        q = student.encode_queries_eval(bank.qtexts[s:e])
        _, rows = index.search(q, k)
        packs.append(rows)
    new_rows = np.concatenate(packs, 0)
    return jaccard_and_overlap(bank.rows, new_rows)


def _eval_bank(bank, student, tau_s, tau_t) -> dict:
    s = _student_scores(bank, student)
    _pulse(f"eval_bank n={len(bank.qids)}")
    return {
        "kl": _bank_kl(bank, student, tau_s, tau_t),
        "A": pair_agreement(s, bank.teacher),
        "scores": s,
    }


def _derive(banks: list, scores: list[list[np.ndarray | None]],
            kl: list[list[float | None]], agree: list[list[float | None]]) -> dict:
    """scores/kl/agree indexed [bank][ckpt] with ckpt = 0 collect, then 1.. after each fit."""
    n_b = len(banks)
    n_t = len(kl[0]) if n_b else 0
    gains, fhats, fAs, rcorr = [], [], [], []
    rcorr_by_lag: dict[int, list[float]] = {}
    for i in range(n_b):
        l_ii = kl[i][i]
        l_fit = kl[i][i + 1] if i + 1 < n_t else None
        a_ii = agree[i][i]
        a_fit = agree[i][i + 1] if i + 1 < n_t else None
        g = (float(l_ii) - float(l_fit)) if l_ii is not None and l_fit is not None else None
        gains.append(g)
        s_c, s_f, tch = scores[i][i], scores[i][i + 1] if i + 1 < n_t else None, banks[i].teacher
        corr = correction_mask(s_c, s_f, tch) if s_c is not None and s_f is not None else None
        for t in range(i + 2, n_t):
            if l_ii is None or l_fit is None or kl[i][t] is None:
                continue
            fh = f_hat(l_ii, l_fit, kl[i][t])
            fa = f_agree(a_fit, agree[i][t]) if a_fit is not None else float("nan")
            fhats.append(fh)
            fAs.append(fa)
            lag = t - (i + 1)
            rec = float("nan")
            if corr is not None and scores[i][t] is not None:
                rec = correction_retained(scores[i][t], tch, corr)
            rcorr.append(rec)
            rcorr_by_lag.setdefault(lag, []).append(rec)
    def _med(xs):
        a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=np.float64)
        return float(np.median(a)) if a.size else float("nan")
    def _mean(xs):
        a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], dtype=np.float64)
        return float(np.mean(a)) if a.size else float("nan")
    return {
        "G": gains,
        "mean_G": _mean(gains),
        "median_Fhat": _med(fhats),
        "mean_Fhat": _mean(fhats),
        "Fhat": fhats,
        "median_FA": _med(fAs),
        "mean_FA": _mean(fAs),
        "mean_Rcorr": _mean(rcorr),
        "Rcorr_by_lag": {str(k): _mean(v) for k, v in sorted(rcorr_by_lag.items())},
        "n_Fhat": sum(1 for x in fhats if x is not None and np.isfinite(x)),
    }


def run_cell(cfg: R14Config, seed: int) -> dict:
    cid = cell_id(seed)
    cell_dir = cfg.cells_dir / cid
    cell_dir.mkdir(parents=True, exist_ok=True)
    done = cell_dir / "done.json"
    if done.exists() and not cfg.smoke:
        print(f"[r14-a0] skip {cid}", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))

    r13 = as_r13(cfg)
    a1 = a1_view(cfg, seed)
    taus = load_taus(a1, STUDENT_KEY, TEACHER_KEY)
    tau_s, tau_t = taus.tau_s, taus.tau_t
    v12 = v12_cfg(a1, STUDENTS[STUDENT_KEY], TEACHERS[TEACHER_KEY],
                  seed=seed, method_tag=cid)
    v12.ensure_dirs()
    emb_path, _ = index_paths(v12)
    if not emb_path.exists():
        raise SystemExit(f"missing index {emb_path}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    student = make_student(v12)
    student.role = "query"
    doc_tower = student.frozen_document_clone()
    fp0 = fingerprint(student)
    fp_doc0 = fingerprint(doc_tower)
    if fp0 != fp_doc0:
        raise SystemExit("query and frozen document towers differ at init")
    print(f"[r14-a0] {cid} {A0_HYPOTHESIS} taus={taus.as_dict()} K={cfg.k}", flush=True)

    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    ensure_local_teacher_cache(cfg.v12_root)
    teacher = make_teacher(v12, fake=False)
    print(f"[r14-a0] teacher sqlite={teacher.cache.path}", flush=True)
    params = student.trainable_parameters()
    if any(p.requires_grad for p in doc_tower.model.parameters()):
        raise SystemExit("document tower is not frozen")
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)

    qids_fit, qtexts_fit = load_partition(v12, "design")
    nfit = 16 if cfg.smoke else min(FIT_N, 64)
    b_fit = collect_top32_bank(r13, student, index, corpus, teacher,
                               qids_fit[:nfit], qtexts_fit[:nfit])
    preflight_or_die(
        slate_dist_stats(b_fit.student0, b_fit.teacher, tau_s, tau_t),
        student_key=STUDENT_KEY, teacher_key=TEACHER_KEY,
    )

    qids_tr, qtexts_tr = load_partition(v12, "final_train")
    if cfg.smoke:
        qids_tr, qtexts_tr = qids_tr[:256], qtexts_tr[:256]
        plans = nested_stages(qids_tr, qtexts_tr, seed, d_high=min(D_HIGH, 64), n_stages=2, n_steps=8)
    else:
        plans = nested_stages(qids_tr, qtexts_tr, seed)

    banks = []
    # kl[i][t] for t = collect_i .. after last fit. Use a dense [n_banks][n_ckpts]
    # ckpt index t: t==i is collect-time θ_i; t==i+1 is after fitting bank i.
    n_stages = len(plans)
    n_ckpts = n_stages + 1
    kl: list[list[float | None]] = [[None] * n_ckpts for _ in range(n_stages)]
    agree: list[list[float | None]] = [[None] * n_ckpts for _ in range(n_stages)]
    scores: list[list[np.ndarray | None]] = [[None] * n_ckpts for _ in range(n_stages)]
    overlap: list[list[dict | None]] = [[None] * n_ckpts for _ in range(n_stages)]
    rho_logs = []
    rho_pos = 0
    step = 0
    t0 = time.time()
    teacher_calls0 = int(teacher.n_scored)

    try:
        for plan in plans:
            i = plan.stage
            qids_s, qtxt_s = plan.qids_high, plan.qtexts_high
            if cfg.smoke:
                qids_s, qtxt_s = qids_s[:16], qtxt_s[:16]
            print(f"[r14-a0] {cid} collect stage={i} n={len(qids_s)} steps={plan.n_steps}", flush=True)
            _pulse(f"{cid} collect stage={i} n={len(qids_s)}")
            bank = collect_arm_bank(r13, student, index, corpus, teacher, qids_s, qtxt_s, ARM, seed)
            banks.append(bank)
            ev = _eval_bank(bank, student, tau_s, tau_t)
            kl[i][i] = ev["kl"]
            agree[i][i] = ev["A"]
            scores[i][i] = ev["scores"]
            print(
                f"[r14-a0] {cid} L_{i},{i}={ev['kl']:.4f} A_{i},{i}={ev['A']:.4f}",
                flush=True,
            )

            nst = plan.n_steps if not cfg.smoke else max(1, plan.n_steps)
            remain = nst
            while remain > 0:
                chunk = min(16, remain)
                kl_pre = _bank_kl(bank, student, tau_s, tau_t)
                train_on_bank(
                    student, opt, params, bank, chunk, v12.batch_queries,
                    tau_s, tau_t, v12.grad_clip, rng, student.device,
                )
                step += chunk
                remain -= chunk
                kl_post = _bank_kl(bank, student, tau_s, tau_t)
                rho = (kl_pre - kl_post) / (kl_pre + 1e-12)
                if rho > 0:
                    rho_pos += 1
                rho_logs.append({"step": step, "stage": i, "rho_local": float(rho),
                                 "kl_pre": float(kl_pre), "kl_post": float(kl_post)})
                print(f"[r14-a0] {cid} step={step} rho_local={rho:.4f}", flush=True)
                _pulse(f"{cid} step={step} rho_local={rho:.4f}")

            t = i + 1
            for j, bj in enumerate(banks):
                evj = _eval_bank(bj, student, tau_s, tau_t)
                kl[j][t] = evj["kl"]
                agree[j][t] = evj["A"]
                scores[j][t] = evj["scores"]
                ov = retrieve_overlap(student, index, bj, cfg.k)
                overlap[j][t] = ov
                print(
                    f"[r14-a0] {cid} after fit {i}: L_{j},{t}={evj['kl']:.4f} "
                    f"A={evj['A']:.4f} J={ov['jaccard']:.3f} O={ov['overlap_at_k']:.3f}",
                    flush=True,
                )
    finally:
        teacher.close()
        persist_local_teacher_cache(cfg.v12_root)

    derived = _derive(banks, scores, kl, agree)
    n_log = max(len(rho_logs), 1)
    payload = {
        "cell": cid,
        "arm": ARM,
        "seed": seed,
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "hypothesis": A0_HYPOTHESIS,
        "protocol": PROTOCOL,
        "protocol_claim": PROTOCOL_CLAIM,
        "replay": False,
        "M": cfg.m,
        "K": cfg.k,
        "d_on": A0_D_ON if not cfg.smoke else "smoke",
        "n_banks": len(banks),
        "n_queries_per_bank": [len(b.qids) for b in banks],
        "tau": taus.as_dict(),
        "fingerprint0": fp0,
        "fingerprint1": fingerprint(student),
        "doc_tower_unchanged": fingerprint(doc_tower) == fp_doc0,
        "steps": step,
        "teacher_forwards": int(teacher.n_scored) - teacher_calls0,
        "hours": (time.time() - t0) / 3600.0,
        "rho_local_frac": rho_pos / n_log,
        "log": rho_logs,
        "kl": kl,
        "A": agree,
        "overlap": overlap,
        "derived": derived,
        "smoke": cfg.smoke,
    }
    # Drop raw score arrays from JSON; they are huge.
    done.write_text(json.dumps(json_clean(payload), indent=2), encoding="utf-8")
    print(
        f"[r14-a0] DONE {cid} median_Fhat={derived['median_Fhat']} "
        f"mean_G={derived['mean_G']} Rcorr={derived['Rcorr_by_lag']}",
        flush=True,
    )
    return payload


def run_a0(cfg: R14Config, seeds: tuple[int, ...] | None = None) -> dict:
    cfg.ensure_dirs()
    seeds = seeds or ((cfg.seed,) if cfg.smoke else A0_SEEDS)
    freeze = {
        "stage": "R14-A0",
        "method": METHOD_NAME,
        "hypothesis": A0_HYPOTHESIS,
        "arm": ARM,
        "student": STUDENT_KEY,
        "teacher": TEACHER_KEY,
        "seeds": list(seeds),
        "D_on": A0_D_ON,
        "K": cfg.k,
        "M": cfg.m,
        "replay": False,
        "object": "forgetting matrix L_i,t on standard Top32 reverse-KL OPD",
        "do_not": [
            "implement replay until GO_R14_A0",
            "spatial support selection (R13 closed)",
            "Qwen",
            "LambdaLoss as the R14 method",
            "claim strict on-policy if replay is later added",
        ],
    }
    (cfg.reports / "r14_a0_preregister.json").write_text(
        json.dumps(freeze, indent=2), encoding="utf-8",
    )
    print(json.dumps(freeze, indent=2), flush=True)
    out = [run_cell(cfg, z) for z in seeds]
    summary = {"n_cells": len(out), "cells": [c["cell"] for c in out]}
    (cfg.reports / "r14_a0_cells.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    persist_local_teacher_cache(cfg.v12_root)
    return summary
