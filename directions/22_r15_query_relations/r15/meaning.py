"""External meaning check: R^T vs gold-qrel Jaccard on the A0 query set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.r12.a1_config import A1Config, STUDENTS, TEACHERS
from opera.r12.exposure import nested_stages
from opera.r12.v12wrap import v12_cfg
from opera.r13.metrics import json_clean
from opera.r15.config import N_QUERIES, STUDENT_KEY, TEACHER_KEY, R15Config, r15_from_args
from opera.r15.metrics import pairwise_jaccard, triu_spearman
from opera.v12.data import load_eval_qrels, load_partition


def diagnostic_queries(v12, n: int, seed: int):
    qids, qtexts = load_partition(v12, "final_train")
    plans = nested_stages(qids, qtexts, seed)
    ids = []
    for p in plans:
        ids.extend(p.qids_low)
    return ids[:n]


def run_meaning(cfg: R15Config) -> dict:
    raw_path = cfg.reports / "r15_a0.json"
    arr_path = cfg.reports / "r15_a0_arrays.npz"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    z = np.load(arr_path)
    r_t = z["R_T"].astype(np.float64)
    n = int(raw["n_queries"])
    a1 = A1Config(v12_root=cfg.v12_root, r12_root=cfg.r12_root, device=cfg.device,
                  index_device=cfg.index_device, seed=cfg.seed, smoke=False)
    v12 = v12_cfg(a1, STUDENTS[STUDENT_KEY], TEACHERS[TEACHER_KEY], method_tag="r15_a0")
    qids = diagnostic_queries(v12, n, int(raw["seed"]))
    gold = {q: set(v) for q, v in load_eval_qrels(v12).items()}
    sets = [frozenset(gold.get(q, set())) for q in qids]
    n_with = sum(1 for s in sets if s)
    j = pairwise_jaccard(sets)
    rho_all = triu_spearman(r_t, j)
    both = [i for i, s in enumerate(sets) if s]
    rho_both = float("nan")
    j_both_mean = float("nan")
    if len(both) >= 8:
        idx = np.array(both)
        rho_both = triu_spearman(r_t[np.ix_(idx, idx)], j[np.ix_(idx, idx)])
        j_both_mean = float(j[np.ix_(idx, idx)][np.triu_indices(len(both), 1)].mean())
    off = j[np.triu_indices(n, 1)]
    out = {
        "n_queries": n,
        "n_with_qrels": n_with,
        "gold_jaccard_mean": float(off.mean()),
        "gold_jaccard_frac_pos": float(np.mean(off > 0)),
        "spearman_gold_all": rho_all,
        "spearman_gold_both_labeled": rho_both,
        "gold_jaccard_mean_both_labeled": j_both_mean,
        "union_size": raw.get("union_size"),
        "spearman_local": raw.get("spearman_local_jaccard"),
        "spearman_probe": raw.get("spearman_probe_jaccard"),
        "R_T": raw.get("R_T"),
        "R_T_null": raw.get("R_T_null"),
        "R_T_hist": raw.get("R_T_hist"),
        "cka_pre": raw.get("cka_pre"),
        "cka_post_mean": raw.get("cka_post_mean"),
        "g_rel_mean": raw.get("g_rel_mean"),
        "kl_pre": raw.get("kl_pre"),
        "kl_post_mean": raw.get("kl_post_mean"),
        "decision_frozen": (raw.get("decision") or {}).get("fork"),
        "note": (
            "Local Top-32 supports are nearly disjoint (union≈n·k), so local "
            "teacher-preferred Jaccard is structurally near zero. Gold-qrel "
            "Jaccard is the non-degenerate external check."
        ),
    }
    path = cfg.reports / "r15_a0_meaning.json"
    path.write_text(json.dumps(json_clean(out), indent=2), encoding="utf-8")
    print(json.dumps(json_clean(out), indent=2), flush=True)
    print(f"[r15-a0] wrote {path}", flush=True)
    return out
