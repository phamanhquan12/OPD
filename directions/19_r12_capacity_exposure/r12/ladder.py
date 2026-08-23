"""Teacher ladder sanity: Q_T, agreement, score-scale, τ calibration.

Uses the existing MiniLM bi-encoder index only as a shared candidate generator.
Those slates are not an A1 student. Empirical Q_T decides teacher order.
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from opera.r12.a1_config import (
    CALIB_N,
    DISAGREE_MIN,
    H_STAR_FRAC,
    LADDER_CAND_K,
    PROBE_STUDENT,
    TEACHERS,
    A1Config,
)
from opera.r12.metrics_a1 import (
    agreement,
    calibrate_tau_median,
    graded_ndcg,
    mrr_at,
    novelty,
    softmax_entropy_np,
)
from opera.r12.v12wrap import v12_cfg
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import retrieve_rows
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.trecdl import ensure_trecdl

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year  # noqa: E402


def _trec(v12) -> tuple[list[str], list[str], dict]:
    ensure_trecdl(str(v12.trecdl_dir))
    qids, qtexts, qrels = [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qrels.update(yr)
    return qids, qtexts, qrels


def _score_teachers(a1: A1Config, qids, qtexts, doc_ids, doc_texts, keys=None):
    keys = keys or list(TEACHERS)
    out = {}
    for key in keys:
        name = TEACHERS[key]
        v12 = v12_cfg(a1, PROBE_STUDENT, name, method_tag=f"r12_ladder_{key}")
        teacher = make_teacher(v12, fake=False)
        try:
            scores = teacher.score_slates(qids, qtexts, doc_ids, doc_texts)
        finally:
            teacher.close()
        out[key] = scores.astype(np.float32)
        print(f"[r12-ladder] scored {key} {name} slates={len(qids)} k={len(doc_ids[0])}",
              flush=True)
    return out


def _pair_stats(scores: np.ndarray, doc_ids: list[list[str]], qrels: dict, qids: list[str]):
    n_ok = n_tot = 0
    for i, q in enumerate(qids):
        rel = qrels.get(q, {})
        ids = doc_ids[i]
        k = len(ids)
        for a in range(k):
            ga = int(rel.get(ids[a], 0) or 0)
            for b in range(a + 1, k):
                gb = int(rel.get(ids[b], 0) or 0)
                if ga == gb:
                    continue
                n_tot += 1
                pred = scores[i, a] - scores[i, b]
                if (pred > 0 and ga > gb) or (pred < 0 and ga < gb):
                    n_ok += 1
    return (n_ok / n_tot) if n_tot else float("nan"), n_tot


def run_ladder(a1: A1Config) -> dict:
    a1.ensure_dirs()
    v12 = v12_cfg(a1, PROBE_STUDENT, TEACHERS["L6"], method_tag="r12_ladder_probe")
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    qids, qtexts, qrels = _trec(v12)
    if a1.smoke:
        qids, qtexts = qids[:8], qtexts[:8]
        qrels = {q: qrels[q] for q in qids}

    k = LADDER_CAND_K if not a1.smoke else min(32, LADDER_CAND_K)
    print(f"[r12-ladder] probe={PROBE_STUDENT} n_q={len(qids)} cand_k={k}", flush=True)

    doc_ids_all, rows_all = [], []
    bs = 8
    for s in range(0, len(qids), bs):
        e = min(s + bs, len(qids))
        _, _, rows = retrieve_rows(student, index, qtexts[s:e], k)
        for r in rows:
            ids = [index.ids[int(j)] for j in r]
            doc_ids_all.append(ids)
            rows_all.append(r)
        print(f"[r12-ladder] retrieve {e}/{len(qids)}", flush=True)
    doc_texts = corpus.gather(np.stack(rows_all, 0))

    t_scores = _score_teachers(a1, qids, qtexts, doc_ids_all, doc_texts)

    quality = {}
    for key, sc in t_scores.items():
        ndcgs, mrrs = [], []
        for i, q in enumerate(qids):
            order = np.argsort(-sc[i])
            ranked = [doc_ids_all[i][int(j)] for j in order]
            ndcgs.append(graded_ndcg(ranked, qrels[q], 10))
            mrrs.append(mrr_at(ranked, qrels[q], 10))
        pacc, n_pairs = _pair_stats(sc, doc_ids_all, qrels, qids)
        quality[key] = {
            "ndcg@10": float(np.mean(ndcgs)),
            "mrr@10": float(np.mean(mrrs)),
            "pairwise_acc": float(pacc),
            "n_judged_pairs": int(n_pairs),
            "hf": TEACHERS[key],
        }
        print(f"[r12-ladder] Q[{key}] nDCG={quality[key]['ndcg@10']:.4f} "
              f"MRR={quality[key]['mrr@10']:.4f} pair={pacc:.4f}", flush=True)

    ordered = sorted(quality, key=lambda k: (quality[k]["ndcg@10"], quality[k]["pairwise_acc"]))
    empirical = {"weakest": ordered[0], "mid": ordered[1], "strongest": ordered[2], "order": ordered}

    agree = {}
    keys = list(TEACHERS)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            vals = [agreement(t_scores[a][q, :32], t_scores[b][q, :32]) for q in range(len(qids))]
            nov = [novelty(t_scores[a][q, :32], t_scores[b][q, :32]) for q in range(len(qids))]
            agree[f"{a}_{b}"] = {
                "agreement_top32": float(np.mean(vals)),
                "disagreement_top32": float(np.mean(nov)),
            }

    # Uncalibrated score-scale on Top-32
    scale = {}
    for key, sc in t_scores.items():
        sl = sc[:, :32]
        h1 = softmax_entropy_np(sl, 1.0)
        margins = np.abs(np.sort(sl, axis=1)[:, -1] - np.sort(sl, axis=1)[:, -2])
        scale[key] = {
            "std": float(sl.std()),
            "mean": float(sl.mean()),
            "median_entropy_tau1": float(np.median(h1)),
            "mean_entropy_tau1": float(float(h1.mean())),
            "median_abs_margin_top2": float(np.median(margins)),
            "q10_abs_margin_top2": float(np.percentile(margins, 10)),
            "q90_abs_margin_top2": float(np.percentile(margins, 90)),
        }

    hstar = H_STAR_FRAC * math.log(32)
    taus = {}
    for key, sc in t_scores.items():
        tau = calibrate_tau_median(sc[:, :32], hstar)
        hc = softmax_entropy_np(sc[:, :32], tau if np.isfinite(tau) else 1.0)
        taus[key] = {
            "tau_t": float(tau) if np.isfinite(tau) else None,
            "h_star": hstar,
            "median_entropy_calibrated": float(np.median(hc)),
            "mean_entropy_calibrated": float(hc.mean()),
        }
        print(f"[r12-ladder] tau_t[{key}]={tau} medianH={np.median(hc):.3f} (target {hstar:.3f})",
              flush=True)

    # Adjacent disagreement on empirical order
    o = empirical["order"]
    adj = []
    for a, b in zip(o, o[1:]):
        adj.append(agree[f"{a}_{b}"]["disagreement_top32"] if f"{a}_{b}" in agree
                   else agree[f"{b}_{a}"]["disagreement_top32"])
    min_adj = min(adj) if adj else 0.0
    q_mono = all(
        quality[o[i]]["ndcg@10"] <= quality[o[i + 1]]["ndcg@10"] + 1e-12
        for i in range(len(o) - 1)
    )
    gate = {
        "q_ordered": bool(q_mono and quality[o[-1]]["ndcg@10"] > quality[o[0]]["ndcg@10"] + 0.005),
        "nontrivial_disagreement": bool(min_adj >= DISAGREE_MIN),
        "min_adjacent_disagreement": float(min_adj),
        "use_empirical_order": True,
        "proceed_to_indexes": bool(
            quality[o[-1]]["ndcg@10"] > quality[o[0]]["ndcg@10"] + 0.005
            and min_adj >= DISAGREE_MIN
        ),
    }

    payload = {
        "probe_student": PROBE_STUDENT,
        "candidate_k": k,
        "n_queries": len(qids),
        "teachers": TEACHERS,
        "quality": quality,
        "empirical_order": empirical,
        "agreement": agree,
        "uncalibrated_scale": scale,
        "tau_t": taus,
        "h_star": hstar,
        "gate": gate,
        "note": (
            "Do not interpret L2/L4/L6 as matched to BGE small/base/large. "
            "τ_T is frozen globally from median-entropy matching on this probe. "
            "Uncalibrated scale is logged so calibration cannot hide a confound."
        ),
    }
    path = a1.reports / "r12_a1_ladder.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tau_path = a1.reports / "r12_a1_tau_t.json"
    tau_path.write_text(json.dumps({"tau_t": {k: v["tau_t"] for k, v in taus.items()},
                                    "h_star": hstar, "probe": "minilm_trec_top32"}, indent=2),
                        encoding="utf-8")
    print(f"[r12-ladder] wrote {path}", flush=True)
    print(f"[r12-ladder] empirical order {ordered} proceed={gate['proceed_to_indexes']}", flush=True)
    if not gate["proceed_to_indexes"]:
        print("[r12-ladder] GATE FAIL: do not spend 54 training cells", flush=True)
    return payload


def run_calibrate_students(a1: A1Config) -> dict:
    """Fit τ_S per BGE student on design Top-32 so median H_S = H*. Requires indexes."""
    from opera.r12.a1_config import STUDENTS
    a1.ensure_dirs()
    hstar = H_STAR_FRAC * math.log(32)
    out = {"h_star": hstar, "tau_s": {}}
    n = 64 if a1.smoke else CALIB_N
    for skey, sname in STUDENTS.items():
        v12 = v12_cfg(a1, sname, TEACHERS["L6"], method_tag=f"r12_taus_{skey}")
        from opera.v12.index import index_paths
        emb, _ = index_paths(v12)
        if not emb.exists():
            print(f"[r12-cal] skip {skey}: no index yet", flush=True)
            continue
        student = make_student(v12)
        index = load_index(v12)
        qids, qtexts = load_partition(v12, "design")
        qids, qtexts = qids[:n], qtexts[:n]
        scores = []
        for s in range(0, len(qids), 16):
            e = min(s + 16, len(qids))
            _, sc, _ = retrieve_rows(student, index, qtexts[s:e], 32)
            scores.append(sc)
        scores = np.concatenate(scores, 0)
        tau = calibrate_tau_median(scores, hstar)
        out["tau_s"][skey] = float(tau) if np.isfinite(tau) else None
        print(f"[r12-cal] tau_s[{skey}]={tau}", flush=True)
    path = a1.reports / "r12_a1_tau_s.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
