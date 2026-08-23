"""R11 audit: H0 dropout, then preference stability vs margin/entropy. No training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opera.r10.metrics import auroc, auprc, brier
from opera.r11.collect import (
    as_v12,
    ckpt_path,
    collect_pool,
    load_trec_queries,
    save_pool,
)
from opera.r11.config import (
    ALPHA,
    AUROC_DELTA_MIN,
    H0_MIN_MEDIAN_STD,
    R11Config,
    UNRESOLVED_MIN,
)
from opera.r11.pairs import (
    expand_pairs,
    judged_correct,
    risk_coverage,
    slate_entropy,
)
from opera.r11.teacher_mc import StochasticTeacher, h0_probe
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import retrieve_rows
from opera.v12.hypothesis import _load_student_at_ckpt
from opera.v12.index import load_index
from opera.v12.train import load_taus


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def _analyze_blob(blob: dict, tau_t: float, qrels: dict | None, m_use: int) -> dict:
    t_det = blob["teacher_det"]
    t_mc = blob["teacher_mc"][:, :m_use, :]
    n, k = t_det.shape
    doc_ids = blob["doc_ids"]
    qids = blob["qids"]
    unresolved = []
    point_edges = []
    cred_i = []
    h_slate = []
    # judged
    j_correct = []
    j_conf_stab = []
    j_conf_margin = []
    j_conf_ent = []
    j_conf_pairent = []
    j_phat_asserted = []
    n_judged = 0
    for q in range(n):
        P = expand_pairs(t_det[q], t_mc[q], tau_t, alpha=ALPHA, m_use=m_use)
        h_slate.append(slate_entropy(t_det[q], tau_t))
        directed = P["det_margin"] != 0
        point_edges.append(int(directed.sum()))
        unresolved.append(int((P["unresolved"] & directed).sum()))
        cred_i.append(int((P["credible_i_gt_j"] | P["credible_j_gt_i"]).sum()))
        if not qrels:
            continue
        qid = str(qids[q])
        rels = qrels.get(qid, {})
        dids = list(doc_ids[q])
        rel = np.array([float(rels[d]) if d in rels else np.nan for d in dids], dtype=np.float64)
        rel_i, rel_j = rel[P["i"]], rel[P["j"]]
        ok, correct = judged_correct(rel_i, rel_j, P["det_margin"])
        n_judged += int(ok.sum())
        if not ok.any():
            continue
        # confidence that the *point-estimate direction* is right
        # stability: distance of p_hat from 0.5, oriented to det sign
        phat = P["p_hat"]
        # p of det-asserted direction
        p_assert = np.where(P["det_margin"] > 0, phat, 1.0 - phat)
        j_correct.append(correct[ok].astype(np.int32))
        j_conf_stab.append(np.abs(phat[ok] - 0.5))
        j_conf_margin.append(np.abs(P["det_margin"][ok]))
        j_conf_ent.append(np.full(int(ok.sum()), -h_slate[-1]))
        j_conf_pairent.append(-P["pair_entropy"][ok])
        j_phat_asserted.append(p_assert[ok])
    n_point = int(np.sum(point_edges))
    n_unr = int(np.sum(unresolved))
    out = {
        "n_queries": n,
        "k": k,
        "m": m_use,
        "n_point_estimate_edges": n_point,
        "n_unresolved_among_point": n_unr,
        "unresolved_frac": (n_unr / n_point) if n_point else float("nan"),
        "mean_credible_edges": float(np.mean(cred_i)) if cred_i else float("nan"),
        "mean_point_edges": float(np.mean(point_edges)) if point_edges else float("nan"),
        "mean_slate_entropy": float(np.mean(h_slate)) if h_slate else float("nan"),
        "n_judged_unequal_pairs": n_judged,
    }
    if j_correct:
        y = np.concatenate(j_correct)
        stab = np.concatenate(j_conf_stab)
        marg = np.concatenate(j_conf_margin)
        ent = np.concatenate(j_conf_ent)
        pent = np.concatenate(j_conf_pairent)
        p_as = np.concatenate(j_phat_asserted)
        out["judged"] = {
            "n": int(y.size),
            "point_estimate_acc": float(y.mean()),
            "brier_p_asserted": brier(y, p_as),
            "stability": {
                "auroc": auroc(y, stab),
                "auprc": auprc(y, stab),
                "risk_coverage": risk_coverage(y, stab),
            },
            "det_margin": {
                "auroc": auroc(y, marg),
                "auprc": auprc(y, marg),
                "risk_coverage": risk_coverage(y, marg),
            },
            "slate_entropy": {
                "auroc": auroc(y, ent),
                "auprc": auprc(y, ent),
                "risk_coverage": risk_coverage(y, ent),
            },
            "pair_entropy": {
                "auroc": auroc(y, pent),
                "auprc": auprc(y, pent),
                "risk_coverage": risk_coverage(y, pent),
            },
        }
        # operating point: Wilson-credible among judged
        # reconstruct unresolved on judged only
        cred_ok = []
        cred_y = []
        unr_y = []
        # slower rebuild — acceptable
        for q in range(n):
            P = expand_pairs(t_det[q], t_mc[q], tau_t, alpha=ALPHA, m_use=m_use)
            qid = str(qids[q])
            rels = qrels.get(qid, {}) if qrels else {}
            dids = list(doc_ids[q])
            rel = np.array([float(rels[d]) if d in rels else np.nan for d in dids], dtype=np.float64)
            rel_i, rel_j = rel[P["i"]], rel[P["j"]]
            ok, correct = judged_correct(rel_i, rel_j, P["det_margin"])
            cred = (P["credible_i_gt_j"] | P["credible_j_gt_i"]) & ok
            unr = P["unresolved"] & ok
            if cred.any():
                cred_ok.append(correct[cred])
            if unr.any():
                unr_y.append(correct[unr])
        if cred_ok:
            cy = np.concatenate(cred_ok)
            out["wilson_op"] = {
                "n_credible_judged": int(cy.size),
                "risk_credible": float(1.0 - cy.mean()),
                "coverage_of_judged": float(cy.size / y.size),
            }
        else:
            out["wilson_op"] = {"n_credible_judged": 0, "risk_credible": float("nan"), "coverage_of_judged": 0.0}
        if unr_y:
            uy = np.concatenate(unr_y)
            out["wilson_op"]["n_unresolved_judged"] = int(uy.size)
            out["wilson_op"]["risk_unresolved"] = float(1.0 - uy.mean())
        else:
            out["wilson_op"]["n_unresolved_judged"] = 0
            out["wilson_op"]["risk_unresolved"] = float("nan")
    return out


def _verdict(h0: dict, analyses: list[dict]) -> str:
    if not h0.get("pass_nonzero_dropout"):
        return "KILL"
    if not h0.get("pass_score_moves") or float(h0.get("median_std", 0)) < H0_MIN_MEDIAN_STD:
        return "KILL"
    judged = [a.get("judged") for a in analyses if a.get("judged")]
    if not judged:
        fracs = [a.get("unresolved_frac", float("nan")) for a in analyses]
        if any(np.isfinite(f) and f >= UNRESOLVED_MIN for f in fracs):
            return "MARGINAL"
        return "KILL"
    j = judged[-1]
    stab = j["stability"]["auroc"]
    marg = j["det_margin"]["auroc"]
    pent = (j.get("pair_entropy") or {}).get("auroc", float("nan"))
    best_point = max(x for x in (marg, pent) if np.isfinite(x)) if np.isfinite(marg) or np.isfinite(pent) else float("nan")
    delta = (stab - best_point) if (np.isfinite(stab) and np.isfinite(best_point)) else float("nan")
    unr = analyses[-1].get("unresolved_frac", float("nan"))
    # H2 requires stability to beat point-estimate margin/pair-entropy, not merely
    # that Wilson-unresolved pairs are worse (that can be a margin effect).
    if np.isfinite(delta) and delta >= AUROC_DELTA_MIN and np.isfinite(unr) and unr >= UNRESOLVED_MIN:
        return "GO"
    if np.isfinite(unr) and unr >= UNRESOLVED_MIN:
        return "KILL"
    return "KILL"


def run_audit(cfg: R11Config) -> dict:
    cfg.ensure_dirs()
    v12 = as_v12(cfg)
    tau_t, tau_s = load_taus(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = StochasticTeacher(v12)
    print(json.dumps({"dropout": teacher.inventory}, default=str), flush=True)

    # H0 on first confirm query at theta0
    student0, _, _ = _load_student_at_ckpt(v12, None)
    qids_c, qtexts_c = load_partition(v12, "hypothesis_confirm")
    rng = np.random.default_rng(cfg.seed + 11000)
    pick = int(rng.integers(0, len(qids_c)))
    _, _, rows = retrieve_rows(student0, index, [qtexts_c[pick]], cfg.k)
    dtexts = corpus.gather(rows)
    h0_pairs = [(qtexts_c[pick], d) for d in dtexts[0]]
    h0 = h0_probe(teacher, h0_pairs, m=min(cfg.m, 8), seed=cfg.seed)
    print(json.dumps({"H0": {k: v for k, v in h0.items() if k != "dropout"}}, indent=2), flush=True)
    if not h0["pass_nonzero_dropout"] or not h0["pass_score_moves"]:
        summary = {
            "stage": "R11 CP-OPD Stage A",
            "no_method": True,
            "poc_verdict": "KILL",
            "H0": h0,
            "reason": "Teacher dropout is zero or MC scores do not move. Do not add dropout.",
            "next": "kill CP-OPD under MC-dropout; need a real teacher posterior",
        }
        path = cfg.reports_dir / "r11_cp_diagnostic_summary.json"
        path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
        print(json.dumps(_jsonable({"poc_verdict": "KILL", "H0": h0}), indent=2), flush=True)
        return summary

    n_conf = min(cfg.n_queries, len(qids_c))
    sel = rng.choice(len(qids_c), size=n_conf, replace=False)
    conf_qids = [qids_c[i] for i in sel]
    conf_texts = [qtexts_c[i] for i in sel]
    trec_qids, trec_texts, trec_qrels = load_trec_queries(v12)

    analyses = []
    for step in cfg.ckpts():
        ckpt = ckpt_path(v12, step)
        student, _, loaded = _load_student_at_ckpt(v12, ckpt)
        assert int(loaded) == step or (step == 0 and int(loaded) == 0)
        print(f"[r11] collect confirm ckpt={step} n={len(conf_qids)}", flush=True)
        blob_c = collect_pool(
            cfg, v12, student, index, corpus, teacher,
            conf_qids, conf_texts, tag="confirm", step=step,
        )
        save_pool(cfg.runs_dir / f"confirm_step{step:06d}.npz", blob_c)
        a_c = _analyze_blob(blob_c, tau_t, qrels=None, m_use=cfg.m)
        a_c["pool"] = "hypothesis_confirm"
        a_c["ckpt_step"] = step
        print(f"[r11] collect trecdl ckpt={step} n={len(trec_qids)}", flush=True)
        blob_t = collect_pool(
            cfg, v12, student, index, corpus, teacher,
            trec_qids, trec_texts, tag="trecdl", step=step,
        )
        save_pool(cfg.runs_dir / f"trecdl_step{step:06d}.npz", blob_t)
        a_t = _analyze_blob(blob_t, tau_t, qrels=trec_qrels, m_use=cfg.m)
        a_t["pool"] = "trecdl"
        a_t["ckpt_step"] = step
        # M=2,4 from prefix of saved draws
        m_sweep = {}
        for mm in (2, 4, cfg.m):
            if mm > cfg.m:
                continue
            m_sweep[str(mm)] = _analyze_blob(blob_t, tau_t, qrels=trec_qrels, m_use=mm).get("judged")
        a_t["m_sweep_judged"] = m_sweep
        analyses.extend([a_c, a_t])

    verdict = _verdict(h0, analyses)
    summary = {
        "stage": "R11 CP-OPD Stage A",
        "no_method": True,
        "not_claimed": [
            "first uncertainty-aware KD",
            "first uncertainty-aware OPD",
            "first pairwise retrieval KD",
            "first teacher-confidence filtering",
            "true epistemic uncertainty (MC-dropout is an approximation)",
        ],
        "object": (
            "p_ij = share of MC teacher passes with T(q,di)>T(q,dj); "
            "Wilson CI; unresolved iff 0.5 in CI. Independent dropout masks "
            "per (q,d), not a shared slate-wide weight sample."
        ),
        "k": cfg.k,
        "m": cfg.m,
        "alpha": ALPHA,
        "n_confirm": n_conf,
        "H0": {k: v for k, v in h0.items() if k != "dropout"},
        "dropout": teacher.inventory,
        "analyses": analyses,
        "thresholds": {
            "h0_min_median_std": H0_MIN_MEDIAN_STD,
            "unresolved_min": UNRESOLVED_MIN,
            "auroc_delta_min": AUROC_DELTA_MIN,
        },
        "poc_verdict": verdict,
        "next": {
            "GO": "train five-arm POC (RKL / pairwise / entropy / weighted / CP-OPD); FLOP-match",
            "MARGINAL": "stability exists but does not clearly beat margin; inspect before training",
            "KILL": "do not train CP-OPD; MC preference stability does not identify reliability",
        }[verdict],
        "git_commit": cfg.git_commit,
        "tau_t": tau_t,
        "tau_s": tau_s,
        "teacher_forwards": teacher.n_scored,
    }
    path = cfg.reports_dir / "r11_cp_diagnostic_summary.json"
    path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    print(json.dumps(_jsonable({
        "poc_verdict": verdict,
        "H0_median_std": h0.get("median_std"),
        "analyses": [
            {
                "pool": a.get("pool"),
                "ckpt": a.get("ckpt_step"),
                "unresolved_frac": a.get("unresolved_frac"),
                "judged_n": (a.get("judged") or {}).get("n"),
                "stab_auroc": ((a.get("judged") or {}).get("stability") or {}).get("auroc"),
                "margin_auroc": ((a.get("judged") or {}).get("det_margin") or {}).get("auroc"),
            }
            for a in analyses
        ],
    }), indent=2), flush=True)
    print(f"[r11] wrote {path}", flush=True)
    return summary
