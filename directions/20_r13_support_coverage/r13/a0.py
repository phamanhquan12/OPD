"""R13-A0: support-opportunity diagnostic. No student training.

Scores the current BGE-base Top-M with MiniLM-L6 (oracle teacher, B_T=M here)
so we can ask whether a student-only selector can recover teacher-score coverage
under a later budget B_T=K. Does not implement SC-OPD training.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from opera.r12.a1_config import A1Config, PROTOCOL_CLAIM, STUDENTS, TEACHERS, Taus
from opera.r12.exposure import nested_stages
from opera.r12.v12wrap import v12_cfg
from opera.r13.config import (
    COV_GAP_MIN,
    ETA_MIN,
    I32_MEAN_MIN,
    METHOD_LONG,
    METHOD_NAME,
    N_BINS,
    OUT_MASS_MEDIAN_MIN,
    RANDOM_DOMINANCE,
    R13Config,
    STUDENT_KEY,
    TEACHER_KEY,
)
from opera.r13.metrics import (
    eta,
    mass_outside_top,
    pair_inversion_rate,
    sigir_diversity,
    softmax,
    spearman,
    summarize,
    teacher_given_student_bins,
    teacher_recall,
)
from opera.r13.select import (
    qrng,
    random_indices,
    rank_band_indices,
    score_coverage_indices,
    teacher_stratified_indices,
    topk_indices,
)
from opera.v12.data import load_corpus_texts, load_eval_qrels, load_partition
from opera.v12.index import index_paths, load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.trecdl import ensure_trecdl

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year  # noqa: E402

ARMS = ("top32", "random32", "rank32", "sc", "oracle")
RETRIEVE_BS = 16
SAVE_EVERY = 64


def json_clean(o):
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [json_clean(v) for v in o]
    if isinstance(o, tuple):
        return [json_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not math.isfinite(v) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return json_clean(o.tolist())
    return o


def load_taus(cfg: R13Config) -> Taus:
    reports = Path(cfg.r12_root) / "reports"
    tt = json.loads((reports / "r12_a1_tau_t.json").read_text(encoding="utf-8"))
    ts = json.loads((reports / "r12_a1_tau_s.json").read_text(encoding="utf-8"))
    tau_t = tt["tau_t"][TEACHER_KEY]
    tau_s = ts["tau_s"][STUDENT_KEY]
    if tau_t is None or tau_s is None:
        raise SystemExit(f"missing tau for {STUDENT_KEY}/{TEACHER_KEY}")
    taus = Taus(tau_s=float(tau_s), tau_t=float(tau_t))
    if taus.tau_s >= taus.tau_t:
        raise SystemExit(
            f"tau JSON misread: tau_s={taus.tau_s} >= tau_t={taus.tau_t}"
        )
    return taus


def v12_for_a0(cfg: R13Config):
    a1 = A1Config(
        v12_root=cfg.v12_root,
        r12_root=cfg.r12_root,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        seed=cfg.seed,
        k=cfg.m,
        smoke=cfg.smoke,
    )
    return v12_cfg(
        a1,
        STUDENTS[STUDENT_KEY],
        TEACHERS[TEACHER_KEY],
        method_tag="r13_a0",
    )


def a0_train_queries(v12, cfg: R13Config) -> tuple[list[str], list[str]]:
    qids, qtexts = load_partition(v12, "final_train")
    if cfg.smoke:
        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(len(qids))[: cfg.n_queries]
        return [qids[int(i)] for i in order], [qtexts[int(i)] for i in order]
    plans = nested_stages(qids, qtexts, cfg.seed)
    ids, txts = [], []
    for p in plans:
        ids.extend(p.qids_low)
        txts.extend(p.qtexts_low)
    if len(ids) != cfg.n_queries:
        ids, txts = ids[: cfg.n_queries], txts[: cfg.n_queries]
    return ids, txts


def trec_queries(v12) -> tuple[list[str], list[str], dict[str, set[str]]]:
    ensure_trecdl(str(v12.trecdl_dir))
    qids, qtexts = [], []
    gold: dict[str, set[str]] = {}
    for year in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), year)
        qids.extend(yq)
        qtexts.extend(yt)
        for q, grades in yr.items():
            gold[q] = {d for d, g in grades.items() if int(g) > 0}
    return qids, qtexts, gold


def _save_pools(path: Path, qids, qtexts, scores, teacher, rows) -> None:
    np.savez_compressed(
        path,
        qids=np.array(qids),
        qtexts=np.array(qtexts),
        scores=np.asarray(scores, dtype=np.float32),
        teacher=np.asarray(teacher, dtype=np.float32),
        rows=np.asarray(rows, dtype=np.int64),
    )


def _load_pools(path: Path):
    z = np.load(path, allow_pickle=True)
    return (
        [str(x) for x in z["qids"].tolist()],
        [str(x) for x in z["qtexts"].tolist()],
        z["scores"].astype(np.float32),
        z["teacher"].astype(np.float32),
        z["rows"].astype(np.int64),
    )


def collect_pools(cfg: R13Config, v12, student, index, corpus, teacher,
                  qids: list[str], qtexts: list[str], ckpt: Path,
                  drive_copy: Path | None = None):
    start = 0
    scores_l, t_l, rows_l = [], [], []
    have_ids, have_txt = [], []
    if not ckpt.exists() and drive_copy is not None and drive_copy.exists():
        print(f"[r13-a0] restore checkpoint from {drive_copy}", flush=True)
        shutil.copy2(drive_copy, ckpt)
    if ckpt.exists():
        have_ids, have_txt, s0, t0, r0 = _load_pools(ckpt)
        if have_ids[: min(len(have_ids), len(qids))] == qids[: len(have_ids)]:
            start = len(have_ids)
            scores_l.append(s0)
            t_l.append(t0)
            rows_l.append(r0)
            print(f"[r13-a0] resume {ckpt.name} n={start}", flush=True)
        else:
            print(f"[r13-a0] ignore stale checkpoint {ckpt.name}", flush=True)
            have_ids, have_txt = [], []
    t0 = time.time()
    m = cfg.m

    def flush():
        _save_pools(
            ckpt, have_ids, have_txt,
            np.concatenate(scores_l, 0),
            np.concatenate(t_l, 0),
            np.concatenate(rows_l, 0),
        )
        if drive_copy is not None:
            drive_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, drive_copy)

    for s in range(start, len(qids), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qids))
        q = student.encode_queries_eval(qtexts[s:e])
        sc, rows = index.search(q, m)
        doc_ids = [[index.ids[int(j)] for j in r] for r in rows]
        texts = corpus.gather(rows)
        t = teacher.score_slates(qids[s:e], qtexts[s:e], doc_ids, texts)
        scores_l.append(np.asarray(sc, dtype=np.float32))
        t_l.append(np.asarray(t, dtype=np.float32))
        rows_l.append(np.asarray(rows, dtype=np.int64))
        have_ids.extend(qids[s:e])
        have_txt.extend(qtexts[s:e])
        if e % SAVE_EVERY == 0:
            flush()
        dt = time.time() - t0
        print(
            f"[r13-a0] collect {e}/{len(qids)}  teacher_new={teacher.n_scored}  "
            f"{dt/60:.1f} min",
            flush=True,
        )
    if start < len(qids):
        flush()
    return (
        have_ids,
        have_txt,
        np.concatenate(scores_l, 0),
        np.concatenate(t_l, 0),
        np.concatenate(rows_l, 0),
    )


def select_all(qid: str, s_row: np.ndarray, t_row: np.ndarray, cfg: R13Config) -> dict[str, np.ndarray]:
    rng = qrng(cfg.seed, qid)
    m, k, h = cfg.m, cfg.k, cfg.h
    return {
        "top32": topk_indices(m, k),
        "random32": random_indices(m, k, rng),
        "rank32": rank_band_indices(m, k, rng),
        "sc": score_coverage_indices(s_row, k, h),
        "oracle": teacher_stratified_indices(t_row, k),
    }


def qrel_for_query(gold: set[str], rows: np.ndarray, ids: list[str], cut: int, m: int) -> dict:
    ranks = []
    missed_head = []
    in_tail = []
    for d in gold:
        r = None
        for i, row in enumerate(rows[:m]):
            if ids[int(row)] == d:
                r = i
                break
        ranks.append(r)
        if r is None or r >= cut:
            missed_head.append(d)
            in_tail.append(r is not None)
    p_tail = float(np.mean(in_tail)) if in_tail else float("nan")
    return {
        "n_rel": len(gold),
        "n_rel_in_pool": sum(r is not None for r in ranks),
        "n_rel_in_head": sum(r is not None and r < cut for r in ranks),
        "p_tail_given_miss_head": p_tail,
        "ranks": ranks,
    }


def rplus_selected(gold: set[str], rows: np.ndarray, ids: list[str], idx: np.ndarray, m: int) -> float:
    in_pool = []
    for i, row in enumerate(rows[:m]):
        if ids[int(row)] in gold:
            in_pool.append(i)
    if not in_pool:
        return float("nan")
    chosen = set(int(j) for j in idx)
    return sum(i in chosen for i in in_pool) / len(in_pool)


def analyze_split(name: str, qids, scores, teacher, rows, ids, cfg: R13Config,
                  tau_t: float, gold: dict[str, set[str]] | None) -> dict:
    n, m = scores.shape
    cut = min(cfg.k, m)
    mout, i32, i10 = [], [], []
    argmax_out, top8_not_subset = [], []
    rec8, rec_k = [], []
    rho, srange = [], []
    bins = []
    div = {arm: {"coverage": [], "H_bin": [], "sigma": []} for arm in ARMS}
    rplus = {arm: [] for arm in ARMS}
    p_tail = []
    for i, qid in enumerate(qids):
        s_row = scores[i]
        t_row = teacher[i]
        p = softmax(t_row, tau_t)
        mout.append(mass_outside_top(p, cut))
        i32.append(pair_inversion_rate(t_row, cut))
        i10.append(pair_inversion_rate(t_row, min(10, cut)))
        tmax = int(np.argmax(t_row))
        argmax_out.append(1.0 if tmax >= cut else 0.0)
        top_t8 = set(np.argsort(-t_row)[: min(8, m)].tolist())
        top8_not_subset.append(1.0 if not top_t8.issubset(set(range(cut))) else 0.0)
        rec8.append(teacher_recall(t_row, cut, 8))
        rec_k.append(teacher_recall(t_row, cut, cut))
        rho.append(spearman(s_row, t_row))
        srange.append(float(s_row[0] - s_row[-1]))
        bins.append(teacher_given_student_bins(s_row, t_row, N_BINS))
        sel = select_all(qid, s_row, t_row, cfg)
        for arm, idx in sel.items():
            d = sigir_diversity(t_row, idx)
            div[arm]["coverage"].append(d["coverage"])
            div[arm]["H_bin"].append(d["H_bin"])
            div[arm]["sigma"].append(d["sigma"])
        if gold is not None and qid in gold and gold[qid]:
            qr = qrel_for_query(gold[qid], rows[i], ids, cut, m)
            if np.isfinite(qr["p_tail_given_miss_head"]):
                p_tail.append(qr["p_tail_given_miss_head"])
            for arm, idx in sel.items():
                rp = rplus_selected(gold[qid], rows[i], ids, idx, m)
                if np.isfinite(rp):
                    rplus[arm].append(rp)
    div_sum = {
        arm: {k: summarize(np.array(v, dtype=np.float64)) for k, v in mets.items()}
        for arm, mets in div.items()
    }
    cov_sc = div_sum["sc"]["coverage"]["mean"]
    cov_top = div_sum["top32"]["coverage"]["mean"]
    cov_ora = div_sum["oracle"]["coverage"]["mean"]
    cov_rand = div_sum["random32"]["coverage"]["mean"]
    eta_map = {}
    for metric in ("coverage", "H_bin", "sigma"):
        eta_map[metric] = eta(
            div_sum["sc"][metric]["mean"],
            div_sum["top32"][metric]["mean"],
            div_sum["oracle"][metric]["mean"],
        )
    bin_mat = np.array(bins, dtype=np.float64)
    return {
        "split": name,
        "n_queries": n,
        "m": m,
        "k": cfg.k,
        "h": cfg.h,
        "cut": cut,
        "M_out32": summarize(np.array(mout)),
        "I_32": summarize(np.array(i32)),
        "I_10": summarize(np.array(i10)),
        "P_argmax_T_outside_head": float(np.mean(argmax_out)),
        "P_Top8_T_not_subset_head": float(np.mean(top8_not_subset)),
        "TeacherRecall@8": summarize(np.array(rec8)),
        "TeacherRecall@K": summarize(np.array(rec_k)),
        "spearman_s_t": summarize(np.array(rho)),
        "student_score_range": summarize(np.array(srange)),
        "frac_degenerate_student_range": float(np.mean(np.array(srange) < 1e-4)),
        "E_t_given_student_bin": [float(x) for x in np.nanmean(bin_mat, axis=0)],
        "diversity": div_sum,
        "eta": eta_map,
        "coverage_means": {
            "top32": cov_top,
            "random32": cov_rand,
            "rank32": div_sum["rank32"]["coverage"]["mean"],
            "sc": cov_sc,
            "oracle": cov_ora,
        },
        "qrel": {
            "n_queries_with_miss_head": len(p_tail),
            "P_dplus_in_33_256_given_miss_Top32": summarize(np.array(p_tail)) if p_tail else None,
            "Rplus_selected": {arm: summarize(np.array(v)) if v else None for arm, v in rplus.items()},
        } if gold is not None else None,
    }


def decide(train: dict) -> dict:
    mout = train["M_out32"]["p50"]
    i32 = train["I_32"]["mean"]
    cov = train["coverage_means"]
    gap = cov["sc"] - cov["top32"]
    rand_lead = cov["random32"] - cov["sc"]
    eta_c = train["eta"]["coverage"]
    opportunity = (mout >= OUT_MASS_MEDIAN_MIN) or (i32 >= I32_MEAN_MIN)
    sc_clear = gap >= COV_GAP_MIN
    sc_vs_random = cov["sc"] >= cov["random32"] - 0.02
    recovers = np.isfinite(eta_c) and eta_c >= ETA_MIN
    random_dominates = rand_lead > RANDOM_DOMINANCE
    reasons = {
        "opportunity": opportunity,
        "median_M_out32": mout,
        "mean_I_32": i32,
        "coverage_SC_minus_Top32": gap,
        "coverage_Random_minus_SC": rand_lead,
        "eta_coverage": eta_c,
        "sc_clearly_beats_top32": sc_clear,
        "sc_beats_or_ties_random": sc_vs_random,
        "recovers_oracle_gap": recovers,
        "random_dominates_SC": random_dominates,
        "thresholds": {
            "OUT_MASS_MEDIAN_MIN": OUT_MASS_MEDIAN_MIN,
            "I32_MEAN_MIN": I32_MEAN_MIN,
            "COV_GAP_MIN": COV_GAP_MIN,
            "ETA_MIN": ETA_MIN,
            "RANDOM_DOMINANCE": RANDOM_DOMINANCE,
        },
    }
    if not opportunity or gap < 0.05:
        label = "KILL_R13_A0"
        why = "no teacher mass/inversions outside Top-K, or SC≈Top-K on coverage"
    elif random_dominates and not recovers:
        label = "PARK_R13_RANDOM"
        why = "support expansion helps, but random coverage dominates SC; do not defend the selector"
    elif opportunity and sc_clear and (sc_vs_random or recovers):
        label = "GO_R13_A0"
        why = "opportunity + SC coverage + (beats random or recovers oracle gap)"
    else:
        label = "PARK_R13_A0"
        why = "opportunity exists but SC coverage/efficiency bar is only partial"
    return {"decision": label, "why": why, **reasons}


def run_a0(cfg: R13Config) -> dict:
    cfg.ensure_dirs()
    v12 = v12_for_a0(cfg)
    v12.ensure_dirs()
    taus = load_taus(cfg)
    print(
        f"[r13-a0] {METHOD_NAME} diagnostic  student={STUDENTS[STUDENT_KEY]}  "
        f"teacher={TEACHERS[TEACHER_KEY]}  M={cfg.m} K={cfg.k} h={cfg.h}  "
        f"tau_s={taus.tau_s:.6f} tau_t={taus.tau_t:.6f}  smoke={cfg.smoke}",
        flush=True,
    )
    emb_path, _ = index_paths(v12)
    if not emb_path.exists():
        raise SystemExit(f"missing BGE-base index {emb_path}")
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=False)
    cache_stats = {}
    train_stats = None
    trec_stats = None
    try:
        qids, qtexts = a0_train_queries(v12, cfg)
        (cfg.reports / "r13_a0_queries.json").write_text(
            json.dumps({"n": len(qids), "qids": qids, "source": "final_train nested 2k low" if not cfg.smoke else "smoke"}, indent=2),
            encoding="utf-8",
        )
        local_dir = Path(cfg.v12_root) / "r13_ckpt"
        local_dir.mkdir(parents=True, exist_ok=True)
        train_ckpt = local_dir / "r13_a0_train_pools.npz"
        tq, tt, tscores, tteach, trows = collect_pools(
            cfg, v12, student, index, corpus, teacher, qids, qtexts, train_ckpt,
            drive_copy=cfg.reports / "r13_a0_train_pools.npz",
        )
        train_gold = {q: set(v) for q, v in load_eval_qrels(v12).items()}
        train_stats = analyze_split(
            "msmarco_train_2k", tq, tscores, tteach, trows, index.ids, cfg, taus.tau_t, train_gold,
        )
        if not cfg.smoke:
            tqids, tqtexts, tgold = trec_queries(v12)
            trec_ckpt = Path(cfg.v12_root) / "r13_ckpt" / "r13_a0_trec_pools.npz"
            rq, rtxt, rs, rt, rr = collect_pools(
                cfg, v12, student, index, corpus, teacher, tqids, tqtexts, trec_ckpt,
                drive_copy=cfg.reports / "r13_a0_trec_pools.npz",
            )
            trec_stats = analyze_split(
                "trec_dl_19_20", rq, rs, rt, rr, index.ids, cfg, taus.tau_t, tgold,
            )
        cache_stats = teacher.cache.stats() if hasattr(teacher, "cache") else {}
    finally:
        teacher.close()

    gate = decide(train_stats)
    if cfg.smoke:
        gate["decision"] = "SMOKE_" + gate["decision"]
        gate["why"] = "smoke; not a freeze. " + gate["why"]
    out = {
        "stage": "R13-A0",
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "not_a_method_yet": True,
        "no_training": True,
        "protocol_claim": PROTOCOL_CLAIM,
        "student": STUDENTS[STUDENT_KEY],
        "teacher": TEACHERS[TEACHER_KEY],
        "tau_s": taus.tau_s,
        "tau_t": taus.tau_t,
        "M": cfg.m,
        "K": cfg.k,
        "h": cfg.h,
        "smoke": cfg.smoke,
        "teacher_cache": cache_stats,
        "sigir_diversity": (
            "Coverage = max(t̃)-min(t̃) on pool min-max teacher scores; "
            "H_bin = 8-bin Shannon nats; σ of t̃. Same quantities as "
            "Beyond Hard Negatives (SIGIR 2026 short)."
        ),
        "novelty_boundary": (
            "Oracle teacher-stratified costs M teacher calls. SC/rank/random/top "
            "use only student-observable ranks/scores. Do not claim stratified KD, "
            "OPD-for-retrieval, or hard-negative mining."
        ),
        "train": train_stats,
        "trec": trec_stats,
        "gate": gate,
    }
    path = cfg.reports / "r13_a0_summary.json"
    path.write_text(json.dumps(json_clean(out), indent=2), encoding="utf-8")
    print(json.dumps(json_clean({
        "gate": gate, "coverage_means": train_stats["coverage_means"],
        "M_out32": train_stats["M_out32"], "I_32": train_stats["I_32"],
        "eta": train_stats["eta"],
    }), indent=2), flush=True)
    print(f"[r13-a0] wrote {path}  decision={gate['decision']}", flush=True)
    return out
