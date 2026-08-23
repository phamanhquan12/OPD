"""R16-A0: direct query-embedding reverse-KL oracle. No encoder training. No AQR."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from opera.r12.a1_config import A1Config, PROTOCOL_CLAIM, STUDENTS, TEACHERS
from opera.r12.metrics_a1 import binary_ndcg, recall_binary
from opera.r12.train_a1 import load_taus
from opera.r12.v12wrap import v12_cfg
from opera.r13.analyze_b1 import paired_bootstrap_ci
from opera.r13.eval_b1 import encode_queries
from opera.r13.metrics import json_clean
from opera.r13.train_b1 import ensure_local_teacher_cache, persist_local_teacher_cache
from opera.r15.a0 import encode_Z, score_rows
from opera.r15.config import r13_top32_student_path
from opera.r16.analyze import decide
from opera.r16.config import (
    A0_HYPOTHESIS,
    METHOD_LONG,
    METHOD_NAME,
    OPD_SEEDS,
    REFINE_OPT,
    STUDENT_KEY,
    TEACHER_KEY,
    R16Config,
    log_steps,
)
from opera.r16.refine import promotions, refine_z
from opera.v12.data import load_corpus_texts, load_msmarco_dev
from opera.v12.evaluate import torch_from
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.trecdl import ensure_trecdl

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year, ndcg10_manual  # noqa: E402

RETRIEVE_BS = 64


def _pulse(msg: str) -> None:
    p = Path(os.environ.get("V12_ROOT", "/tmp")) / "r16_heartbeat.txt"
    try:
        p.write_text(f"{time.strftime('%H:%M:%S')} {msg}\n", encoding="utf-8")
    except OSError:
        pass


def v12_for(cfg: R16Config):
    a1 = A1Config(
        v12_root=cfg.v12_root,
        r12_root=cfg.r12_root,
        device=cfg.device,
        index_device=cfg.index_device,
        encode_batch=cfg.encode_batch,
        teacher_batch=cfg.teacher_batch,
        seed=cfg.seed,
        k=cfg.k,
        smoke=cfg.smoke,
    )
    return v12_cfg(a1, STUDENTS[STUDENT_KEY], TEACHERS[TEACHER_KEY], method_tag="r16_a0")


def marco_diag(v12, cfg: R16Config):
    qids, qtexts, gold = load_msmarco_dev(v12)
    rng = np.random.default_rng(cfg.seed)
    n = min(int(cfg.n_marco), len(qids))
    order = rng.permutation(len(qids))[:n]
    ids = [qids[int(i)] for i in order]
    txts = [qtexts[int(i)] for i in order]
    gmap = {q: set(gold[q]) for q in ids}
    return ids, txts, gmap


def trec_all(v12):
    ensure_trecdl(str(v12.trecdl_dir))
    qids, qtexts, qrels = [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), y)
        qids += yq
        qtexts += yt
        qrels.update(yr)
    return qids, qtexts, qrels


def search_Z(index, Z: np.ndarray, k: int, device) -> np.ndarray:
    ids = np.empty((len(Z), k), dtype=np.int64)
    for s in range(0, len(Z), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(Z))
        q = torch_from(Z[s:e], device)
        _, ii = index.search(q, k)
        ids[s:e] = ii
        if e % 256 == 0 or e == len(Z):
            _pulse(f"search {e}/{len(Z)} k={k}")
            print(f"[r16-a0] search {e}/{len(Z)} k={k}", flush=True)
    return ids


def ndcg_marco(rows: np.ndarray, qids: list[str], gold_rows: dict[str, set[int]], k: int = 10) -> np.ndarray:
    out = np.empty(len(qids), dtype=np.float64)
    for i, q in enumerate(qids):
        out[i] = binary_ndcg(rows[i].tolist(), gold_rows[q], k)
    return out


def ndcg_trec(rows: np.ndarray, qids: list[str], qrels: dict, index_ids: list[str]) -> np.ndarray:
    out = np.empty(len(qids), dtype=np.float64)
    for i, q in enumerate(qids):
        ranked = [qrels[q].get(index_ids[int(j)], 0) for j in rows[i]]
        out[i] = ndcg10_manual(ranked, list(qrels[q].values()))
    return out


def gold_row_sets(gold: dict[str, set[str]], index) -> dict[str, set[int]]:
    doc2row = {d: i for i, d in enumerate(index.ids)}
    return {q: {doc2row[d] for d in docs if d in doc2row} for q, docs in gold.items()}


def rerank_ndcg(c0: np.ndarray, teacher: np.ndarray, qids: list[str],
                gold_rows: dict[str, set[int]]) -> np.ndarray:
    """Teacher permutation of the frozen Top-32. No extra docs."""
    out = np.empty(len(qids), dtype=np.float64)
    for i, q in enumerate(qids):
        order = np.argsort(-teacher[i])
        ranked = c0[i, order].tolist()
        out[i] = binary_ndcg(ranked, gold_rows[q], 10)
    return out


def rerank_ndcg_trec(c0: np.ndarray, teacher: np.ndarray, qids: list[str],
                     qrels: dict, index_ids: list[str]) -> np.ndarray:
    out = np.empty(len(qids), dtype=np.float64)
    for i, q in enumerate(qids):
        order = np.argsort(-np.asarray(teacher[i]))
        ranked = [qrels[q].get(index_ids[int(c0[i, j])], 0) for j in order]
        out[i] = ndcg10_manual(ranked, list(qrels[q].values()))
    return out


def support_hit(c0: np.ndarray, qids: list[str], gold_rows: dict[str, set[int]]) -> float:
    hits = []
    for i, q in enumerate(qids):
        g = gold_rows[q]
        hits.append(1.0 if g and any(int(r) in g for r in c0[i]) else 0.0)
    return float(np.mean(hits)) if hits else float("nan")


def run_split(name: str, cfg, student, index, corpus, teacher, taus,
              qids, qtexts, gold_rows, trec_qrels, device) -> dict:
    tau_s, tau_t = taus.tau_s, taus.tau_t
    print(f"[r16-a0] {name} n={len(qids)} encode+retrieve", flush=True)
    _pulse(f"{name} retrieve n={len(qids)}")
    z0 = encode_Z(student, qtexts)
    rows0 = search_Z(index, z0, cfg.eval_k, device)
    c0 = rows0[:, : cfg.k]
    t_c0 = score_rows(teacher, index, corpus, qids, qtexts, c0, f"{name}-C0")
    v = index.doc_emb(c0)
    n_pf = min(16, len(z0))
    _, pf, _ = refine_z(
        z0[:n_pf], v[:n_pf], t_c0[:n_pf], tau_s, tau_t,
        steps=min(20, cfg.steps), lr=cfg.lr, device=device,
        log_every=min(20, cfg.steps),
    )
    drop_pf = pf[0]["kl_mean"] - pf[-1]["kl_mean"]
    print(
        f"[r16-a0] {name} optimizer preflight n={n_pf} "
        f"KL {pf[0]['kl_mean']:.4f}->{pf[-1]['kl_mean']:.4f} drop={drop_pf:.4f}",
        flush=True,
    )
    if drop_pf < 0.02:
        raise RuntimeError(
            f"optimizer preflight failed on {name}: KL drop {drop_pf:.4f}. "
            "Refusing to treat a non-minimizing z as a teacher-signal ceiling."
        )
    ckpt = log_steps(cfg.steps)
    print(f"[r16-a0] {name} refine opt={REFINE_OPT} steps={cfg.steps} lr={cfg.lr} ckpt={ckpt}", flush=True)
    z_star, hist, snaps = refine_z(
        z0, v, t_c0, tau_s, tau_t,
        steps=cfg.steps, lr=cfg.lr, device=device, log_every=ckpt[1] if len(ckpt) > 1 else cfg.steps,
    )
    nd_traj = []
    rows_star = None
    nd_star = None
    z_final = z_star
    for step in ckpt:
        zt = snaps[step]
        rows_t = rows0 if step == 0 else search_Z(index, zt, cfg.eval_k, device)
        if trec_qrels is None:
            nd = ndcg_marco(rows_t, qids, gold_rows)
        else:
            nd = ndcg_trec(rows_t, qids, trec_qrels, index.ids)
        h = next((x for x in hist if x["step"] == step), None)
        rec = {
            "step": int(step),
            "ndcg@10": float(nd.mean()),
            "kl_mean": None if h is None else h["kl_mean"],
            "cos_mean": None if h is None else h["cos_mean"],
        }
        nd_traj.append(rec)
        print(f"[r16-a0] {name} step={step} KL={rec['kl_mean']} nDCG={rec['ndcg@10']:.4f}", flush=True)
        if step == cfg.steps:
            rows_star = rows_t
            nd_star = nd
            z_final = zt

    nd0 = ndcg_marco(rows0, qids, gold_rows) if trec_qrels is None else ndcg_trec(rows0, qids, trec_qrels, index.ids)
    if trec_qrels is None:
        nd_rr = rerank_ndcg(c0, t_c0, qids, gold_rows)
        rec10 = float(np.mean([recall_binary(rows0[i].tolist(), gold_rows[qids[i]], 10) for i in range(len(qids))]))
        rec100 = float(np.mean([recall_binary(rows0[i].tolist(), gold_rows[qids[i]], min(100, cfg.eval_k)) for i in range(len(qids))]))
        rec10s = float(np.mean([recall_binary(rows_star[i].tolist(), gold_rows[qids[i]], 10) for i in range(len(qids))]))
        rec100s = float(np.mean([recall_binary(rows_star[i].tolist(), gold_rows[qids[i]], min(100, cfg.eval_k)) for i in range(len(qids))]))
        hit = support_hit(c0, qids, gold_rows)
    else:
        nd_rr = rerank_ndcg_trec(c0, t_c0, qids, trec_qrels, index.ids)
        rec10 = rec100 = rec10s = rec100s = hit = float("nan")

    prom = promotions(rows0, rows_star, (10, 100) if cfg.eval_k >= 100 else (10,))
    cos = np.einsum("id,id->i", z0, z_final)
    return {
        "n": len(qids),
        "qids": qids,
        "kl0": hist[0]["kl_mean"],
        "kl_star": hist[-1]["kl_mean"],
        "hist": hist,
        "traj": nd_traj,
        "ndcg_frozen": float(nd0.mean()),
        "ndcg_zstar": float(nd_star.mean()),
        "ndcg_rerank32": None if nd_rr is None else float(nd_rr.mean()),
        "ndcg_frozen_perq": [float(x) for x in nd0],
        "ndcg_zstar_perq": [float(x) for x in nd_star],
        "ndcg_rerank_perq": None if nd_rr is None else [float(x) for x in nd_rr],
        "cos_mean": float(cos.mean()),
        "cos_p10": float(np.quantile(cos, 0.10)),
        "support_gold_in_c0": hit,
        "recall@10_frozen": rec10,
        "recall@100_frozen": rec100,
        "recall@10_zstar": rec10s,
        "recall@100_zstar": rec100s,
        "promotions": prom,
        "z0": z0,
        "z_star": z_final,
        "rows0": rows0,
        "rows_star": rows_star,
    }


def opd_ndcg(cfg, v12, index, qids, qtexts, gold_rows, trec_qrels, device) -> dict:
    per_seed = []
    stacked = []
    for seed in OPD_SEEDS:
        path = r13_top32_student_path(cfg.r13_root, seed)
        if not path.is_dir():
            print(f"[r16-a0] missing OPD student {path}", flush=True)
            per_seed.append({"seed": seed, "present": False})
            continue
        print(f"[r16-a0] eval R13 Top32 z{seed}", flush=True)
        st = make_student(v12)
        st.load(path)
        z = encode_queries(st, qtexts, cfg.encode_batch)
        rows = search_Z(index, z, cfg.eval_k, device)
        if trec_qrels is None:
            nd = ndcg_marco(rows, qids, gold_rows)
        else:
            nd = ndcg_trec(rows, qids, trec_qrels, index.ids)
        rec = {"seed": seed, "present": True, "ndcg@10": float(nd.mean()),
               "ndcg_perq": [float(x) for x in nd]}
        per_seed.append(rec)
        stacked.append(nd)
        del st
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mean_perq = None
    if stacked:
        mean_perq = np.mean(np.stack(stacked, 0), axis=0)
    return {
        "per_seed": per_seed,
        "ndcg_mean": None if mean_perq is None else float(mean_perq.mean()),
        "ndcg_perq_mean": None if mean_perq is None else [float(x) for x in mean_perq],
    }


def pack_split(split: dict, opd: dict) -> dict:
    nd_f = np.asarray(split["ndcg_frozen_perq"], dtype=np.float64)
    nd_z = np.asarray(split["ndcg_zstar_perq"], dtype=np.float64)
    out = {
        "n": split["n"],
        "kl0": split["kl0"],
        "kl_star": split["kl_star"],
        "hist": split["hist"],
        "traj": split["traj"],
        "ndcg_frozen": split["ndcg_frozen"],
        "ndcg_zstar": split["ndcg_zstar"],
        "ndcg_rerank32": split["ndcg_rerank32"],
        "ndcg_opd": opd.get("ndcg_mean"),
        "delta_zstar_vs_frozen": float(nd_z.mean() - nd_f.mean()),
        "cos_mean": split["cos_mean"],
        "cos_p10": split["cos_p10"],
        "support_gold_in_c0": split["support_gold_in_c0"],
        "recall@10_frozen": split["recall@10_frozen"],
        "recall@100_frozen": split["recall@100_frozen"],
        "recall@10_zstar": split["recall@10_zstar"],
        "recall@100_zstar": split["recall@100_zstar"],
        "promotions": split["promotions"],
        "opd_seeds": opd.get("per_seed"),
        "boot_zstar_minus_frozen": paired_bootstrap_ci(nd_z.tolist(), nd_f.tolist()),
        "qids": split["qids"],
        "ndcg_frozen_perq": split["ndcg_frozen_perq"],
        "ndcg_zstar_perq": split["ndcg_zstar_perq"],
        "ndcg_rerank_perq": split["ndcg_rerank_perq"],
    }
    opd_perq = opd.get("ndcg_perq_mean")
    if opd_perq is not None:
        nd_o = np.asarray(opd_perq, dtype=np.float64)
        out["delta_zstar_vs_opd"] = float(nd_z.mean() - nd_o.mean())
        out["boot_zstar_minus_opd"] = paired_bootstrap_ci(nd_z.tolist(), nd_o.tolist())
        out["boot_opd_minus_frozen"] = paired_bootstrap_ci(nd_o.tolist(), nd_f.tolist())
    else:
        out["delta_zstar_vs_opd"] = None
        out["boot_zstar_minus_opd"] = None
    return out


def run_a0(cfg: R16Config) -> dict:
    cfg.ensure_dirs()
    ensure_local_teacher_cache(cfg.v12_root)
    v12 = v12_for(cfg)
    a1 = A1Config(v12_root=cfg.v12_root, r12_root=cfg.r12_root, device=cfg.device,
                  index_device=cfg.index_device, encode_batch=cfg.encode_batch,
                  teacher_batch=cfg.teacher_batch, seed=cfg.seed, k=cfg.k,
                  smoke=cfg.smoke)
    taus = load_taus(a1, STUDENT_KEY, TEACHER_KEY)
    print(
        f"[r16-a0] {METHOD_NAME} n_marco={cfg.n_marco} k={cfg.k} eval_k={cfg.eval_k} "
        f"opt={REFINE_OPT} steps={cfg.steps} lr={cfg.lr} tau_s={taus.tau_s:.4f} tau_t={taus.tau_t:.4f}",
        flush=True,
    )
    print(f"[r16-a0] {A0_HYPOTHESIS}", flush=True)
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12)
    t0_calls = int(teacher.n_scored)
    device = student.device

    mq, mt, mgold = marco_diag(v12, cfg)
    gold_rows = gold_row_sets(mgold, index)
    marco = run_split("marco", cfg, student, index, corpus, teacher, taus,
                      mq, mt, gold_rows, None, device)
    opd_m = opd_ndcg(cfg, v12, index, mq, mt, gold_rows, None, device)

    tq, tt, tqrels = trec_all(v12)
    if cfg.smoke:
        tq, tt = tq[:16], tt[:16]
        tqrels = {q: tqrels[q] for q in tq}
    dummy_gold = {q: set() for q in tq}
    trec = run_split("trec", cfg, student, index, corpus, teacher, taus,
                     tq, tt, dummy_gold, tqrels, device)
    opd_t = opd_ndcg(cfg, v12, index, tq, tt, dummy_gold, tqrels, device)

    raw = {
        "stage": "R16-A0",
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "hypothesis": A0_HYPOTHESIS,
        "protocol": PROTOCOL_CLAIM,
        "r15": "KILL_R15_FINAL. Relation idea closed.",
        "k": cfg.k,
        "eval_k": cfg.eval_k,
        "steps": cfg.steps,
        "lr": cfg.lr,
        "optimizer": REFINE_OPT,
        "invalid_prior": (
            "Adam lr=0.1 on 2026-08-20 raised KL (1.14→1.37) and collapsed nDCG. "
            "That run is not a ceiling and does not license KILL_LOCAL_TOP32_PROGRAM."
        ),
        "tau_s": taus.tau_s,
        "tau_t": taus.tau_t,
        "support_frozen": True,
        "encoder_trained": False,
        "smoke": bool(cfg.smoke),
        "teacher_new": int(teacher.n_scored - t0_calls),
        "marco": pack_split(marco, opd_m),
        "trec": pack_split(trec, opd_t),
    }
    gate = decide(raw)
    raw["decision"] = gate
    # drop huge per-query arrays from the printed gate; keep them on disk
    out = cfg.reports / "r16_a0.json"
    out.write_text(json.dumps(json_clean(raw), indent=2), encoding="utf-8")
    (cfg.reports / "r16_a0_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    np.savez_compressed(
        cfg.reports / "r16_a0_marco.npz",
        z0=marco["z0"], z_star=marco["z_star"],
        rows0=marco["rows0"], rows_star=marco["rows_star"],
        qids=np.array(marco["qids"]),
    )
    (cfg.reports / "r16_a0_qids.json").write_text(
        json.dumps({"seed": cfg.seed, "n": len(marco["qids"]), "qids": marco["qids"]}, indent=2),
        encoding="utf-8",
    )
    teacher.close()
    persist_local_teacher_cache(cfg.v12_root)
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    print(f"[r16-a0] wrote {out} decision={gate.get('fork')} case={gate.get('case')}", flush=True)
    return raw
