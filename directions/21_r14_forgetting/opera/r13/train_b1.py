"""R13-B1: head-anchored support coverage vs budget-matched selectors.

Every arm retrieves student Top-256. Teacher sees only K=32. Query-only.
Selection is f(s_θ, r_θ). No qrels, no teacher scores of discarded documents.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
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
from opera.r12.exposure import nested_stages, slate_hash
from opera.r12.metrics_a1 import reverse_kl_np, slate_dist_stats
from opera.r12.train_a1 import (
    fingerprint,
    load_taus,
    preflight_or_die,
    train_on_bank,
)
from opera.r12.v12wrap import v12_cfg
from opera.r13.config import (
    B1_ARMS,
    B1_D_ON,
    B1_HYPOTHESIS,
    B1_SEEDS,
    H_HEAD,
    K_SLATE,
    M_POOL,
    METHOD_LONG,
    METHOD_NAME,
    R13Config,
    STUDENT_KEY,
    TEACHER_KEY,
)
from opera.r13.eval_b1 import (
    eval_msmarco,
    eval_trec,
    promotions_for_split,
    tcp_at_k,
)
from opera.r13.metrics import (
    cross_boundary_agreement,
    cross_boundary_yield,
    json_clean,
    yield_by_tail_band,
)
from opera.r13.select import qrng, select_indices
from opera.v12.data import load_corpus_texts, load_eval_qrels, load_msmarco_dev, load_partition
from opera.v12.index import index_paths, load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.trecdl import ensure_trecdl
from opera.v12.virtual_optim import make_adamw

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year  # noqa: E402

RETRIEVE_BS = 16
CUT = 32
LOG_EVERY = 128


_TEACHER_SQLITE = "cross-encoder__ms-marco-MiniLM-L-6-v2.sqlite"


def _sqlite_backup(src: Path, dst: Path) -> None:
    """Consistent copy including WAL. Avoids shutil of a live Drive DB."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    src_conn = sqlite3.connect(f"file:{src.resolve().as_posix()}?mode=ro", uri=True, timeout=120)
    dst_conn = sqlite3.connect(str(tmp), timeout=120)
    src_conn.backup(dst_conn)
    dst_conn.close()
    src_conn.close()
    tmp.replace(dst)


def ensure_local_teacher_cache(v12_root: str) -> Path:
    """SQLite+JSONL on Drive hangs Colab collect. B1 uses a local copy."""
    root = Path(v12_root)
    src = root / "teacher_cache"
    dst = root / "r13_tcache"
    dst.mkdir(parents=True, exist_ok=True)
    os.environ["V12_CACHE_DIR"] = str(dst)
    os.environ["V12_TEACHER_JSONL"] = "0"
    sp, dp = src / _TEACHER_SQLITE, dst / _TEACHER_SQLITE
    if sp.exists() and (not dp.exists() or dp.stat().st_size < sp.stat().st_size):
        print(
            f"[r13-b1] copy teacher sqlite {sp.stat().st_size / 1e6:.0f} MB -> {dst}",
            flush=True,
        )
        _sqlite_backup(sp, dp)
    print(
        f"[r13-b1] teacher_cache_dir={dst} jsonl={os.environ.get('V12_TEACHER_JSONL')} "
        f"local_sqlite={'yes' if dp.exists() else 'no'}",
        flush=True,
    )
    return dst


def persist_local_teacher_cache(v12_root: str) -> None:
    """Write local MiniLM scores back to Drive so the next VM keeps the hits."""
    root = Path(v12_root)
    src = root / "r13_tcache" / _TEACHER_SQLITE
    dst = root / "teacher_cache" / _TEACHER_SQLITE
    if not src.exists():
        return
    conn = sqlite3.connect(str(src), timeout=60)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    print(
        f"[r13-b1] persist teacher sqlite {src.stat().st_size / 1e6:.0f} MB -> {dst}",
        flush=True,
    )
    _sqlite_backup(src, dst)


@dataclass
class SlateBank:
    qids: list[str]
    qtexts: list[str]
    rows: np.ndarray
    doc_ids: list[list[str]]
    teacher: np.ndarray
    doc_emb: np.ndarray
    student0: np.ndarray
    hashes: list[str]
    pool_ranks: np.ndarray


def a1_view(cfg: R13Config, seed: int) -> A1Config:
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


def cell_id(arm: str, seed: int) -> str:
    return f"r13b1_{arm}_base_L6_d{B1_D_ON}_z{seed}_{PROTOCOL}"


def _bank_kl(bank: SlateBank, student, tau_s: float, tau_t: float) -> float:
    parts = []
    for s in range(0, len(bank.qids), 16):
        e = min(s + 16, len(bank.qids))
        q = student.encode_queries_eval(bank.qtexts[s:e])
        emb = torch.from_numpy(bank.doc_emb[s:e]).to(q.device)
        sc = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
        parts.append(reverse_kl_np(sc, bank.teacher[s:e], tau_s, tau_t))
    return float(np.concatenate(parts).mean()) if parts else float("nan")


def _student_scores(bank: SlateBank, student) -> np.ndarray:
    parts = []
    for s in range(0, len(bank.qids), 16):
        e = min(s + 16, len(bank.qids))
        q = student.encode_queries_eval(bank.qtexts[s:e])
        emb = torch.from_numpy(bank.doc_emb[s:e]).to(q.device)
        parts.append(torch.einsum("bd,bkd->bk", q, emb).cpu().numpy())
    return np.concatenate(parts, 0)


def slate_mechanism(bank: SlateBank, student_s: np.ndarray, gold: dict[str, set[str]] | None) -> dict:
    ys, ns, ag, tails, trange, tstd = [], [], [], [], [], []
    mid, far = [], []
    rplus = []
    for i, qid in enumerate(bank.qids):
        r = bank.pool_ranks[i]
        t = bank.teacher[i]
        s = student_s[i]
        y = cross_boundary_yield(r, t, CUT)
        ys.append(y["Y_cross"])
        ns.append(y["N_cross_inv"])
        ag.append(cross_boundary_agreement(r, s, t, CUT))
        bands = yield_by_tail_band(r, t, CUT)
        mid.append(bands["mid_33_96"])
        far.append(bands["far_97_256"])
        tail = r[r >= CUT]
        tails.append(float(tail.mean()) if tail.size else float("nan"))
        trange.append(float(t.max() - t.min()))
        tstd.append(float(t.std()))
        if gold is not None and qid in gold and gold[qid]:
            n_hit = sum(1 for did in bank.doc_ids[i] if did in gold[qid])
            rplus.append(n_hit / len(gold[qid]))
    def _m(xs):
        a = np.asarray(xs, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(a.mean()) if a.size else float("nan")
    return {
        "Y_cross": _m(ys),
        "N_cross_inv": float(np.mean(ns)) if ns else 0.0,
        "A_cross": _m(ag),
        "Y_mid_33_96": _m(mid),
        "Y_far_97_256": _m(far),
        "E_tail_rank": _m(tails),
        "teacher_range": _m(trange),
        "teacher_std": _m(tstd),
        "Rplus_any": _m(rplus) if rplus else None,
        "n": len(bank.qids),
    }


def collect_arm_bank(cfg: R13Config, student, index, corpus, teacher,
                     qids: list[str], qtexts: list[str], arm: str, seed: int) -> SlateBank:
    m, k, h = cfg.m, cfg.k, cfg.h
    packs_rows, packs_t, packs_s, packs_ids, packs_emb, hashes, ranks = [], [], [], [], [], [], []
    t_all = time.time()
    for s in range(0, len(qids), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qids))
        t0 = time.time()
        q = student.encode_queries_eval(qtexts[s:e])
        sc, rows = index.search(q, m)
        t_search = time.time() - t0
        sel_rows = np.empty((e - s, k), dtype=np.int64)
        sel_s = np.empty((e - s, k), dtype=np.float32)
        sel_r = np.empty((e - s, k), dtype=np.int64)
        for i, qid in enumerate(qids[s:e]):
            idx = select_indices(arm, sc[i], m, k, h, qrng(seed, qid))
            sel_rows[i] = rows[i, idx]
            sel_s[i] = sc[i, idx]
            sel_r[i] = idx
        t1 = time.time()
        doc_ids = [[index.ids[int(j)] for j in r] for r in sel_rows]
        texts = corpus.gather(sel_rows)
        t_gather = time.time() - t1
        t2 = time.time()
        t = teacher.score_slates(qids[s:e], qtexts[s:e], doc_ids, texts)
        t_score = time.time() - t2
        emb = index.doc_emb(sel_rows).cpu().numpy()
        packs_rows.append(sel_rows)
        packs_t.append(np.asarray(t, dtype=np.float32))
        packs_s.append(sel_s)
        packs_ids.extend(doc_ids)
        packs_emb.append(np.asarray(emb, dtype=np.float32))
        ranks.append(sel_r)
        for i, qid in enumerate(qids[s:e]):
            hashes.append(slate_hash(qid, doc_ids[i]))
        hb = Path(os.environ.get("V12_ROOT", "/tmp")) / "r14_heartbeat.txt"
        try:
            hb.write_text(
                f"{time.strftime('%H:%M:%S')} collect {arm} {e}/{len(qids)} "
                f"search={t_search:.2f}s gather={t_gather:.2f}s score={t_score:.2f}s\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        if s == 0 or e == len(qids) or e % 512 == 0:
            print(
                f"[r13-b1] collect {arm} {e}/{len(qids)} teacher_new={teacher.n_scored} "
                f"search={t_search:.2f}s gather={t_gather:.2f}s score={t_score:.2f}s "
                f"elapsed={(time.time()-t_all)/60:.1f}min",
                flush=True,
            )
    return SlateBank(
        qids=list(qids),
        qtexts=list(qtexts),
        rows=np.concatenate(packs_rows, 0),
        doc_ids=packs_ids,
        teacher=np.concatenate(packs_t, 0),
        doc_emb=np.concatenate(packs_emb, 0),
        student0=np.concatenate(packs_s, 0),
        hashes=hashes,
        pool_ranks=np.concatenate(ranks, 0),
    )


def collect_top32_bank(cfg, student, index, corpus, teacher, qids, qtexts) -> SlateBank:
    """Preflight only. Same retrieve M, select Top-32."""
    return collect_arm_bank(cfg, student, index, corpus, teacher, qids, qtexts, "top32", 0)


def _score_trec_union(teacher, index, corpus, qids, qtexts, pre_rows, post_rows) -> dict:
    keyed: dict[tuple[str, int], float] = {}
    for i, qid in enumerate(qids):
        rows = np.unique(np.concatenate([pre_rows[i], post_rows[i]], 0))
        ids = [index.ids[int(j)] for j in rows]
        texts = corpus.gather(rows.reshape(1, -1))[0]
        t = teacher.score_slates([qid], [qtexts[i]], [ids], [texts])[0]
        for row, sc in zip(rows, t):
            keyed[(qid, int(row))] = float(sc)
    return keyed


def run_cell(cfg: R13Config, arm: str, seed: int) -> dict:
    cid = cell_id(arm, seed)
    cell_dir = cfg.cells_dir / cid
    cell_dir.mkdir(parents=True, exist_ok=True)
    done = cell_dir / "done.json"
    if done.exists() and not cfg.smoke:
        print(f"[r13-b1] skip {cid}", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))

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
    print(
        f"[r13-b1] {cid} {B1_HYPOTHESIS} taus={taus.as_dict()} M={cfg.m} K={cfg.k} h={cfg.h}",
        flush=True,
    )
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    ensure_local_teacher_cache(cfg.v12_root)
    teacher = make_teacher(v12, fake=False)
    print(f"[r13-b1] teacher sqlite={teacher.cache.path}", flush=True)
    params = student.trainable_parameters()
    if any(p.requires_grad for p in doc_tower.model.parameters()):
        raise SystemExit("document tower is not frozen")
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)

    pre_path = cfg.reports / "baseline_base_qonly_b1.json"
    if pre_path.exists() and (cfg.reports / "baseline_base_marco_rows.npy").exists():
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if pre.get("fingerprint") != fp0:
            print("[r13-b1] WARNING fingerprint mismatch vs B1 baseline", flush=True)
        marco_pre_rows = np.load(cfg.reports / "baseline_base_marco_rows.npy")
        trec_pre_rows = np.load(cfg.reports / "baseline_base_trec_rows.npy")
    else:
        print("[r13-b1] eval init MS MARCO / TREC", flush=True)
        ms = eval_msmarco(v12, student, index, k=100 if cfg.smoke else 1000)
        dl = eval_trec(v12, student, index, k=64 if cfg.smoke else 256)
        pre = {
            "fingerprint": fp0,
            "msmarco": {k: v for k, v in ms.items() if k not in {"qids", "ndcg_perq", "rows"}},
            "trecdl": {k: v for k, v in dl.items() if k not in {"qids", "qyear", "ndcg_perq", "rows", "qrels"}},
            "msmarco_qids": ms["qids"],
            "msmarco_ndcg_perq": ms["ndcg_perq"],
            "trec_qids": dl["qids"],
            "trec_ndcg_perq": dl["ndcg_perq"],
        }
        np.save(cfg.reports / "baseline_base_marco_rows.npy", ms["rows"])
        np.save(cfg.reports / "baseline_base_trec_rows.npy", dl["rows"])
        pre_path.write_text(json.dumps(json_clean(pre), indent=2), encoding="utf-8")
        marco_pre_rows, trec_pre_rows = ms["rows"], dl["rows"]

    ensure_trecdl(str(v12.trecdl_dir))
    trec_qids, trec_qtexts, trec_qrels = [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), y)
        trec_qids += yq
        trec_qtexts += yt
        trec_qrels.update(yr)
    trec_qtext = dict(zip(trec_qids, trec_qtexts))

    qids_tr, qtexts_tr = load_partition(v12, "final_train")
    if cfg.smoke:
        qids_tr, qtexts_tr = qids_tr[:256], qtexts_tr[:256]
        plans = nested_stages(qids_tr, qtexts_tr, seed, d_high=min(D_HIGH, 64), n_stages=2, n_steps=8)
    else:
        plans = nested_stages(qids_tr, qtexts_tr, seed)

    qids_fit, qtexts_fit = load_partition(v12, "design")
    nfit = 16 if cfg.smoke else min(FIT_N, 64)
    b0 = collect_top32_bank(cfg, student, index, corpus, teacher,
                            qids_fit[:nfit], qtexts_fit[:nfit])
    preflight_or_die(
        slate_dist_stats(b0.student0, b0.teacher, tau_s, tau_t),
        student_key=STUDENT_KEY, teacher_key=TEACHER_KEY,
    )

    train_gold = {q: set(v) for q, v in load_eval_qrels(v12).items()}
    unique = set()
    teacher_calls0 = int(teacher.n_scored)
    t0 = time.time()
    step = 0
    logs = []
    rho_pos = 0
    mech_stages = []

    for plan in plans:
        qids_s = plan.qids_high
        qtxt_s = plan.qtexts_high
        if cfg.smoke:
            qids_s, qtxt_s = qids_s[:16], qtxt_s[:16]
        print(f"[r13-b1] {cid} stage={plan.stage} n={len(qids_s)} steps={plan.n_steps}", flush=True)
        bank = collect_arm_bank(cfg, student, index, corpus, teacher, qids_s, qtxt_s, arm, seed)
        unique.update(bank.hashes)
        mech0 = slate_mechanism(bank, bank.student0, train_gold)
        l_pre = _bank_kl(bank, student, tau_s, tau_t)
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
            logs.append({"step": step, "stage": plan.stage, "rho_local": float(rho),
                         "kl_pre": float(kl_pre), "kl_post": float(kl_post)})
            print(f"[r13-b1] {cid} step={step} rho_local={rho:.4f}", flush=True)
        s_post = _student_scores(bank, student)
        mech1 = slate_mechanism(bank, s_post, train_gold)
        mech_stages.append({
            "stage": plan.stage,
            "pre": mech0,
            "post": {"A_cross": mech1["A_cross"], "Y_cross": mech1["Y_cross"]},
            "dA_cross": (mech1["A_cross"] - mech0["A_cross"])
            if np.isfinite(mech1["A_cross"]) and np.isfinite(mech0["A_cross"]) else None,
            "n": len(bank.qids),
        })

    print(f"[r13-b1] {cid} eval post", flush=True)
    ms1 = eval_msmarco(v12, student, index, k=100 if cfg.smoke else 1000)
    dl1 = eval_trec(v12, student, index, k=64 if cfg.smoke else 256)

    qids_m, qtexts_m, gold_m = load_msmarco_dev(v12)
    doc2row = {d: i for i, d in enumerate(index.ids)}
    gold_rows = {q: {doc2row[d] for d in gold_m[q] if d in doc2row} for q in qids_m}
    n_m = min(len(ms1["qids"]), marco_pre_rows.shape[0], ms1["rows"].shape[0])
    n_t = min(len(dl1["qids"]), trec_pre_rows.shape[0], dl1["rows"].shape[0])
    prom_m10 = promotions_for_split(
        ms1["qids"][:n_m], marco_pre_rows[:n_m], ms1["rows"][:n_m], index.ids, 10, None, gold_rows,
    )
    prom_m32 = promotions_for_split(
        ms1["qids"][:n_m], marco_pre_rows[:n_m], ms1["rows"][:n_m], index.ids, 32, None, gold_rows,
    )
    prom_t10 = promotions_for_split(
        dl1["qids"][:n_t], trec_pre_rows[:n_t], dl1["rows"][:n_t],
        index.ids, 10, trec_qrels, None,
    )
    prom_t32 = promotions_for_split(
        dl1["qids"][:n_t], trec_pre_rows[:n_t], dl1["rows"][:n_t],
        index.ids, 32, trec_qrels, None,
    )
    tq = dl1["qids"][:n_t]
    tt = [trec_qtext[q] for q in tq]
    keyed = _score_trec_union(
        teacher, index, corpus, tq, tt, trec_pre_rows[:n_t], dl1["rows"][:n_t],
    )
    tcp10 = tcp_at_k(tq, trec_pre_rows[:n_t], dl1["rows"][:n_t], keyed, 10)
    tcp32 = tcp_at_k(tq, trec_pre_rows[:n_t], dl1["rows"][:n_t], keyed, 32)

    d_ndcg = ms1["ndcg@10"] - pre["msmarco"]["ndcg@10"]
    d_mrr = ms1["mrr@10"] - pre["msmarco"]["mrr@10"]
    d_trec = dl1["ndcg@10"] - pre["trecdl"]["ndcg@10"]
    n_log = max(len(logs), 1)
    payload = {
        "cell": cid,
        "arm": arm,
        "seed": seed,
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "hypothesis": B1_HYPOTHESIS,
        "protocol": PROTOCOL,
        "protocol_claim": PROTOCOL_CLAIM,
        "selector": "f(s_theta, r_theta); no qrels; no teacher on discarded M-K",
        "M": cfg.m,
        "K": cfg.k,
        "h": cfg.h,
        "d_on": B1_D_ON if not cfg.smoke else "smoke",
        "d_on_unique": len(unique),
        "tau": taus.as_dict(),
        "fingerprint0": fp0,
        "fingerprint1": fingerprint(student),
        "doc_tower_unchanged": fingerprint(doc_tower) == fp_doc0,
        "steps": step,
        "consumed": step * v12.batch_queries,
        "teacher_forwards": int(teacher.n_scored) - teacher_calls0,
        "hours": (time.time() - t0) / 3600.0,
        "pre": pre["msmarco"],
        "post": {k: v for k, v in ms1.items() if k not in {"qids", "ndcg_perq", "rows"}},
        "delta_ndcg@10": d_ndcg,
        "delta_mrr@10": d_mrr,
        "delta_recall@10": ms1["recall@10"] - pre["msmarco"].get("recall@10", 0.0),
        "delta_recall@100": ms1["recall@100"] - pre["msmarco"].get("recall@100", 0.0),
        "delta_recall@1000": ms1.get("recall@1000", 0.0) - pre["msmarco"].get("recall@1000", 0.0),
        "delta_trec_ndcg@10": d_trec,
        "pre_trec": pre["trecdl"],
        "post_trec": {k: v for k, v in dl1.items() if k not in {"qids", "qyear", "ndcg_perq", "rows", "qrels"}},
        "msmarco_ndcg_perq_post": ms1["ndcg_perq"],
        "trec_ndcg_perq_post": dl1["ndcg_perq"],
        "rho_local_frac": rho_pos / n_log,
        "log": logs,
        "mechanism_stages": mech_stages,
        "promotions": {
            "msmarco@10": prom_m10,
            "msmarco@32": prom_m32,
            "trec@10": prom_t10,
            "trec@32": prom_t32,
            "tcp@10": tcp10,
            "tcp@32": tcp32,
        },
        "objective": "reverse_kl_vanilla",
        "smoke": cfg.smoke,
    }
    student.save(cell_dir / "student")
    done.write_text(json.dumps(json_clean(payload), indent=2), encoding="utf-8")
    teacher.close()
    persist_local_teacher_cache(cfg.v12_root)
    print(
        f"[r13-b1] DONE {cid} ΔnDCG={d_ndcg:+.4f} ΔTREC={d_trec:+.4f} "
        f"Y_cross={mech_stages[0]['pre']['Y_cross'] if mech_stages else None} "
        f"TCP10={tcp10}",
        flush=True,
    )
    return payload


def run_b1(cfg: R13Config, arms: tuple[str, ...] | None = None,
           seeds: tuple[int, ...] | None = None) -> dict:
    cfg.ensure_dirs()
    ensure_local_teacher_cache(cfg.v12_root)
    cfg.m = 64 if cfg.smoke else M_POOL
    cfg.k = 16 if cfg.smoke else K_SLATE
    cfg.h = 4 if cfg.smoke else H_HEAD
    arms = arms or (("top32", "sc") if cfg.smoke else B1_ARMS)
    seeds = seeds or ((cfg.seed,) if cfg.smoke else B1_SEEDS)
    freeze = {
        "stage": "R13-B1",
        "hypothesis": B1_HYPOTHESIS,
        "arms": list(arms),
        "seeds": list(seeds),
        "M": cfg.m,
        "K": cfg.k,
        "h": cfg.h,
        "D_on": B1_D_ON,
        "effect_size": "mean_z (nDCG_SC - nDCG_Top32) >= 0.003",
        "selection": "student-only before teacher",
        "qrels": "analysis only; never in C=f(s,r)",
    }
    (cfg.reports / "r13_b1_preregister.json").write_text(
        json.dumps(freeze, indent=2), encoding="utf-8",
    )
    print(json.dumps(freeze, indent=2), flush=True)
    out = []
    for z in seeds:
        for arm in arms:
            out.append(run_cell(cfg, arm, z))
    summary = {"n_cells": len(out), "cells": [c["cell"] for c in out]}
    (cfg.reports / "r13_b1_cells.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    persist_local_teacher_cache(cfg.v12_root)
    return summary
