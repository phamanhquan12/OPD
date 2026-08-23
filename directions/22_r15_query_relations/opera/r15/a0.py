"""R15-A0: teacher-induced query geometry. No training. No B1."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from opera.r12.a1_config import A1Config, PROTOCOL_CLAIM, STUDENTS, TEACHERS
from opera.r12.exposure import nested_stages
from opera.r12.metrics_a1 import reverse_kl_np
from opera.r12.train_a1 import fingerprint, load_taus
from opera.r12.v12wrap import v12_cfg
from opera.r13.metrics import json_clean
from opera.r13.train_b1 import ensure_local_teacher_cache, persist_local_teacher_cache
from opera.r15.analyze import decide
from opera.r15.config import (
    A0_HYPOTHESIS,
    METHOD_LONG,
    METHOD_NAME,
    POST_SEEDS,
    STUDENT_KEY,
    TEACHER_KEY,
    TEACHER_PREF_K,
    R15Config,
    r13_top32_student_path,
)
from opera.r15.metrics import (
    column_shuffle_null,
    cosine_gram,
    hist_offdiag,
    linear_cka,
    pick_anchors,
    pairwise_jaccard,
    relation_mse,
    row_zscore,
    summarize_offdiag,
    topk_id_sets,
    triu_spearman,
)
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher

RETRIEVE_BS = 16
LOG_EVERY = 64


def _pulse(msg: str) -> None:
    p = Path(os.environ.get("V12_ROOT", "/tmp")) / "r15_heartbeat.txt"
    try:
        p.write_text(f"{time.strftime('%H:%M:%S')} {msg}\n", encoding="utf-8")
    except OSError:
        pass


def v12_for_a0(cfg: R15Config):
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
    return v12_cfg(
        a1,
        STUDENTS[STUDENT_KEY],
        TEACHERS[TEACHER_KEY],
        method_tag="r15_a0",
    )


def diagnostic_queries(v12, cfg: R15Config) -> tuple[list[str], list[str]]:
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
    return ids[: cfg.n_queries], txts[: cfg.n_queries]


def encode_Z(student, qtexts: list[str]) -> np.ndarray:
    parts = []
    for s in range(0, len(qtexts), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qtexts))
        parts.append(student.encode_queries_eval(qtexts[s:e]).cpu().numpy())
    return np.concatenate(parts, 0).astype(np.float32)


def retrieve(student, index, qtexts: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    sc, rows = [], []
    for s in range(0, len(qtexts), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qtexts))
        q = student.encode_queries_eval(qtexts[s:e])
        s0, r0 = index.search(q, k)
        sc.append(np.asarray(s0, dtype=np.float32))
        rows.append(np.asarray(r0, dtype=np.int64))
        if e % LOG_EVERY == 0 or e == len(qtexts):
            _pulse(f"retrieve {e}/{len(qtexts)} k={k}")
            print(f"[r15-a0] retrieve {e}/{len(qtexts)} k={k}", flush=True)
    return np.concatenate(sc, 0), np.concatenate(rows, 0)


def score_rows(teacher, index, corpus, qids, qtexts, rows, tag: str) -> np.ndarray:
    parts = []
    t0 = time.time()
    n_before = int(teacher.n_scored)
    for s in range(0, len(qids), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qids))
        r = rows[s:e]
        doc_ids = [[index.ids[int(j)] for j in row] for row in r]
        texts = corpus.gather(r)
        parts.append(teacher.score_slates(qids[s:e], qtexts[s:e], doc_ids, texts))
        if e % LOG_EVERY == 0 or e == len(qids):
            _pulse(f"score {tag} {e}/{len(qids)} new={teacher.n_scored - n_before}")
            print(
                f"[r15-a0] score {tag} {e}/{len(qids)} "
                f"teacher_new={teacher.n_scored - n_before} {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
    return np.concatenate(parts, 0).astype(np.float32)


def score_shared(teacher, index, corpus, qids, qtexts, anchors: np.ndarray, tag: str = "anchors") -> np.ndarray:
    ids = [index.ids[int(j)] for j in anchors]
    texts = corpus.gather(anchors.reshape(1, -1))[0]
    parts = []
    t0 = time.time()
    n_before = int(teacher.n_scored)
    for s in range(0, len(qids), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qids))
        b = e - s
        parts.append(teacher.score_slates(
            qids[s:e], qtexts[s:e], [ids] * b, [texts] * b,
        ))
        if e % LOG_EVERY == 0 or e == len(qids):
            _pulse(f"score {tag} {e}/{len(qids)} new={teacher.n_scored - n_before}")
            print(
                f"[r15-a0] score {tag} {e}/{len(qids)} "
                f"teacher_new={teacher.n_scored - n_before} {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
    return np.concatenate(parts, 0).astype(np.float32)


def local_kl(student, index, qtexts, rows, teacher_s, tau_s, tau_t) -> float:
    parts = []
    for s in range(0, len(qtexts), RETRIEVE_BS):
        e = min(s + RETRIEVE_BS, len(qtexts))
        q = student.encode_queries_eval(qtexts[s:e])
        emb = index.doc_emb(rows[s:e]).to(q.device)
        sc = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
        parts.append(reverse_kl_np(sc, teacher_s[s:e], tau_s, tau_t))
    return float(np.concatenate(parts).mean()) if parts else float("nan")


def row_ids(index, rows: np.ndarray) -> list[list[str]]:
    return [[index.ids[int(j)] for j in r] for r in rows]


def run_a0(cfg: R15Config) -> dict:
    cfg.ensure_dirs()
    ensure_local_teacher_cache(cfg.v12_root)
    v12 = v12_for_a0(cfg)
    a1 = A1Config(v12_root=cfg.v12_root, r12_root=cfg.r12_root, device=cfg.device,
                  index_device=cfg.index_device, encode_batch=cfg.encode_batch,
                  teacher_batch=cfg.teacher_batch, seed=cfg.seed, k=cfg.k,
                  smoke=cfg.smoke)
    taus = load_taus(a1, STUDENT_KEY, TEACHER_KEY)
    tau_s, tau_t = taus.tau_s, taus.tau_t
    qids, qtexts = diagnostic_queries(v12, cfg)
    print(
        f"[r15-a0] {METHOD_NAME} n={len(qids)} m={cfg.m_anchors} k={cfg.k} "
        f"tau_s={tau_s:.4f} tau_t={tau_t:.4f}",
        flush=True,
    )
    _pulse(f"start n={len(qids)}")

    student = make_student(v12)
    fp_init = fingerprint(student)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12)
    t_calls0 = int(teacher.n_scored)

    print("[r15-a0] encode init queries", flush=True)
    z_init = encode_Z(student, qtexts)
    print("[r15-a0] retrieve init Top-k", flush=True)
    s_init, rows_init = retrieve(student, index, qtexts, cfg.k)
    anchors = pick_anchors(rows_init, cfg.m_anchors, cfg.seed)
    print(f"[r15-a0] anchors m={len(anchors)} union={len(np.unique(rows_init))}", flush=True)

    t_local = score_rows(teacher, index, corpus, qids, qtexts, rows_init, "local")
    t_sig = score_shared(teacher, index, corpus, qids, qtexts, anchors)
    t_tilde = row_zscore(t_sig)
    r_t = cosine_gram(t_tilde)
    r_s_init = cosine_gram(z_init.astype(np.float64))
    cka_pre = linear_cka(z_init, t_tilde)
    kl_pre = local_kl(student, index, qtexts, rows_init, t_local, tau_s, tau_t)

    probe_ids = [[index.ids[int(j)] for j in anchors]] * len(qids)
    j_probe = pairwise_jaccard(topk_id_sets(t_sig, probe_ids, TEACHER_PREF_K))
    j_local = pairwise_jaccard(topk_id_sets(t_local, row_ids(index, rows_init), TEACHER_PREF_K))
    rho_probe = triu_spearman(r_t, j_probe)
    rho_local = triu_spearman(r_t, j_local)

    t_null = column_shuffle_null(t_sig, cfg.seed + 1)
    r_null = cosine_gram(row_zscore(t_null))

    del student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    post = []
    for seed in POST_SEEDS:
        path = r13_top32_student_path(cfg.r13_root, seed)
        if not path.is_dir():
            print(f"[r15-a0] missing trained student {path}", flush=True)
            post.append({"seed": seed, "path": str(path), "present": False})
            continue
        print(f"[r15-a0] load R13 Top32 seed={seed} from {path}", flush=True)
        _pulse(f"load post z{seed}")
        trained = make_student(v12)
        trained.load(path)
        fp = fingerprint(trained)
        z = encode_Z(trained, qtexts)
        _, rows_post = retrieve(trained, index, qtexts, cfg.k)
        t_post = score_rows(teacher, index, corpus, qids, qtexts, rows_post, f"post-z{seed}")
        kl = local_kl(trained, index, qtexts, rows_post, t_post, tau_s, tau_t)
        cka = linear_cka(z, t_tilde)
        r_s = cosine_gram(z.astype(np.float64))
        rec = {
            "seed": seed,
            "path": str(path),
            "present": True,
            "fingerprint": fp,
            "fingerprint_differs": fp != fp_init,
            "cka": cka,
            "g_rel": float(cka - cka_pre) if np.isfinite(cka) and np.isfinite(cka_pre) else None,
            "kl_local": kl,
            "rel_mse": relation_mse(r_s, r_t),
            "jaccard_support_vs_init": float(
                np.mean([
                    len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)
                    for a, b in zip(rows_post, rows_init)
                ])
            ),
        }
        print(
            f"[r15-a0] post z{seed} CKA={cka:.4f} G_rel={rec['g_rel']} "
            f"KL={kl:.4f} fp_diff={rec['fingerprint_differs']}",
            flush=True,
        )
        post.append(rec)
        del trained
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    present = [p for p in post if p.get("present")]
    cka_post = float(np.mean([p["cka"] for p in present])) if present else None
    g_rel = float(np.mean([p["g_rel"] for p in present if p.get("g_rel") is not None])) if present else None
    kl_post = float(np.mean([p["kl_local"] for p in present])) if present else None

    raw = {
        "stage": "R15-A0",
        "method": METHOD_NAME,
        "method_long": METHOD_LONG,
        "hypothesis": A0_HYPOTHESIS,
        "protocol": PROTOCOL_CLAIM,
        "n_queries": len(qids),
        "m_anchors": int(len(anchors)),
        "k": int(cfg.k),
        "seed": int(cfg.seed),
        "smoke": bool(cfg.smoke),
        "tau_s": tau_s,
        "tau_t": tau_t,
        "fp_init": fp_init,
        "teacher_new": int(teacher.n_scored - t_calls0),
        "teacher_total": int(teacher.n_scored),
        "union_size": int(len(np.unique(rows_init))),
        "anchors": [int(x) for x in anchors.tolist()],
        "R_T": summarize_offdiag(r_t),
        "R_S_init": summarize_offdiag(r_s_init),
        "R_T_null": summarize_offdiag(r_null),
        "R_T_hist": hist_offdiag(r_t),
        "spearman_probe_jaccard": rho_probe,
        "spearman_local_jaccard": rho_local,
        "cka_pre": cka_pre,
        "cka_ceiling": 1.0,
        "rel_mse_init": relation_mse(r_s_init, r_t),
        "kl_pre": kl_pre,
        "cka_post_mean": cka_post,
        "g_rel_mean": g_rel,
        "kl_post_mean": kl_post,
        "post": post,
        "student_init_scores_mean": float(s_init.mean()),
    }
    gate = decide(raw)
    raw["decision"] = gate
    out = cfg.reports / "r15_a0.json"
    out.write_text(json.dumps(json_clean(raw), indent=2), encoding="utf-8")
    (cfg.reports / "r15_a0_summary.json").write_text(
        json.dumps(json_clean(gate), indent=2), encoding="utf-8",
    )
    np.savez_compressed(
        cfg.reports / "r15_a0_arrays.npz",
        T=t_sig.astype(np.float32),
        Z_init=z_init,
        R_T=r_t.astype(np.float32),
        anchors=anchors.astype(np.int64),
    )
    teacher.close()
    persist_local_teacher_cache(cfg.v12_root)
    print(json.dumps(json_clean(gate), indent=2), flush=True)
    print(f"[r15-a0] wrote {out} decision={gate.get('fork')}", flush=True)
    return raw
