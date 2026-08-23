"""Equal-compute vanilla reverse-KL OPD with nested 2k⊂8k exposure.

No new loss, no pair filter, no projected targets.
"""

from __future__ import annotations

import math
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from opera.r12.a1_config import (
    D_HIGH,
    D_LOW,
    FIT_N,
    PROTOCOL,
    PROTOCOL_CLAIM,
    STUDENTS,
    TEACHERS,
    A1Config,
    Taus,
    cell_id,
)
from opera.r12.eval_a1 import eval_student, eval_trec, save_eval
from opera.r12.exposure import nested_stages, slate_hash
from opera.r12.metrics_a1 import (
    kappa_query_emb,
    kendall_like,
    novelty,
    reverse_kl_np,
    slate_dist_stats,
    softmax_entropy_np,
)
from opera.r12.v12wrap import v12_cfg
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import pack_slates
from opera.v12.index import load_index
from opera.v12.routability import reverse_kl
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.trecdl import ensure_trecdl
from opera.v12.virtual_optim import clip_grads_, make_adamw

from opera.v12._opera_code import ensure_opera_code

ensure_opera_code()
from eval_trecdl import YEARS, load_year  # noqa: E402


def fingerprint(student) -> str:
    h = hashlib.sha256()
    for n, p in student.model.named_parameters():
        h.update(n.encode())
        t = p.detach().float().reshape(-1)
        stats = np.array(
            [float(t.numel()), float(t[:8].sum().cpu()), float(t.sum().cpu()), float(t.mean().cpu())],
            dtype=np.float64,
        )
        h.update(stats.tobytes())
    return h.hexdigest()[:24]


def load_taus(a1: A1Config, student_key: str, teacher_key: str) -> Taus:
    """Named τ_S, τ_T from the calibrated JSON files. Never a positional tuple.

    The invalid 54-cell grid unpacked V12 order (tau_t, tau_s) as (tau_s, tau_t).
    Keep the entropy-matched temperatures; do not set τ_S=1.
    """
    tt = json.loads((a1.reports / "r12_a1_tau_t.json").read_text(encoding="utf-8"))
    ts = json.loads((a1.reports / "r12_a1_tau_s.json").read_text(encoding="utf-8"))
    tau_t = tt["tau_t"][teacher_key]
    tau_s = ts["tau_s"][student_key]
    if tau_t is None or tau_s is None:
        raise SystemExit(f"missing tau for {student_key}/{teacher_key}")
    taus = Taus(tau_s=float(tau_s), tau_t=float(tau_t))
    if taus.tau_s >= taus.tau_t:
        raise SystemExit(
            f"tau JSON misread: tau_s={taus.tau_s} >= tau_t={taus.tau_t} "
            f"for {student_key}/{teacher_key}"
        )
    return taus


def preflight_or_die(stats: dict, *, student_key: str, teacher_key: str) -> None:
    """Abort the swapped-τ disaster: H_S≈log 32, H_T≈0, KL≈400."""
    log32 = float(math.log(32))
    line = (
        f"[r12-preflight] {student_key}/{teacher_key} "
        f"tau_s={stats['tau_s']:.6f} tau_t={stats['tau_t']:.6f} "
        f"H_s={stats['H_s']:.4f} H_t={stats['H_t']:.4f} "
        f"max_ps={stats['max_ps']:.4f} max_pt={stats['max_pt']:.4f} "
        f"KL={stats['kl']:.4f} (H*={0.5 * log32:.4f}, log32={log32:.4f})"
    )
    print(line, flush=True)
    swap = (
        stats["H_s"] > 0.9 * log32
        and stats["H_t"] < 0.3
        and stats["kl"] > 50
    )
    if swap or stats["H_s"] > 3.0 or stats["kl"] > 50:
        raise SystemExit(
            "A1 τ preflight aborted: distribution looks like the invalid swapped-τ "
            f"grid (H_s≈log32, H_t≈0, KL≈400). Got {line}"
        )


@dataclass
class Bank:
    qids: list[str]
    qtexts: list[str]
    rows: np.ndarray
    doc_ids: list[list[str]]
    teacher: np.ndarray
    doc_emb: np.ndarray
    student0: np.ndarray
    hashes: list[str]


def collect_bank(cfg, student, index, corpus, teacher, qids, qtexts, k: int) -> Bank:
    packs_rows, packs_t, packs_s, packs_ids, packs_emb, hashes = [], [], [], [], [], []
    bs = 8
    for s in range(0, len(qids), bs):
        e = min(s + bs, len(qids))
        pack = pack_slates(cfg, student, index, corpus, teacher, qids[s:e], qtexts[s:e])
        packs_rows.append(pack.slate.doc_rows)
        packs_t.append(pack.slate.teacher_logits.detach().cpu().numpy())
        packs_s.append(pack.slate.student_scores0.detach().cpu().numpy())
        packs_ids.extend(pack.slate.doc_ids)
        packs_emb.append(pack.doc_emb.detach().cpu().numpy())
        for i, qid in enumerate(pack.slate.qids):
            hashes.append(slate_hash(qid, pack.slate.doc_ids[i]))
        print(f"[r12-a1] collect {e}/{len(qids)}", flush=True)
    return Bank(
        qids=list(qids),
        qtexts=list(qtexts),
        rows=np.concatenate(packs_rows, 0),
        doc_ids=packs_ids,
        teacher=np.concatenate(packs_t, 0),
        doc_emb=np.concatenate(packs_emb, 0),
        student0=np.concatenate(packs_s, 0),
        hashes=hashes,
    )


def train_on_bank(
    student,
    opt,
    params,
    bank: Bank,
    n_steps: int,
    batch: int,
    tau_s: float,
    tau_t: float,
    clip: float,
    rng: np.random.Generator,
    device,
) -> list[float]:
    n = len(bank.qids)
    losses = []
    cursor = 0
    order = rng.permutation(n)
    for _ in range(n_steps):
        if cursor + batch > n:
            order = rng.permutation(n)
            cursor = 0
        idx = order[cursor:cursor + batch]
        cursor += batch
        qtexts = [bank.qtexts[int(i)] for i in idx]
        doc_emb = torch.from_numpy(bank.doc_emb[idx]).to(device)
        tlog = torch.from_numpy(bank.teacher[idx]).to(device)
        q = student.encode_queries_train(qtexts)
        scores = torch.einsum("bd,bkd->bk", q, doc_emb)
        loss = reverse_kl(scores, tlog, tau_s, tau_t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grads_(params, clip)
        opt.step()
        losses.append(float(loss.item()))
    return losses


def _bank_kl(bank: Bank, student, tau_s: float, tau_t: float) -> float:
    parts = []
    bs = 16
    for s in range(0, len(bank.qids), bs):
        e = min(s + 16, len(bank.qids))
        q = student.encode_queries_eval(bank.qtexts[s:e])
        emb = torch.from_numpy(bank.doc_emb[s:e]).to(q.device)
        sc = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
        parts.append(reverse_kl_np(sc, bank.teacher[s:e], tau_s, tau_t))
    return float(np.concatenate(parts).mean()) if parts else float("nan")


def _concat_banks(banks: list[Bank]) -> Bank | None:
    if not banks:
        return None
    return Bank(
        qids=sum((list(b.qids) for b in banks), []),
        qtexts=sum((list(b.qtexts) for b in banks), []),
        rows=np.concatenate([b.rows for b in banks], 0),
        doc_ids=sum((list(b.doc_ids) for b in banks), []),
        teacher=np.concatenate([b.teacher for b in banks], 0),
        doc_emb=np.concatenate([b.doc_emb for b in banks], 0),
        student0=np.concatenate([b.student0 for b in banks], 0),
        hashes=sum((list(b.hashes) for b in banks), []),
    )


def _param_drift(params, snap) -> float:
    tot = 0.0
    for p, s in zip(params, snap):
        tot += float((p.detach().float().cpu() - s.float().cpu()).pow(2).sum())
    return math.sqrt(tot)


def _clone_params(params):
    return [p.detach().float().cpu().clone() for p in params]


def _diag_bank(bank: Bank, student, tau_s, tau_t, device) -> dict:
    kls = []
    nus, kappas, rperps, kens, hs = [], [], [], [], []
    bs = 16
    for s in range(0, len(bank.qids), bs):
        e = min(s + bs, len(bank.qids))
        q = student.encode_queries_eval(bank.qtexts[s:e])
        emb = torch.from_numpy(bank.doc_emb[s:e]).to(q.device)
        scores = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
        t = bank.teacher[s:e]
        kls.append(reverse_kl_np(scores, t, tau_s, tau_t))
        for i in range(e - s):
            nus.append(novelty(scores[i], t[i]))
            kens.append(kendall_like(scores[i], t[i]))
            kg = kappa_query_emb(scores[i], t[i], bank.doc_emb[s + i])
            kappas.append(kg["kappa"])
            rperps.append(kg["r_perp"])
        hs.append(softmax_entropy_np(t, tau_t))
    kl = np.concatenate(kls)
    return {
        "kl_mean": float(kl.mean()),
        "nu": float(np.mean(nus)),
        "kendall": float(np.mean(kens)),
        "kappa": float(np.mean(kappas)),
        "r_perp": float(np.mean(rperps)),
        "h_teacher": float(np.concatenate(hs).mean()),
        "n": len(bank.qids),
    }


def _crossings(pre_s, post_s, t, doc_ids, qrels, qids) -> dict:
    b = h = 0
    n_j = 0
    for i, q in enumerate(qids):
        rel = qrels.get(q, {})
        ids = doc_ids[i]
        k = len(ids)
        for a in range(k):
            ga = int(rel.get(ids[a], 0) or 0)
            for c in range(a + 1, k):
                gb = int(rel.get(ids[c], 0) or 0)
                if ga == gb:
                    continue
                y = 1 if ga > gb else -1
                pre = np.sign(pre_s[i, a] - pre_s[i, c])
                post = np.sign(post_s[i, a] - post_s[i, c])
                n_j += 1
                pre_ok = pre == y
                post_ok = post == y
                if (not pre_ok) and post_ok:
                    b += 1
                if pre_ok and (not post_ok):
                    h += 1
    net = (b - h) / (b + h + 1e-12)
    return {"B": b, "H": h, "NetCross": float(net), "n_judged_pairs": n_j}


def teacher_correctness(t, doc_ids, qrels, qids) -> float:
    ok = tot = 0
    for i, q in enumerate(qids):
        rel = qrels.get(q, {})
        ids = doc_ids[i]
        for a in range(len(ids)):
            ga = int(rel.get(ids[a], 0) or 0)
            for c in range(a + 1, len(ids)):
                gb = int(rel.get(ids[c], 0) or 0)
                if ga == gb:
                    continue
                tot += 1
                pred = np.sign(t[i, a] - t[i, c])
                y = 1 if ga > gb else -1
                ok += int(pred == y)
    return (ok / tot) if tot else float("nan")


def run_cell(
    a1: A1Config,
    student_key: str,
    teacher_key: str,
    d_on: int,
    seed: int,
    *,
    detail: bool = False,
) -> dict:
    """Query-only OPD against a frozen document tower + frozen index.

    Claim is query-side capacity–exposure until a fully refreshed shared tower
    is run. Invalid 54-cell ids without `_qonly` are never reused.
    """
    cid = cell_id(student_key, teacher_key, d_on, seed, protocol=PROTOCOL)
    cell_dir = a1.cells_dir / cid
    cell_dir.mkdir(parents=True, exist_ok=True)
    done = cell_dir / "done.json"
    if done.exists() and not a1.smoke:
        print(f"[r12-a1] skip {cid} (done)", flush=True)
        return json.loads(done.read_text(encoding="utf-8"))

    sname = STUDENTS[student_key]
    tname = TEACHERS[teacher_key]
    taus = load_taus(a1, student_key, teacher_key)
    tau_s, tau_t = taus.tau_s, taus.tau_t
    v12 = v12_cfg(a1, sname, tname, seed=seed, method_tag=cid)
    v12.ensure_dirs()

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
        f"[r12-a1] {cid} protocol={PROTOCOL} {PROTOCOL_CLAIM} taus={taus.as_dict()}",
        flush=True,
    )
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=False)
    params = student.trainable_parameters()
    if any(p.requires_grad for p in doc_tower.model.parameters()):
        raise SystemExit("document tower is not frozen")
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)
    snap0 = _clone_params(params)

    pre_path = a1.reports / f"baseline_{student_key}_qonly.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text(encoding="utf-8"))
        if pre.get("fingerprint") != fp0:
            print(f"[r12-a1] WARNING fingerprint mismatch vs baseline {student_key}", flush=True)
    else:
        pre = eval_student(v12, student, index, f"pre_{student_key}_qonly")
        pre["fingerprint"] = fp0
        save_eval(pre_path, pre)

    qids_tr, qtexts_tr = load_partition(v12, "final_train")
    if a1.smoke:
        qids_tr, qtexts_tr = qids_tr[:256], qtexts_tr[:256]
        plans = nested_stages(qids_tr, qtexts_tr, seed, d_high=min(D_HIGH, 64), n_stages=2, n_steps=8)
    else:
        plans = nested_stages(qids_tr, qtexts_tr, seed)

    qids_fit, qtexts_fit = load_partition(v12, "design")
    nfit = 32 if a1.smoke else FIT_N
    b0 = collect_bank(v12, student, index, corpus, teacher, qids_fit[:nfit], qtexts_fit[:nfit], v12.k)
    preflight_or_die(
        slate_dist_stats(b0.student0, b0.teacher, tau_s, tau_t),
        student_key=student_key, teacher_key=teacher_key,
    )
    diag0 = _diag_bank(b0, student, tau_s, tau_t, student.device)
    e0 = diag0["kl_mean"]
    q_probe = b0.qtexts[: min(32, len(b0.qtexts))]
    q_init = student.encode_queries_eval(q_probe).detach()
    pre_trec_ndcg = float(pre["trecdl"]["ndcg@10"])

    ensure_trecdl(str(v12.trecdl_dir))
    tq, tt, qrels = [], [], {}
    for y in YEARS:
        yq, yt, yr = load_year(str(v12.trecdl_dir), y)
        tq += yq
        tt += yt
        qrels.update(yr)
    if a1.smoke:
        tq, tt = tq[:8], tt[:8]
    trec_bank = collect_bank(v12, student, index, corpus, teacher, tq, tt, v12.k)
    c_st = teacher_correctness(trec_bank.teacher, trec_bank.doc_ids, qrels, trec_bank.qids)
    pre_trec_s = trec_bank.student0.copy()

    unique = set()
    teacher_calls = 0
    t0 = time.time()
    step = 0
    logs = []
    prior_banks: list[Bank] = []
    prior_post: list[float] = []
    rho_local_positive = False

    def live_doc_cos(bank: Bank, enc) -> float:
        dt = corpus.gather(bank.rows[:1])[0]
        live = enc.encode_documents(list(dt), batch_size=32)
        idx_e = torch.from_numpy(bank.doc_emb[0]).to(live.device)
        return float((live * idx_e).sum(-1).mean().cpu())

    def tick(step_i: int, tag: str, bank: Bank, l_pre: float, l_post: float):
        nonlocal rho_local_positive
        kl_fixed = _bank_kl(b0, student, tau_s, tau_t)
        rho_fixed = (e0 - kl_fixed) / (e0 + 1e-12)
        rho_local = (l_pre - l_post) / (l_pre + 1e-12)
        if rho_local > 0:
            rho_local_positive = True
        replay = _concat_banks(prior_banks)
        kl_replay = _bank_kl(replay, student, tau_s, tau_t) if replay is not None else None
        rho_replay = None
        if replay is not None and prior_post:
            nows = [_bank_kl(b, student, tau_s, tau_t) for b in prior_banks]
            rho_replay = float(np.mean([(a - b) / (a + 1e-12) for a, b in zip(prior_post, nows)]))
        qn = student.encode_queries_eval(q_probe)
        cos_q = float((q_init * qn).sum(-1).mean().cpu())
        row = {
            "step": step_i,
            "tag": tag,
            "kl_current": l_post,
            "kl_current_pre": l_pre,
            "rho_local": float(rho_local),
            "rho_fixed": float(rho_fixed),
            "kl_fixed": float(kl_fixed),
            "kl_replay": float(kl_replay) if replay is not None else None,
            "rho_replay": rho_replay,
            "param_l2_drift": _param_drift(params, snap0),
            "query_cosine_vs_init": cos_q,
            "tau": taus.as_dict(),
            "frozen_doc_vs_index_cos": live_doc_cos(bank, doc_tower),
            "query_tower_as_doc_vs_index_cos": live_doc_cos(bank, student),
            "doc_tower_fingerprint": fingerprint(doc_tower),
        }
        if abs(row["frozen_doc_vs_index_cos"] - 1.0) > 0.01:
            raise SystemExit(
                f"frozen document tower drifted from index: cos={row['frozen_doc_vs_index_cos']}"
            )
        if fingerprint(doc_tower) != fp_doc0:
            raise SystemExit("frozen document tower weights changed")
        if detail:
            trec = eval_trec(v12, student, index)
            row["trec_ndcg@10"] = trec["ndcg@10"]
            row["delta_trec_ndcg@10"] = float(trec["ndcg@10"] - pre_trec_ndcg)
        logs.append(row)
        print(f"[r12-a1] {cid} {row}", flush=True)
        return row

    for plan in plans:
        qids_s = plan.qids_low if d_on == D_LOW else plan.qids_high
        qtxt_s = plan.qtexts_low if d_on == D_LOW else plan.qtexts_high
        if a1.smoke:
            qids_s, qtxt_s = qids_s[:16], qtxt_s[:16]
        print(f"[r12-a1] {cid} stage={plan.stage} unique={len(qids_s)} steps={plan.n_steps} "
              f"protocol={PROTOCOL}", flush=True)
        bank = collect_bank(v12, student, index, corpus, teacher, qids_s, qtxt_s, v12.k)
        unique.update(bank.hashes)
        teacher_calls += int(teacher.n_scored)
        l_pre = _bank_kl(bank, student, tau_s, tau_t)
        nst = plan.n_steps if not a1.smoke else max(1, plan.n_steps)
        remain = nst
        while remain > 0:
            chunk = min(16, remain)
            kl_chunk_pre = _bank_kl(bank, student, tau_s, tau_t)
            train_on_bank(
                student, opt, params, bank, chunk, v12.batch_queries,
                tau_s, tau_t, v12.grad_clip, rng, student.device,
            )
            step += chunk
            remain -= chunk
            kl_chunk_post = _bank_kl(bank, student, tau_s, tau_t)
            tick(step, f"stage{plan.stage}", bank, kl_chunk_pre, kl_chunk_post)
        prior_banks.append(bank)
        prior_post.append(kl_chunk_post)

    diag1 = _diag_bank(b0, student, tau_s, tau_t, student.device)
    e1 = diag1["kl_mean"]
    rho_fixed_final = (e0 - e1) / (e0 + 1e-12)

    q = student.encode_queries_eval(trec_bank.qtexts)
    emb = torch.from_numpy(trec_bank.doc_emb).to(q.device)
    post_trec_s = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
    cross = _crossings(pre_trec_s, post_trec_s, trec_bank.teacher,
                       trec_bank.doc_ids, qrels, trec_bank.qids)

    post = eval_student(v12, student, index, f"post_{cid}")
    d_ndcg = post["msmarco"]["ndcg@10"] - pre["msmarco"]["ndcg@10"]
    d_mrr = post["msmarco"]["mrr@10"] - pre["msmarco"]["mrr@10"]
    d_r10 = post["msmarco"]["recall@10"] - pre["msmarco"]["recall@10"]
    d_r100 = post["msmarco"]["recall@100"] - pre["msmarco"]["recall@100"]
    d_trec = post["trecdl"]["ndcg@10"] - pre["trecdl"]["ndcg@10"]

    student.save(cell_dir / "student")
    payload = {
        "cell": cid,
        "protocol": PROTOCOL,
        "protocol_claim": PROTOCOL_CLAIM,
        "student_key": student_key,
        "teacher_key": teacher_key,
        "d_on_requested": int(d_on),
        "d_on_unique": len(unique),
        "seed": seed,
        "fingerprint0": fp0,
        "fingerprint1": fingerprint(student),
        "fingerprint_doc_tower": fp_doc0,
        "doc_tower_unchanged": fingerprint(doc_tower) == fp_doc0,
        "tau": taus.as_dict(),
        "tau_s": tau_s,
        "tau_t": tau_t,
        "steps": step,
        "consumed": step * v12.batch_queries,
        "teacher_forwards": teacher_calls,
        "hours": (time.time() - t0) / 3600.0,
        "pre": pre["msmarco"],
        "post": post["msmarco"],
        "delta_ndcg@10": d_ndcg,
        "delta_mrr@10": d_mrr,
        "delta_recall@10": d_r10,
        "delta_recall@100": d_r100,
        "delta_trec_ndcg@10": d_trec,
        "pre_trec": pre["trecdl"],
        "post_trec": post["trecdl"],
        "diag0": diag0,
        "diag1": diag1,
        "rho_fixed": float(rho_fixed_final),
        "rho_fit": float(rho_fixed_final),
        "rho_local_any_positive": rho_local_positive,
        "rho_local_frac": (
            float(sum(1 for r in logs if float(r.get("rho_local") or 0) > 0) / len(logs))
            if logs else 0.0
        ),
        "log": logs,
        "teacher_correctness_trec": float(c_st),
        "crossings": cross,
        "no_method": True,
        "objective": "reverse_kl_vanilla",
        "index_consistent": True,
    }
    done.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    teacher.close()
    print(
        f"[r12-a1] DONE {cid} ΔnDCG={d_ndcg:+.4f} Duniq={len(unique)} "
        f"ρ_fixed={rho_fixed_final:.3f} ρ_local>0={rho_local_positive}",
        flush=True,
    )
    return payload
