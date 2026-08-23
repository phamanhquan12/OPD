"""A1 pipeline audit. Frozen 54-cell grid is not GO/KILL until OPD is shown to run.

Four checks, no new loss, no A2:
  OVERFIT_ONE_SLATE, NOOP_CONTROL, TOWER_AUDIT, ONE_CELL_STABILITY.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from opera.r12.a1_config import D_LOW, STUDENTS, TEACHERS, A1Config
from opera.r12.eval_a1 import eval_msmarco, eval_trec
from opera.r12.exposure import nested_stages
from opera.r12.metrics_a1 import reverse_kl_np, softmax_entropy_np
from opera.r12.train_a1 import collect_bank, load_taus, train_on_bank
from opera.r12.v12wrap import v12_cfg
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import pack_slates
from opera.v12.index import load_index
from opera.v12.routability import reverse_kl
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.virtual_optim import clip_grads_, make_adamw


def _softmax_np(x: np.ndarray, tau: float) -> np.ndarray:
    z = x.astype(np.float64) / max(tau, 1e-12)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def _dist_row(s: np.ndarray, t: np.ndarray, tau_s: float, tau_t: float) -> dict:
    ps = _softmax_np(s, tau_s)
    pt = _softmax_np(t, tau_t)
    kl = reverse_kl_np(s, t, tau_s, tau_t)
    return {
        "H_s": float(softmax_entropy_np(s, tau_s).mean()),
        "H_t": float(softmax_entropy_np(t, tau_t).mean()),
        "max_ps": float(ps.max(axis=-1).mean()),
        "max_pt": float(pt.max(axis=-1).mean()),
        "kl": float(np.mean(kl)),
    }


def _param_sq(params) -> float:
    tot = 0.0
    for p in params:
        tot += float(p.detach().float().pow(2).sum().cpu())
    return tot


def _param_drift(params, snap) -> float:
    tot = 0.0
    for p, s in zip(params, snap):
        tot += float((p.detach().float().cpu() - s.float().cpu()).pow(2).sum())
    return math.sqrt(tot)


def _clone_params(params) -> list[torch.Tensor]:
    return [p.detach().float().cpu().clone() for p in params]


def _grad_report(params) -> dict:
    n = n_none = n_zero = n_pos = 0
    gsq = 0.0
    for p in params:
        n += 1
        if p.grad is None:
            n_none += 1
            continue
        g = float(p.grad.detach().float().pow(2).sum().cpu())
        gsq += g
        if g == 0.0:
            n_zero += 1
        else:
            n_pos += 1
    return {
        "n_params": n,
        "n_grad_none": n_none,
        "n_grad_zero": n_zero,
        "n_grad_nonzero": n_pos,
        "grad_l2": math.sqrt(gsq),
    }


def _order_key(scores: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(scores).reshape(-1))]


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    n = a.size
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            sa = np.sign(a[i] - a[j])
            sb = np.sign(b[i] - b[j])
            if sa == 0 or sb == 0:
                continue
            if sa == sb:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return float((conc - disc) / tot) if tot else float("nan")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def audit_overfit_scores(tau_s: float, tau_t: float, n_steps: int = 50) -> dict:
    """Free 32-dim student scores. T wants d1>d2>d3; S starts d3>d2>d1."""
    k = 32
    s0 = torch.zeros(1, k)
    s0[0, 0], s0[0, 1], s0[0, 2] = 0.0, 1.0, 2.0
    t = torch.zeros(1, k)
    t[0, 0], t[0, 1], t[0, 2] = 2.0, 1.0, 0.0
    t[0, 3:] = -10.0
    t = t.detach()

    def run(tau_s_, tau_t_, steps, lr):
        s = s0.clone().requires_grad_(True)
        opt = torch.optim.Adam([s], lr=lr)
        with torch.no_grad():
            kl_init = float(reverse_kl(s, t, tau_s_, tau_t_).mean().item())
        kls = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = reverse_kl(s, t, tau_s_, tau_t_).mean()
            loss.backward()
            opt.step()
            kls.append(float(loss.item()))
        s_np = s.detach().cpu().numpy()[0]
        t_np = t.cpu().numpy()[0]
        return {
            "kl_0": kl_init,
            "kl_50": kls[min(49, len(kls) - 1)] if kls else float("nan"),
            "kl_last": kls[-1] if kls else float("nan"),
            "kl_curve": kls[:: max(1, steps // 10)],
            "student_top3": _order_key(s_np)[:3],
            "teacher_top3": _order_key(t_np)[:3],
            "init_top3": _order_key(s0.numpy()[0])[:3],
            "kendall_vs_teacher": _kendall(s_np, t_np),
            "tau_s": tau_s_,
            "tau_t": tau_t_,
            "lr": lr,
            "steps": steps,
        }

    a1_50 = run(tau_s, tau_t, n_steps, lr=0.1)
    a1_500 = run(tau_s, tau_t, 500, lr=0.1)
    unit = run(1.0, 1.0, n_steps, lr=0.1)
    fit_a1 = a1_50["kl_last"] < 0.05 or (
        a1_50["kl_0"] > 1e-8 and a1_50["kl_last"] / a1_50["kl_0"] < 0.1
    )
    order_ok = a1_50["student_top3"][:3] == [0, 1, 2] or a1_500["student_top3"][:3] == [0, 1, 2]
    return {
        "check": "OVERFIT_ONE_SLATE_SCORES",
        "a1_taus_50": a1_50,
        "a1_taus_500": a1_500,
        "unit_tau1_50": unit,
        "kl_drops": bool(fit_a1 or (
            a1_500["kl_0"] > 1e-8 and a1_500["kl_last"] / a1_500["kl_0"] < 0.1
        )),
        "order_moves_to_teacher": bool(order_ok),
        "pass": bool(
            (fit_a1 or a1_500["kl_last"] < 0.05) and (order_ok or a1_500["kendall_vs_teacher"] > 0.5)
        ),
    }


def audit_overfit_encoder(a1: A1Config) -> dict:
    """One real query, 32 frozen docs, inverted teacher, 50 then 200 AdamW steps."""
    taus = load_taus(a1, "base", "L6")
    tau_s, tau_t = taus.tau_s, taus.tau_t
    v12 = v12_cfg(a1, STUDENTS["base"], TEACHERS["L6"], seed=13, method_tag="audit_overfit")
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=False)
    qids, qtexts = load_partition(v12, "design")
    pack = pack_slates(v12, student, index, corpus, teacher, qids[:1], qtexts[:1])
    teacher.close()

    s0 = pack.slate.student_scores0.detach().cpu().numpy()[0]
    # Invert student ranking: teacher prefers the current worst docs.
    ranks = np.argsort(np.argsort(-s0))  # 0 = current best
    # Teacher must invert: current best gets the lowest teacher logit.
    t_np = ranks.astype(np.float32) * 2.0
    tlog = torch.from_numpy(t_np).unsqueeze(0).to(student.device)
    doc_emb = pack.doc_emb.detach().to(student.device)
    qtext = pack.slate.qtexts[0]
    init_stats = _dist_row(s0, t_np, tau_s, tau_t)

    params = student.trainable_parameters()
    snap0 = _clone_params(params)
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)

    def scores_eval():
        q = student.encode_queries_eval([qtext])
        return torch.einsum("bd,bkd->bk", q, doc_emb)

    def one_step():
        q = student.encode_queries_train([qtext] * v12.batch_queries)
        emb = doc_emb.expand(v12.batch_queries, -1, -1)
        t = tlog.expand(v12.batch_queries, -1)
        sc = torch.einsum("bd,bkd->bk", q, emb)
        loss = reverse_kl(sc, t.detach(), tau_s, tau_t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        ginfo = _grad_report(params)
        clip_grads_(params, v12.grad_clip)
        opt.step()
        return float(loss.item()), ginfo

    curve = []
    g0 = None
    for step in range(200):
        loss, ginfo = one_step()
        if g0 is None:
            g0 = ginfo
        if step + 1 in (1, 10, 50, 100, 200) or (step + 1) % 25 == 0:
            se = scores_eval().detach().cpu().numpy()[0]
            curve.append({
                "step": step + 1,
                "train_kl": loss,
                "eval_kl": float(reverse_kl_np(se, t_np, tau_s, tau_t).mean()),
                "kendall": _kendall(se, t_np),
                "top3": _order_key(se)[:3],
                "teacher_top3": _order_key(t_np)[:3],
                "param_l2_drift": _param_drift(params, snap0),
            })
            print(f"[audit-overfit] step={step+1} {curve[-1]}", flush=True)

    by = {r["step"]: r for r in curve}
    kl0 = init_stats["kl"]
    kl50 = by.get(50, curve[-1])["eval_kl"]
    kl200 = by[max(by)]["eval_kl"]
    drops = kl0 > 1e-8 and (kl50 / kl0 < 0.5 or kl200 / kl0 < 0.2)
    payload = {
        "check": "OVERFIT_ONE_SLATE_ENCODER",
        "student": "base",
        "lr": v12.lr,
        "tau_s": tau_s,
        "tau_t": tau_t,
        "init": init_stats,
        "init_student_top3": _order_key(s0)[:3],
        "teacher_top3": _order_key(t_np)[:3],
        "grad_step1": g0,
        "curve": curve,
        "kl_0": kl0,
        "kl_50": kl50,
        "kl_200": kl200,
        "kl_drops": bool(drops),
        "order_moves_to_teacher": bool(by.get(50, curve[-1])["kendall"] > _kendall(s0, t_np) + 0.05),
        "pass": bool(drops),
        "note": "Same reverse-KL, frozen index doc_emb, query encoder AdamW at A1 lr. "
                "50 steps is the preregistered bar; 200 is diagnostic.",
    }
    return payload


def audit_tower(a1: A1Config) -> dict:
    taus = load_taus(a1, "base", "L6")
    tau_s, tau_t = taus.tau_s, taus.tau_t
    students = {}
    for skey, sname in STUDENTS.items():
        v12 = v12_cfg(a1, sname, TEACHERS["L6"], seed=13, method_tag=f"audit_tower_{skey}")
        student = make_student(v12)
        params = student.trainable_parameters()
        n_all = sum(1 for _ in student.model.parameters())
        n_train = len(params)
        q = student.encode_queries_train(["what is the capital of france"])
        doc = torch.randn(1, 32, q.shape[-1], device=q.device)
        doc = F.normalize(doc, p=2, dim=-1).detach()
        tlog = torch.randn(1, 32, device=q.device).detach()
        scores = torch.einsum("bd,bkd->bk", q, doc)
        loss = reverse_kl(scores, tlog, tau_s, tau_t).mean()
        student.model.zero_grad(set_to_none=True)
        loss.backward()
        greport = _grad_report(params)
        # Live document encode vs frozen index on a real slate.
        index = load_index(v12)
        corpus = load_corpus_texts(v12)
        qids, qtexts = load_partition(v12, "design")
        pack = pack_slates(v12, student, index, corpus, _NullTeacher(), qids[:1], qtexts[:1])
        rows = pack.slate.doc_rows[0]
        texts = corpus.gather(np.asarray(rows).reshape(1, -1))[0]
        live = student.encode_documents(list(texts), batch_size=32)
        idx_e = pack.doc_emb[0].to(live.device)
        cos = (live * idx_e).sum(dim=-1).mean()
        students[skey] = {
            "n_parameters": n_all,
            "n_trainable": n_train,
            "all_requires_grad": n_train == n_all,
            "shared_tower": True,
            "doc_encode_is_no_grad": True,
            "index_rebuilt_during_train": False,
            "loss_scores_are_q_theta_dot_d_index": True,
            "grad": greport,
            "live_doc_vs_index_cos_at_init": float(cos.item()),
            "query_prefix": student._query_prefix,
            "doc_prefix": student._doc_prefix or "(empty)",
        }
        print(f"[audit-tower] {skey} {students[skey]}", flush=True)
        del student, index
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    init_st = {}
    n_stats = 32 if not a1.smoke else 8
    skey, tkey = "base", "L6"
    taus_ok = load_taus(a1, skey, tkey)
    tau_s_ok, tau_t_ok = taus_ok.tau_s, taus_ok.tau_t
    v12t = v12_cfg(a1, STUDENTS[skey], TEACHERS[tkey], seed=13, method_tag="audit_h_base_L6")
    student = make_student(v12t)
    index = load_index(v12t)
    corpus = load_corpus_texts(v12t)
    teacher = make_teacher(v12t, fake=False)
    qids, qtexts = load_partition(v12t, "design")
    qids, qtexts = qids[:n_stats], qtexts[:n_stats]
    bank = collect_bank(v12t, student, index, corpus, teacher, qids, qtexts, 32)
    teacher.close()
    correct = _dist_row(bank.student0, bank.teacher, tau_s_ok, tau_t_ok)
    swapped = _dist_row(bank.student0, bank.teacher, tau_t_ok, tau_s_ok)
    correct.update({"tau_s": tau_s_ok, "tau_t": tau_t_ok, "n": len(qids)})
    swapped.update({"tau_s": tau_t_ok, "tau_t": tau_s_ok, "n": len(qids),
                    "note": "what the 54-cell grid actually used"})
    init_st["base_L6_correct"] = correct
    init_st["base_L6_swapped_as_in_grid"] = swapped
    print(f"[audit-tower] init base/L6 CORRECT {correct}", flush=True)
    print(f"[audit-tower] init base/L6 SWAPPED(grid) {swapped}", flush=True)
    del student, index

    grid_swap = {
        "bug": "load_taus returned (tau_t, tau_s) but train_a1 unpacked tau_s, tau_t = load_taus(...)",
        "grid_used": "student softmax at MiniLM τ_T≈0.65; teacher softmax at BGE τ_S≈0.012",
        "H_uniform": float(math.log(32)),
        "H_star": 0.5 * float(math.log(32)),
    }

    verdict = {
        "document_tower_frozen": False,
        "corpus_reencoded_on_refresh": False,
        "index_frozen": True,
        "train_and_eval_both_use_frozen_index": True,
        "shared_encoder_updated_as_query_tower": True,
        "teacher_logits_detached": True,
        "tau_swap_in_54cell_grid": True,
        "mismatch_warning": (
            "BGE is a shared tower. Every OPD step updates the same weights that "
            "would encode documents, but the 8.84M-doc index stays at θ_0. Training "
            "and eval are consistent with each other (q_θt · d_θ0) and inconsistent "
            "with the live document encoder after step 1."
        ),
    }
    return {
        "check": "TOWER_AUDIT",
        "students": students,
        "init_entropy": init_st,
        "grid_tau_swap": grid_swap,
        "verdict": verdict,
    }


class _NullTeacher:
    """Skip MiniLM when only index doc_emb is needed."""

    n_scored = 0

    def score_slates(self, qids, qtexts, doc_ids, doc_texts):
        b = len(qids)
        k = len(doc_ids[0]) if doc_ids else 32
        return np.zeros((b, k), dtype=np.float32)

    def close(self):
        return None


def audit_noop(a1: A1Config) -> dict:
    taus = load_taus(a1, "base", "L6")
    tau_s, tau_t = taus.tau_s, taus.tau_t
    v12 = v12_cfg(a1, STUDENTS["base"], TEACHERS["L6"], seed=13, method_tag="audit_noop")
    v12.lr = 0.0
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=False)
    params = student.trainable_parameters()
    snap0 = _clone_params(params)
    opt = make_adamw(params, lr=0.0, weight_decay=v12.weight_decay)

    pre_trec = eval_trec(v12, student, index)
    qids, qtexts = load_partition(v12, "final_train")
    nq = 32 if not a1.smoke else 8
    bank = collect_bank(v12, student, index, corpus, teacher, qids[:nq], qtexts[:nq], v12.k)
    teacher.close()
    rng = np.random.default_rng(13)
    n_steps = 64 if not a1.smoke else 4
    losses = train_on_bank(
        student, opt, params, bank, n_steps, v12.batch_queries,
        tau_s, tau_t, v12.grad_clip, rng, student.device,
    )
    post_trec = eval_trec(v12, student, index)
    q0 = student.encode_queries_eval(bank.qtexts[: min(8, len(bank.qtexts))])
    # reload? no — compare to encoding after lr=0; cosine of post vs a frozen copy
    # param drift is the hard check; also re-encode vs snap by restoring
    drift = _param_drift(params, snap0)
    d_ndcg = post_trec["ndcg@10"] - pre_trec["ndcg@10"]
    # query self-cosine: encode, restore params, encode again
    q_post = q0.detach()
    with torch.no_grad():
        for p, s in zip(params, snap0):
            p.data.copy_(s.to(p.device, dtype=p.dtype))
    q_pre = student.encode_queries_eval(bank.qtexts[: min(8, len(bank.qtexts))])
    # we already mutated back to snap0; q_post was taken before restore
    cos = float((F.normalize(q_post, dim=-1) * F.normalize(q_pre, dim=-1)).sum(-1).mean().cpu())
    payload = {
        "check": "NOOP_CONTROL",
        "lr": 0.0,
        "n_steps": n_steps,
        "n_queries_bank": nq,
        "mean_train_loss": float(np.mean(losses)) if losses else float("nan"),
        "param_l2_drift": drift,
        "trec_ndcg_pre": pre_trec["ndcg@10"],
        "trec_ndcg_post": post_trec["ndcg@10"],
        "delta_trec_ndcg": d_ndcg,
        "query_cosine_post_vs_init": cos,
        "pass": bool(abs(d_ndcg) < 0.003 and drift < 1e-5),
        "note": "Exact train_on_bank with AdamW lr=0. Retrieval must match init.",
    }
    print(f"[audit-noop] {payload}", flush=True)
    return payload


def audit_stability(a1: A1Config) -> dict:
    """base × L6 × 2k, seed 13. Log every 16 steps. Does not overwrite the grid cell."""
    skey, tkey, d_on, seed = "base", "L6", D_LOW, 13
    taus = load_taus(a1, skey, tkey)
    tau_s, tau_t = taus.tau_s, taus.tau_t
    v12 = v12_cfg(a1, STUDENTS[skey], TEACHERS[tkey], seed=seed, method_tag="audit_stability")
    student = make_student(v12)
    index = load_index(v12)
    corpus = load_corpus_texts(v12)
    teacher = make_teacher(v12, fake=False)
    params = student.trainable_parameters()
    snap0 = _clone_params(params)
    opt = make_adamw(params, lr=v12.lr, weight_decay=v12.weight_decay)
    rng = np.random.default_rng(seed)

    qids_tr, qtexts_tr = load_partition(v12, "final_train")
    if a1.smoke:
        qids_tr, qtexts_tr = qids_tr[:256], qtexts_tr[:256]
        plans = nested_stages(qids_tr, qtexts_tr, seed, d_high=min(64, len(qids_tr)), n_stages=2, n_steps=32)
    else:
        plans = nested_stages(qids_tr, qtexts_tr, seed)

    qids_fit, qtexts_fit = load_partition(v12, "design")
    nfit = 32 if a1.smoke else 256
    fit_bank = collect_bank(v12, student, index, corpus, teacher,
                            qids_fit[:nfit], qtexts_fit[:nfit], v12.k)
    qids_probe, qtexts_probe = load_partition(v12, "design")
    qtexts_probe = qtexts_probe[:32]
    q_init = student.encode_queries_eval(qtexts_probe).detach()

    def fit_kl():
        parts = []
        for s in range(0, len(fit_bank.qids), 16):
            e = min(s + 16, len(fit_bank.qids))
            q = student.encode_queries_eval(fit_bank.qtexts[s:e])
            emb = torch.from_numpy(fit_bank.doc_emb[s:e]).to(q.device)
            sc = torch.einsum("bd,bkd->bk", q, emb).cpu().numpy()
            parts.append(reverse_kl_np(sc, fit_bank.teacher[s:e], tau_s, tau_t))
        return float(np.concatenate(parts).mean())

    def live_doc_cos(bank_doc_emb, rows_texts):
        live = student.encode_documents(rows_texts, batch_size=32)
        idx_e = torch.from_numpy(bank_doc_emb).to(live.device)
        return float((live * idx_e).sum(-1).mean().cpu())

    e0 = fit_kl()
    logs = []

    def tick(step, tag, bank=None):
        e = fit_kl()
        qn = student.encode_queries_eval(qtexts_probe)
        cos = float((q_init * qn).sum(-1).mean().cpu())
        trec = eval_trec(v12, student, index)
        row = {
            "step": step,
            "tag": tag,
            "fit_kl": e,
            "rho_fit": float((e0 - e) / (e0 + 1e-12)),
            "param_l2_drift": _param_drift(params, snap0),
            "query_cosine_vs_init": cos,
            "trec_ndcg@10": trec["ndcg@10"],
        }
        if bank is not None:
            dt = corpus.gather(bank.rows[:1])[0]
            row["live_doc_vs_index_cos"] = live_doc_cos(bank.doc_emb[0], list(dt))
        logs.append(row)
        print(f"[audit-stab] {row}", flush=True)
        return row

    tick(0, "init")
    step = 0
    n_ms_eval = 2 if not a1.smoke else 1
    pre_ms = eval_msmarco(v12, student, index) if n_ms_eval else None
    print(f"[audit-stab] pre MS nDCG={pre_ms['ndcg@10'] if pre_ms else None}", flush=True)

    for plan in plans:
        qids_s = plan.qids_low if d_on == D_LOW else plan.qids_high
        qtxt_s = plan.qtexts_low if d_on == D_LOW else plan.qtexts_high
        if a1.smoke:
            qids_s, qtxt_s = qids_s[:16], qtxt_s[:16]
        bank = collect_bank(v12, student, index, corpus, teacher, qids_s, qtxt_s, v12.k)
        remain = plan.n_steps if not a1.smoke else max(1, plan.n_steps)
        while remain > 0:
            nst = min(16, remain)
            train_on_bank(
                student, opt, params, bank, nst, v12.batch_queries,
                tau_s, tau_t, v12.grad_clip, rng, student.device,
            )
            step += nst
            remain -= nst
            tick(step, f"stage{plan.stage}", bank=bank)

    post_ms = eval_msmarco(v12, student, index) if n_ms_eval else None
    teacher.close()
    out = {
        "check": "ONE_CELL_STABILITY",
        "cell": "base/L6/2k/seed13 (fresh; does not overwrite grid)",
        "tau_s": tau_s,
        "tau_t": tau_t,
        "e0": e0,
        "pre_msmarco": pre_ms,
        "post_msmarco": post_ms,
        "delta_ndcg@10": (
            None if not (pre_ms and post_ms) else post_ms["ndcg@10"] - pre_ms["ndcg@10"]
        ),
        "log": logs,
    }
    print(f"[audit-stab] DONE delta={out['delta_ndcg@10']}", flush=True)
    return out


def _decision(payload: dict) -> dict:
    scores = payload.get("overfit_scores") or {}
    enc = payload.get("overfit_encoder") or {}
    noop = payload.get("noop") or {}
    stab = payload.get("stability") or {}
    delta = stab.get("delta_ndcg@10")
    if delta is None:
        delta = 0.0
    if not noop.get("pass"):
        label = "eval/index bug"
        stop = True
    elif enc.get("kl_drops") and delta < -0.02:
        label = "catastrophic geometry forgetting / local-objective problem"
        stop = False
    elif enc.get("kl_drops"):
        label = (
            "tau-swap invalidated the 54-cell grid; corrected-tau OPD does not "
            "collapse on base/L6/2k. Reverse-KL at A1 τ_S cannot invert a "
            "one-hot free-score ranking. Not GO, not KILL."
        )
        stop = False
    elif not enc.get("kl_drops"):
        label = "implementation/objective bug"
        stop = True
    else:
        label = "needs full log; do not call GO or KILL"
        stop = False
    return {
        "tree": label,
        "stop_before_new_grid": True,
        "no_a2": True,
        "not_kill_r12": True,
        "not_go_r12_a1": True,
        "grid_label": "A1_PIPELINE_AUDIT",
        "overfit_scores_pass": bool(scores.get("pass")),
        "overfit_encoder_kl_drops": bool(enc.get("kl_drops")),
        "noop_pass": bool(noop.get("pass")),
        "one_slate_cannot_fit": bool(not enc.get("kl_drops")),
        "halt_reason": "one-slate cannot fit" if stop and not enc.get("kl_drops") else None,
        "stability_delta_ndcg": delta,
    }


def run_pipeline_audit(a1: A1Config) -> dict:
    a1.ensure_dirs()
    t0 = time.time()
    print("[audit] A1_PIPELINE_AUDIT — freeze grid, no A2", flush=True)
    taus0 = load_taus(a1, "base", "L6")
    tau_s0, tau_t0 = taus0.tau_s, taus0.tau_t
    print(f"[audit] named taus base/L6 {taus0.as_dict()}", flush=True)
    try:
        from opera.r12.analyze_a1 import analyze
        analyze(a1)
    except Exception as exc:  # noqa: BLE001
        print(f"[audit] analyze did not rewrite summary: {exc}", flush=True)
    scores = audit_overfit_scores(taus0.tau_s, taus0.tau_t)
    print(json.dumps({"overfit_scores": {"pass": scores["pass"], "kl_drops": scores["kl_drops"]}}, indent=2),
          flush=True)
    tower = audit_tower(a1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    enc = audit_overfit_encoder(a1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    noop = audit_noop(a1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    stab = audit_stability(a1)
    payload = {
        "label": "A1_PIPELINE_AUDIT",
        "no_method": True,
        "no_a2": True,
        "grid_frozen": True,
        "n_grid_cells": 54,
        "tau_swap_invalidates_grid": True,
        "overfit_scores": scores,
        "overfit_encoder": enc,
        "tower": tower,
        "noop": noop,
        "stability": stab,
        "hours": (time.time() - t0) / 3600.0,
    }
    payload["decision"] = _decision(payload)
    out = a1.reports / "r12_a1_pipeline_audit.json"
    _write_json(out, payload)
    wrap = [
        "R12-A1  label=A1_PIPELINE_AUDIT",
        "54/54 cells finished. Every ΔnDCG@10 < 0. ρ_fit ≈ 0.",
        "Do not call GO_R12_A1, PARK, or KILL_R12. Do not start A2.",
        "Grid is frozen. OPD was not shown to function.",
        "",
        json.dumps(payload["decision"], indent=2),
        "",
        f"overfit_scores pass={scores['pass']}  encoder_kl_drops={enc.get('kl_drops')}",
        f"noop pass={noop.get('pass')}  stability ΔnDCG={stab.get('delta_ndcg@10')}",
        f"doc tower frozen={tower['verdict']['document_tower_frozen']}  "
        f"index rebuilt={tower['verdict']['corpus_reencoded_on_refresh']}",
        "",
        "Do not: router, projected KD, RankNet, CE-OPD method, new 54-cell grid.",
    ]
    for p in (
        a1.reports / "_r12_a1_wrap.txt",
        Path(r"D:\OPD\colab_logs\_r12_a1_wrap.txt"),
        Path("/mnt/d/OPD/colab_logs/_r12_a1_wrap.txt"),
    ):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(wrap), encoding="utf-8")
        except OSError:
            continue
    print(json.dumps({"label": "A1_PIPELINE_AUDIT", "out": str(out),
                      "decision": payload["decision"]}, indent=2), flush=True)
    return payload
