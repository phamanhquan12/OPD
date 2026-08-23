"""V12 training loop: common-harness arms. No qrels, no SFT, no Jacobian oracle."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from opera.v12.config import V12Config, git_commit
from opera.v12.data import load_corpus_texts, load_partition
from opera.v12.engine import (
    choose_weights,
    opd_loss,
    pack_slates,
    slate_diagnostics,
    train_scores,
    virtual_branch,
)
from opera.v12.index import load_index
from opera.v12.student import make_student
from opera.v12.teacher_cache import make_teacher
from opera.v12.virtual_optim import clip_grads_, make_adamw


def load_taus(cfg: V12Config) -> tuple[float, float]:
    if cfg.tau_t and cfg.tau_s:
        return float(cfg.tau_t), float(cfg.tau_s)
    path = cfg.data_dir / f"tau_{cfg.pair_name}.json"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run: python -m opera.v12 calibrate --root {cfg.root}"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return float(raw["tau_t"]), float(raw["tau_s"])


def capture_rng() -> dict:
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        st["cuda"] = [t.cpu() for t in torch.cuda.get_rng_state_all()]
    return st


def restore_rng(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if torch.cuda.is_available() and st.get("cuda"):
        torch.cuda.set_rng_state_all([t for t in st["cuda"]])


def save_checkpoint(cfg: V12Config, student: QueryEncoder, opt, step: int,
                    order: np.ndarray, cursor: int, extra: dict) -> Path:
    cd = cfg.run_dir / "ckpt" / f"step_{step:06d}"
    cd.mkdir(parents=True, exist_ok=True)
    student.save(cd / "student")
    payload = {
        "step": step,
        "order": order,
        "cursor": cursor,
        "opt": opt.state_dict(),
        "rng": capture_rng(),
        "arm": cfg.arm,
        "git_commit": git_commit(),
        "tau_t": extra.get("tau_t"),
        "tau_s": extra.get("tau_s"),
        "pair_name": cfg.pair_name,
        "seed": cfg.seed,
    }
    torch.save(payload, cd / "trainer.pt")
    (cd / "meta.json").write_text(json.dumps({
        "step": step, "arm": cfg.arm, "git_commit": git_commit(),
        "seed": cfg.seed, "pair_name": cfg.pair_name,
    }, indent=2), encoding="utf-8")
    return cd


def load_checkpoint(path: Path, student: QueryEncoder, opt) -> dict:
    student.load(path / "student")
    payload = torch.load(path / "trainer.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(payload["opt"])
    restore_rng(payload["rng"])
    return payload


def _write_branches(path: Path, branches: list[dict]) -> None:
    df = pd.DataFrame(branches)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df.to_csv(path.with_suffix(".csv"), index=False)


def _read_branches(path: Path) -> list[dict]:
    if path.exists():
        try:
            return pd.read_parquet(path).to_dict("records")
        except Exception:
            pass
    csvp = path.with_suffix(".csv")
    if csvp.exists():
        return pd.read_csv(csvp).to_dict("records")
    return []


def append_csv(path: Path, row: dict) -> None:
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def write_budget(path: Path, budget: dict) -> None:
    path.write_text(json.dumps(budget, indent=2), encoding="utf-8")


def next_batch(order: np.ndarray, cursor: int, n_take: int, rng: np.random.Generator):
    if cursor + n_take > len(order):
        order = rng.permutation(len(order))
        cursor = 0
    idx = order[cursor:cursor + n_take]
    return order, cursor + n_take, idx


def run_train(cfg: V12Config) -> None:
    if cfg.fake_teacher and cfg.arm not in ("vanilla", "static", "csr"):
        print("[v12] fake teacher allowed only for infrastructure smoke", flush=True)
    cfg.ensure_dirs()
    cfg.save()
    tau_t, tau_s = load_taus(cfg)
    cfg.tau_t, cfg.tau_s = tau_t, tau_s

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    student = make_student(cfg)
    index = load_index(cfg)
    corpus = load_corpus_texts(cfg)
    teacher = make_teacher(cfg, fake=cfg.fake_teacher)
    params = student.trainable_parameters()
    opt = make_adamw(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    split = "final_train"
    qids, qtexts = load_partition(cfg, split)
    n_q = len(qids)
    print(f"[v12-train] arm={cfg.arm} n_queries={n_q} k={cfg.k} n={cfg.n} "
          f"tau_t={tau_t:.6f} tau_s={tau_s:.6f} device={cfg.compute_device}", flush=True)

    step = 0
    cursor = 0
    order = rng.permutation(n_q)
    t_start = time.time()
    budget = {
        "train_s": 0.0, "retrieval_s": 0.0, "teacher_s": 0.0,
        "virtual_s": 0.0, "teacher_pairs": 0, "gpu_hours": 0.0,
        "peak_vram_gb": 0.0, "git_commit": git_commit(),
    }
    static_packs = None
    if cfg.arm == "static":
        static_packs = _mine_static(cfg, student, index, corpus, teacher, qids, qtexts)

    if cfg.resume:
        payload = load_checkpoint(Path(cfg.resume), student, opt)
        step = int(payload["step"])
        order = payload["order"]
        cursor = int(payload["cursor"])
        print(f"[v12-train] resumed step={step} cursor={cursor}", flush=True)

    metrics_path = cfg.run_dir / "metrics.csv"
    branch_path = cfg.run_dir / "branchlog.parquet"
    branches = _read_branches(branch_path)

    save_checkpoint(cfg, student, opt, step, order, cursor, {"tau_t": tau_t, "tau_s": tau_s})

    while step < cfg.steps:
        t_step = time.time()
        order, cursor, idx = next_batch(order, cursor, cfg.batch_queries, rng)
        bqids = [qids[i] for i in idx]
        btxt = [qtexts[i] for i in idx]
        mid = cfg.split_a
        a_ids, a_txt = bqids[:mid], btxt[:mid]
        b_ids, b_txt = bqids[mid:], btxt[mid:]

        t0 = time.time()
        if cfg.arm == "static":
            pack_a = _static_subpack(static_packs, idx[:mid], a_ids, a_txt, student, index, cfg.n)
            pack_b = _static_subpack(static_packs, idx[mid:], b_ids, b_txt, student, index, cfg.n)
        else:
            pack_a = pack_slates(cfg, student, index, corpus, teacher, a_ids, a_txt)
            pack_b = pack_slates(cfg, student, index, corpus, teacher, b_ids, b_txt)
        budget["retrieval_s"] += time.time() - t0
        budget["teacher_s"] = teacher.forward_s
        budget["teacher_pairs"] = teacher.n_scored + teacher.cache.stats()["hits"]

        row = {
            "step": step + 1, "arm": cfg.arm, "seed": cfg.seed,
            "loss": None, "w_a": 0.5, "w_b": 0.5,
            "rho_ab": float("nan"), "rho_ba": float("nan"),
            "delta_l_a": float("nan"), "delta_l_b": float("nan"),
        }
        row.update({f"a_{k}": v for k, v in slate_diagnostics(pack_a, tau_s, tau_t).items()})

        do_virtual = cfg.arm in ("csr", "csr_veto", "local_abs", "permuted")
        alpha_a = alpha_b = rho_ab = rho_ba = float("nan")
        if do_virtual:
            tv = time.time()
            va = virtual_branch(cfg, student, opt, pack_a, pack_b, tau_s, tau_t)
            vb = virtual_branch(cfg, student, opt, pack_b, pack_a, tau_s, tau_t)
            budget["virtual_s"] += time.time() - tv
            rho_ab, rho_ba = va["rho_probe"], vb["rho_probe"]
            alpha_a, alpha_b = va["alpha_source"], vb["alpha_source"]
            w_a, w_b, extra = choose_weights(
                cfg.arm, rho_ab, rho_ba, alpha_a, alpha_b, cfg.tau_rho, rng
            )
            row.update({
                "w_a": w_a, "w_b": w_b, "rho_ab": rho_ab, "rho_ba": rho_ba,
                "delta_l_a": va["delta_l_local"], "delta_l_b": vb["delta_l_local"],
                "alpha_a": alpha_a, "alpha_b": alpha_b,
                "grad_norm_a": va["grad_norm"], "update_norm_a": va["update_norm"],
                **extra,
            })
            branches.append({
                "step": step + 1, "rho_ab": rho_ab, "rho_ba": rho_ba,
                "delta_l_a": va["delta_l_local"], "delta_l_b": vb["delta_l_local"],
                "kl_a": row["a_kl_mean"], "n_inv_a": row["a_n_inversions_mean"],
                "empty_inv_b": pack_b.slate.empty_inv_frac,
            })
        else:
            w_a = w_b = 0.5

        skip = cfg.arm == "csr_veto" and not (
            np.isfinite(rho_ab) and np.isfinite(rho_ba) and max(rho_ab, rho_ba) > 0
        )
        opt.zero_grad(set_to_none=True)
        if not skip:
            l_a = opd_loss(train_scores(student, pack_a), pack_a, tau_s, tau_t)
            l_b = opd_loss(train_scores(student, pack_b), pack_b, tau_s, tau_t)
            loss = (w_a * l_a + w_b * l_b) if do_virtual else 0.5 * (l_a + l_b)
            loss.backward()
            clip_grads_(params, cfg.grad_clip)
            opt.step()
            row["loss"] = float(loss.item())
        else:
            row["loss"] = 0.0
            row["veto_skip"] = 1

        step += 1
        budget["train_s"] += time.time() - t_step
        if torch.cuda.is_available():
            budget["peak_vram_gb"] = max(
                budget["peak_vram_gb"], torch.cuda.max_memory_allocated() / 1e9
            )
        budget["gpu_hours"] = (time.time() - t_start) / 3600.0
        budget["teacher_cache"] = teacher.cache.stats()
        append_csv(metrics_path, row)
        if step % 10 == 0 or step == cfg.steps:
            print(f"[v12-train] step={step}/{cfg.steps} loss={row['loss']} "
                  f"rho_ab={row['rho_ab']:.4f} w_a={row['w_a']:.3f}", flush=True)
        if step % cfg.checkpoint_every == 0 or step == cfg.steps:
            save_checkpoint(cfg, student, opt, step, order, cursor,
                            {"tau_t": tau_t, "tau_s": tau_s})
            write_budget(cfg.run_dir / "budget.json", budget)
            if branches:
                _write_branches(branch_path, branches)

    teacher.close()
    write_budget(cfg.run_dir / "budget.json", budget)
    print(f"[v12-train] DONE arm={cfg.arm} steps={step} hours={budget['gpu_hours']:.3f}",
          flush=True)


def _mine_static(cfg, student, index, corpus, teacher, qids, qtexts):
    path = cfg.run_dir / "static_support.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {"rows": z["rows"], "logits": z["logits"]}
    print("[v12-train] mining static support at θ0 (eval, no_grad)", flush=True)
    rows_all, logits_all = [], []
    bs = cfg.batch_queries
    for s in range(0, len(qids), bs):
        pack = pack_slates(cfg, student, index, corpus, teacher,
                           qids[s:s + bs], qtexts[s:s + bs])
        rows_all.append(pack.slate.doc_rows)
        logits_all.append(pack.slate.teacher_logits.cpu().numpy())
        if s % (bs * 20) == 0:
            print(f"[v12-train] static mine {min(s+bs, len(qids))}/{len(qids)}", flush=True)
    rows = np.concatenate(rows_all, 0)
    logits = np.concatenate(logits_all, 0)
    np.savez(path, rows=rows, logits=logits)
    return {"rows": rows, "logits": logits}


def _static_subpack(static, idx, qids, qtexts, student, index, n):
    from opera.v12.engine import SlatePack
    from opera.v12.routability import freeze_slate
    rows = static["rows"][np.asarray(idx)]
    logits = torch.from_numpy(static["logits"][np.asarray(idx)])
    doc_ids = [[index.ids[int(j)] for j in r] for r in rows]
    q = student.encode_queries_eval(qtexts)
    doc_emb = index.doc_emb(rows).to(q.device)
    scores = torch.einsum("bd,bkd->bk", q, doc_emb)
    slate = freeze_slate(qids, qtexts, rows, doc_ids, logits.to(q.device), scores, n)
    return SlatePack(slate=slate, doc_emb=doc_emb.detach())
