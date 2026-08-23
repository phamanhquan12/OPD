"""Colab-safe CLI. Every path is --root / V12_ROOT. No /home/tensara defaults."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from opera.v12.config import (
    H1_EPISODES_PER_CKPT,
    H1_SMOKE_EPISODES,
    add_common_args,
    config_from_args,
)
from opera.v12.theory import all_propositions
from opera.v12.virtual_optim import (
    VIRTUAL_ADAMW_ATOL,
    assert_close,
    clone_adamw_step,
    functional_step_from_live,
    make_adamw,
)


def _cfg(ns):
    return config_from_args(ns)


def cmd_prepare_data(ns):
    from opera.v12.data import prepare_full_corpus, prepare_partitions
    cfg = _cfg(ns)
    cfg.ensure_dirs()
    prepare_full_corpus(cfg)
    prepare_partitions(cfg)
    print("[v12] prepare-data done", flush=True)


def cmd_build_index(ns):
    from opera.v12.index import build_index
    from opera.v12.student import make_student
    cfg = _cfg(ns)
    student = make_student(cfg)
    build_index(cfg, student)
    print("[v12] build-index done", flush=True)


def cmd_calibrate(ns):
    from opera.v12.hypothesis import run_calibrate
    run_calibrate(_cfg(ns))


def cmd_headroom(ns):
    from opera.v12.hypothesis import run_headroom
    run_headroom(_cfg(ns))


def cmd_test_virtual(ns):
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    m = nn.Linear(16, 8)
    opt = make_adamw(list(m.parameters()), lr=1e-5, weight_decay=0.01)
    x = torch.randn(4, 16)
    y = torch.randn(4, 8)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x) - y) ** 2).mean()
        loss.backward()
        params = list(m.parameters())
        func = functional_step_from_live(params, opt, clip_norm=1.0)
        clone = clone_adamw_step(m, opt, loss, clip_norm=1.0)
        err = assert_close(func, clone, atol=VIRTUAL_ADAMW_ATOL)
        # commit the clone-equivalent functional step onto the live module via real opt
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        print(f"[v12] virtual AdamW vs clone max_abs={err:.3e} PASS", flush=True)
    print("[v12] test-virtual-adamw PASS", flush=True)


def cmd_test_theory(ns):
    props = all_propositions()
    for k, v in props.items():
        holds = v.get("holds", True)
        print(f"[v12] {k} holds={holds} {v.get('statement', '')}", flush=True)
        if holds is False:
            raise SystemExit(f"proposition failed: {k}")
    print("[v12] theory PASS", flush=True)


def cmd_smoke(ns):
    from opera.v12.data import prepare_full_corpus, prepare_partitions
    from opera.v12.index import build_index
    from opera.v12.student import make_student
    from opera.v12.hypothesis import run_calibrate
    from opera.v12.train import run_train
    cfg = _cfg(ns)
    cfg.fake_teacher = True
    cfg.arm = "vanilla"
    cfg.steps = min(cfg.steps, 50)
    if not cfg.max_docs:
        cfg.max_docs = 2000
    if not cfg.max_queries:
        cfg.max_queries = 128
    cfg.batch_queries = min(cfg.batch_queries, 16)
    cfg.split_a = cfg.batch_queries // 2
    cfg.split_b = cfg.batch_queries - cfg.split_a
    cfg.checkpoint_every = max(cfg.steps, 1)
    cfg.method_tag = "smoke_vanilla"
    cfg.validate()
    print("[v12] smoke uses FakeTeacher + tiny corpus; not H1-valid", flush=True)
    prepare_full_corpus(cfg)
    prepare_partitions(cfg)
    student = make_student(cfg)
    build_index(cfg, student)
    run_calibrate(cfg)
    run_train(cfg)
    print("[v12] smoke done", flush=True)


def cmd_train(ns):
    from opera.v12.train import run_train
    run_train(_cfg(ns))


def cmd_h1(ns):
    from opera.v12.hypothesis import analyze_h1, collect_h1, default_h1_ckpts
    cfg = _cfg(ns)
    n_ep = ns.episodes or (H1_SMOKE_EPISODES if ns.init_only else H1_EPISODES_PER_CKPT)
    paths = []
    if ns.init_only:
        paths.append(collect_h1(cfg, None, n_ep, "theta0"))
    else:
        for tag, ck in default_h1_ckpts(cfg):
            if tag != "theta0" and ck is None:
                print(f"[v12-h1] skip {tag}: checkpoint missing (train vanilla first)", flush=True)
                continue
            paths.append(collect_h1(cfg, ck, n_ep, tag))
    if not paths:
        raise SystemExit("no H1 episodes collected")
    out = analyze_h1(paths, seed=cfg.seed)
    dest = cfg.root_path / "runs" / "h1_summary.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")


def cmd_h2(ns):
    from opera.v12.hypothesis import analyze_h2, collect_h2
    cfg = _cfg(ns)
    ckpt = Path(ns.ckpt) if ns.ckpt else None
    path = collect_h2(cfg, ckpt, ns.episodes or 128, ns.tag or "h2")
    out = analyze_h2(path)
    path.with_suffix(".summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def cmd_eval(ns):
    from opera.v12.evaluate import run_eval
    run_eval(_cfg(ns), ckpt=ns.ckpt, name=ns.name)


def cmd_test(ns):
    cmd_test_virtual(ns)
    cmd_test_theory(ns)
    import unittest
    loader = unittest.TestLoader()
    suite = loader.discover(str(Path(__file__).parent / "tests"), pattern="test_*.py")
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="opera.v12", description="CSR-OPD / V12")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        add_common_args(p)
        return p

    add("prepare-data", "Download MS MARCO corpus and write query partitions")
    add("build-index", "Encode frozen document index")
    add("calibrate", "Fit τ_T and τ_S on the design split")
    add("headroom", "Stage-1 teacher headroom gate")
    add("test-virtual-adamw", "Functional AdamW vs clone reference")
    add("test-theory", "Execute Propositions 1–4 checks")
    p_smoke = add("smoke", "50-step FakeTeacher infrastructure smoke")
    p_smoke.set_defaults(steps=50, fake_teacher=True)
    p_tr = add("train", "Train a common-harness arm")
    p_h1 = add("h1", "Collect and analyze H1 episodes")
    p_h1.add_argument("--init-only", action="store_true")
    p_h1.add_argument("--episodes", type=int, default=0)
    p_h2 = add("h2", "Collect and analyze H2 episodes")
    p_h2.add_argument("--ckpt", default="")
    p_h2.add_argument("--episodes", type=int, default=128)
    p_h2.add_argument("--tag", default="h2")
    p_ev = add("eval", "Frozen-index MS MARCO / TREC DL / BEIR eval")
    p_ev.add_argument("--ckpt", default="")
    p_ev.add_argument("--name", default="")
    add("test", "Run unit tests + virtual AdamW + theory")

    ns = ap.parse_args(argv)
    cmds = {
        "prepare-data": cmd_prepare_data,
        "build-index": cmd_build_index,
        "calibrate": cmd_calibrate,
        "headroom": cmd_headroom,
        "test-virtual-adamw": cmd_test_virtual,
        "test-theory": cmd_test_theory,
        "smoke": cmd_smoke,
        "train": cmd_train,
        "h1": cmd_h1,
        "h2": cmd_h2,
        "eval": cmd_eval,
        "test": cmd_test,
    }
    cmds[ns.cmd](ns)


if __name__ == "__main__":
    main()
