from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--shadow2", action="store_true", default=False)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    print("== header ==")
    print("runs", len(payload["results"]))
    print("eval_queries", payload.get("eval_queries"), "split", payload.get("eval_split"))
    print("shadow2_queries", payload.get("shadow2_queries"))
    print("candidate_retrieval", payload.get("candidate_retrieval"))
    print("ann_recall_probe", payload.get("ann_recall_probe"))
    config = payload.get("config", {})
    print("device", config.get("device"), "seeds", config.get("seeds"), "epochs", config.get("epochs"))
    print("train_queries", payload.get("train_queries"), "internal", payload.get("internal_validation_queries"))
    print("== arms ==")
    for row in payload["results"]:
        shadow2 = row.get("shadow2")
        line = (
            f"{row['arm']:>22} seed {row['seed']:>2} "
            f"ndcg@10 {row['metrics']['ndcg@10']:.4f} "
            f"rec@100 {row['metrics']['recall@100']:.4f} "
            f"mrr@10 {row['metrics']['mrr@10']:.4f}"
        )
        if args.shadow2 and shadow2:
            line += (
                f" | shadow2 ndcg@10 {shadow2['metrics']['ndcg@10']:.4f} "
                f"rec@100 {shadow2['metrics']['recall@100']:.4f}"
            )
        mech = row["candidate_mechanism"]
        line += (
            f" | age={mech.get('candidate_age')} "
            f"src={mech.get('source_counts')} "
            f"npos={mech.get('natural_positive_rate')} "
            f"cov={mech.get('mean_judged_candidate_coverage')} "
            f"teach={row['teacher_budget']['logical_pairs']} "
            f"misses={row['teacher_budget']['new_cache_misses']}"
        )
        if mech.get("exploration_on_policy_fraction") is not None:
            line += f" onpol={mech['exploration_on_policy_fraction']:.3f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())