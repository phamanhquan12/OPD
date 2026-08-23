from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import ndcg_at_k, recall_at_k
from .stats import paired_crossed_bootstrap


FROZEN_SEEDS = (13, 17, 23, 29, 31)
FROZEN_ARMS = (
    "baseline",
    "dynamic_nokd",
    "static_diverse_kd",
    "fresh_current_kd",
)
SELECTION_SEED = 20260812
UPDATE_COUNT = 384
INTERNAL_COUNT = 128
SHADOW_START = 512
SHADOW_END = 1024
SHADOW_COUNT = 512
BOOTSTRAP_REPLICATES = 50_000
BOOTSTRAP_SEED = 20260812
CONFIDENCE = 0.95
MINIMUM_EFFECT = 0.005
NONINFERIORITY_MARGIN = -0.005


@dataclass(frozen=True)
class ShadowConfig:
    dataset_root: str
    pilot_config: str
    calibration_split_manifest: str
    calibration_manifest: str
    protocol_path: str
    checkpoint_dir: str
    output_dir: str
    device: str = "cuda"
    seeds: tuple[int, ...] = FROZEN_SEEDS
    arms: tuple[str, ...] = FROZEN_ARMS
    selection_seed: int = SELECTION_SEED
    update_count: int = UPDATE_COUNT
    internal_count: int = INTERNAL_COUNT
    shadow_start: int = SHADOW_START
    shadow_end: int = SHADOW_END
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES
    bootstrap_seed: int = BOOTSTRAP_SEED
    confidence: float = CONFIDENCE
    minimum_effect: float = MINIMUM_EFFECT
    noninferiority_margin: float = NONINFERIORITY_MARGIN

    @classmethod
    def from_json(cls, path: str | Path) -> "ShadowConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if "seeds" in values:
            values["seeds"] = tuple(int(value) for value in values["seeds"])
        if "arms" in values:
            values["arms"] = tuple(str(value) for value in values["arms"])
        return cls(**values)

    def validate(self) -> None:
        expected = {
            "seeds": (self.seeds, FROZEN_SEEDS),
            "arms": (self.arms, FROZEN_ARMS),
            "selection_seed": (self.selection_seed, SELECTION_SEED),
            "update_count": (self.update_count, UPDATE_COUNT),
            "internal_count": (self.internal_count, INTERNAL_COUNT),
            "shadow_start": (self.shadow_start, SHADOW_START),
            "shadow_end": (self.shadow_end, SHADOW_END),
            "bootstrap_replicates": (
                self.bootstrap_replicates,
                BOOTSTRAP_REPLICATES,
            ),
            "bootstrap_seed": (self.bootstrap_seed, BOOTSTRAP_SEED),
            "confidence": (self.confidence, CONFIDENCE),
            "minimum_effect": (self.minimum_effect, MINIMUM_EFFECT),
            "noninferiority_margin": (
                self.noninferiority_margin,
                NONINFERIORITY_MARGIN,
            ),
        }
        mismatches = {
            key: {"configured": actual, "required": required}
            for key, (actual, required) in expected.items()
            if actual != required
        }
        if mismatches:
            raise ValueError(f"Shadow protocol constants changed: {mismatches}")
        if self.shadow_end - self.shadow_start != SHADOW_COUNT:
            raise ValueError("Shadow slice must contain exactly 512 queries")
        for field in (
            "dataset_root",
            "pilot_config",
            "calibration_split_manifest",
            "calibration_manifest",
            "protocol_path",
            "checkpoint_dir",
        ):
            if not Path(getattr(self, field)).exists():
                raise FileNotFoundError(f"Missing frozen input: {getattr(self, field)}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: str | Path) -> str:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a model directory: {root}")
    digest = hashlib.sha256()
    files = sorted(candidate for candidate in root.rglob("*") if candidate.is_file())
    if not files:
        raise ValueError(f"Empty model directory: {root}")
    for file_path in files:
        relative = file_path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def sha256_lines(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _read_train_ids_only(qrels_path: Path) -> list[str]:
    query_ids: set[str] = set()
    with qrels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected train qrels header: {reader.fieldnames}")
        for row in reader:
            if float(row["score"]) > 0:
                query_ids.add(str(row["query-id"]))
    return sorted(query_ids)


def fixed_partitions(train_ids: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    canonical = sorted(str(query_id) for query_id in train_ids)
    if len(canonical) < SHADOW_END:
        raise ValueError("Fewer than 1,024 canonical train query IDs")
    if len(set(canonical)) != len(canonical):
        raise ValueError("Duplicate canonical train query IDs")
    rng = np.random.default_rng(SELECTION_SEED)
    ordered = np.asarray(canonical)[rng.permutation(len(canonical))].tolist()
    update = [str(value) for value in ordered[:UPDATE_COUNT]]
    internal = [
        str(value) for value in ordered[UPDATE_COUNT : UPDATE_COUNT + INTERNAL_COUNT]
    ]
    shadow = [str(value) for value in ordered[SHADOW_START:SHADOW_END]]
    if (
        set(update) & set(internal)
        or set(update) & set(shadow)
        or set(internal) & set(shadow)
        or len(shadow) != SHADOW_COUNT
    ):
        raise AssertionError("Frozen partitions are not disjoint and fixed-width")
    return update, internal, shadow


def _artifact(path: Path, *, kind: str = "file") -> dict[str, str]:
    digest = sha256_tree(path) if kind == "tree" else sha256_file(path)
    return {"path": str(path), "kind": kind, "sha256": digest}


def _verify_artifact(record: Mapping[str, Any]) -> None:
    path = Path(str(record["path"]))
    actual = (
        sha256_tree(path)
        if record.get("kind") == "tree"
        else sha256_file(path)
    )
    if actual != record.get("sha256"):
        raise ValueError(f"Frozen artifact hash mismatch: {path}")


def freeze_shadow_manifest(
    config: ShadowConfig,
    *,
    config_path: str | Path,
    source_root: str | Path,
) -> dict[str, Any]:
    """Freeze query/checkpoint/provenance hashes without computing a ranking."""

    config.validate()
    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing non-empty shadow output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    pilot_config_path = Path(config.pilot_config)
    pilot = json.loads(pilot_config_path.read_text(encoding="utf-8"))
    if pilot.get("eval_split") != "dev":
        raise ValueError("Frozen checkpoints are not from the repaired development run")
    if pilot.get("early_stop_on_internal_validation") is not False:
        raise ValueError("Frozen pilot did not use the shared fixed epoch")
    if tuple(pilot.get("seeds", ())) != FROZEN_SEEDS:
        raise ValueError("Frozen pilot seed set changed")
    if int(pilot.get("epochs", -1)) != 3:
        raise ValueError("Frozen pilot epoch changed")
    if Path(str(pilot["calibration_manifest"])) != Path(config.calibration_manifest):
        raise ValueError("Pilot and shadow calibration manifests differ")
    if sha256_file(config.calibration_manifest) != pilot.get(
        "calibration_manifest_sha256"
    ):
        raise ValueError("Pilot calibration-manifest hash does not match")

    qrels_path = Path(config.dataset_root) / "qrels" / "train.tsv"
    train_ids = _read_train_ids_only(qrels_path)
    update_ids, internal_ids, shadow_ids = fixed_partitions(train_ids)
    calibration_split = json.loads(
        Path(config.calibration_split_manifest).read_text(encoding="utf-8")
    )
    if sha256_lines(update_ids) != calibration_split.get(
        "parameter_update_query_ids_sha256"
    ):
        raise ValueError("Update-query hash differs from calibration")
    if sha256_lines(internal_ids) != calibration_split.get(
        "internal_validation_query_ids_sha256"
    ):
        raise ValueError("Internal-validation hash differs from calibration")

    query_id_path = output_dir / "shadow_query_ids.txt"
    query_id_path.write_text("\n".join(shadow_ids) + "\n", encoding="utf-8")

    embedding_cache = Path(str(pilot["embedding_cache"]))
    ranking_cache = Path(str(pilot["ranking_cache"]))
    teacher_model = Path(str(pilot["teacher_model"]))
    student_model = Path(str(pilot["student_model"]))
    if "test" in {token.lower() for token in embedding_cache.parts}:
        raise ValueError("Embedding-cache path appears test-scoped")
    cache = np.load(embedding_cache, allow_pickle=False)
    cached_query_ids = set(cache["query_ids"].astype(str).tolist())
    document_ids = cache["document_ids"].astype(str).tolist()
    if not set(train_ids).issubset(cached_query_ids):
        raise ValueError("Frozen query cache does not contain every train query")
    if not set(shadow_ids).issubset(cached_query_ids):
        raise ValueError("Frozen query cache is missing shadow queries")

    import torch

    checkpoint_records: list[dict[str, Any]] = []
    for arm in FROZEN_ARMS:
        for seed in FROZEN_SEEDS:
            checkpoint_path = Path(config.checkpoint_dir) / f"{arm}_seed{seed}.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing frozen checkpoint: {checkpoint_path}")
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            if checkpoint.get("arm") != arm or int(checkpoint.get("seed", -1)) != seed:
                raise ValueError(f"Checkpoint identity mismatch: {checkpoint_path}")
            expected_epoch = 0 if arm == "baseline" else 3
            if int(checkpoint.get("selected_epoch", -1)) != expected_epoch:
                raise ValueError(f"Checkpoint epoch mismatch: {checkpoint_path}")
            if not isinstance(checkpoint.get("state_dict"), Mapping):
                raise ValueError(f"Checkpoint lacks adapter state: {checkpoint_path}")
            checkpoint_records.append(
                {
                    **_artifact(checkpoint_path),
                    "arm": arm,
                    "seed": seed,
                    "selected_epoch": expected_epoch,
                    "dimension": int(checkpoint["dimension"]),
                    "adapter_rank": int(checkpoint["adapter_rank"]),
                }
            )

    source_root = Path(source_root)
    source_paths = [
        source_root / "src" / "candidate_opd" / "shadow_confirmation.py",
        source_root / "scripts" / "freeze_shadow_confirmation.py",
        source_root / "scripts" / "run_shadow_confirmation.py",
        source_root / "src" / "candidate_opd" / "metrics.py",
        source_root / "src" / "candidate_opd" / "stats.py",
        source_root / "src" / "candidate_opd" / "pilot.py",
        source_root / "src" / "candidate_opd" / "data.py",
    ]
    for path in source_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing analysis source: {path}")

    manifest = {
        "schema_version": 1,
        "analysis_kind": "prospective_shadow_recall_confirmation",
        "metrics_computed_during_freeze": False,
        "official_test_accessed": False,
        "protocol_constants": {
            "seeds": list(FROZEN_SEEDS),
            "arms": list(FROZEN_ARMS),
            "selection_seed": SELECTION_SEED,
            "update_count": UPDATE_COUNT,
            "internal_count": INTERNAL_COUNT,
            "shadow_slice": [SHADOW_START, SHADOW_END],
            "shadow_count": SHADOW_COUNT,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
            "minimum_effect": MINIMUM_EFFECT,
            "noninferiority_margin": NONINFERIORITY_MARGIN,
        },
        "partitions": {
            "update_sha256": sha256_lines(update_ids),
            "internal_sha256": sha256_lines(internal_ids),
            "shadow_sha256": sha256_lines(shadow_ids),
            "shadow_query_ids": _artifact(query_id_path),
            "overlaps": {
                "update_internal": len(set(update_ids) & set(internal_ids)),
                "update_shadow": len(set(update_ids) & set(shadow_ids)),
                "internal_shadow": len(set(internal_ids) & set(shadow_ids)),
            },
        },
        "provenance": {
            "shadow_config": _artifact(Path(config_path)),
            "pilot_config": _artifact(pilot_config_path),
            "calibration_split_manifest": _artifact(
                Path(config.calibration_split_manifest)
            ),
            "calibration_manifest": _artifact(Path(config.calibration_manifest)),
            "protocol": _artifact(Path(config.protocol_path)),
            "train_qrels": _artifact(qrels_path),
            "embedding_cache": _artifact(embedding_cache),
            "ranking_cache": _artifact(ranking_cache),
            "student_model": _artifact(student_model, kind="tree"),
            "teacher_model": _artifact(teacher_model, kind="tree"),
            "corpus": _artifact(Path(config.dataset_root) / "corpus.jsonl"),
            "document_ids_sha256": sha256_lines(document_ids),
            "query_cache_scope": "train_plus_previously_used_dev",
            "official_test_excluded_from_query_cache_by_frozen_pilot": True,
            "analysis_sources": [_artifact(path) for path in source_paths],
        },
        "checkpoints": checkpoint_records,
        "evaluation_contract": {
            "retraining_allowed": False,
            "checkpoint_substitution_allowed": False,
            "official_test_access_allowed": False,
            "exact_full_corpus_search_required": True,
        },
    }
    manifest_path = output_dir / "frozen_manifest.json"
    _atomic_json(manifest_path, manifest)
    digest_path = output_dir / "frozen_manifest.sha256"
    digest_path.write_text(sha256_file(manifest_path) + "\n", encoding="utf-8")
    return manifest


def _paired_metric(
    grouped: Mapping[str, Mapping[int, Mapping[str, Any]]],
    left_arm: str,
    right_arm: str,
    metric: str,
) -> dict[str, Any]:
    left = [
        {
            str(qid): float(values[metric])
            for qid, values in grouped[left_arm][seed]["per_query"].items()
        }
        for seed in FROZEN_SEEDS
    ]
    right = [
        {
            str(qid): float(values[metric])
            for qid, values in grouped[right_arm][seed]["per_query"].items()
        }
        for seed in FROZEN_SEEDS
    ]
    result: dict[str, Any] = paired_crossed_bootstrap(
        left,
        right,
        replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
        confidence=CONFIDENCE,
    )
    if not np.isfinite(result["standardized_effect"]):
        result["standardized_effect"] = None
    seed_effects = [
        {
            "seed": seed,
            "effect": float(
                grouped[left_arm][seed]["metrics"][metric]
                - grouped[right_arm][seed]["metrics"][metric]
            ),
        }
        for seed in FROZEN_SEEDS
    ]
    result.update(
        {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "metric": metric,
            "seed_effects": seed_effects,
            "positive_seeds": sum(row["effect"] > 0 for row in seed_effects),
        }
    )
    return result


def analyze_shadow_results(
    payload: Mapping[str, Any],
    *,
    provenance_verified: bool,
) -> dict[str, Any]:
    if payload.get("analysis_kind") != "shadow_checkpoint_evaluation":
        raise ValueError("Not a frozen shadow checkpoint evaluation")
    if payload.get("official_test_accessed") is not False:
        raise ValueError("Shadow payload does not attest official-test exclusion")
    if payload.get("shadow_query_count") != SHADOW_COUNT:
        raise ValueError("Shadow payload does not contain exactly 512 queries")

    grouped: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for row in payload.get("results", []):
        grouped[str(row["arm"])][int(row["seed"])] = row
    if set(grouped) != set(FROZEN_ARMS):
        raise ValueError("Shadow payload arm set differs from the frozen protocol")
    reference_queries: set[str] | None = None
    for arm in FROZEN_ARMS:
        if set(grouped[arm]) != set(FROZEN_SEEDS):
            raise ValueError(f"Shadow seed set differs for arm={arm}")
        for seed in FROZEN_SEEDS:
            qids = set(grouped[arm][seed]["per_query"])
            if len(qids) != SHADOW_COUNT:
                raise ValueError(f"Shadow query count differs for arm={arm}, seed={seed}")
            if reference_queries is None:
                reference_queries = qids
            elif qids != reference_queries:
                raise ValueError("Shadow query IDs are not exactly crossed across arms/seeds")

    fresh_dynamic_recall = _paired_metric(
        grouped, "fresh_current_kd", "dynamic_nokd", "recall@100"
    )
    fresh_baseline_recall = _paired_metric(
        grouped, "fresh_current_kd", "baseline", "recall@100"
    )
    fresh_baseline_ndcg = _paired_metric(
        grouped, "fresh_current_kd", "baseline", "ndcg@10"
    )
    fresh_static_recall = _paired_metric(
        grouped, "fresh_current_kd", "static_diverse_kd", "recall@100"
    )
    fresh_static_ndcg = _paired_metric(
        grouped, "fresh_current_kd", "static_diverse_kd", "ndcg@10"
    )

    gate = {
        "fresh_minus_dynamic_recall100_effect_at_least_plus_0.005": (
            fresh_dynamic_recall["effect"] >= MINIMUM_EFFECT
        ),
        "fresh_minus_dynamic_recall100_95pct_ci_lower_above_zero": (
            fresh_dynamic_recall["ci_low"] > 0
        ),
        "fresh_minus_dynamic_recall100_positive_in_at_least_4_of_5_seeds": (
            fresh_dynamic_recall["positive_seeds"] >= 4
        ),
        "fresh_minus_baseline_recall100_one_sided_95pct_lower_above_minus_0.005": (
            fresh_baseline_recall["one_sided_lower"] > NONINFERIORITY_MARGIN
        ),
        "fresh_minus_baseline_ndcg10_one_sided_95pct_lower_above_minus_0.005": (
            fresh_baseline_ndcg["one_sided_lower"] > NONINFERIORITY_MARGIN
        ),
        "exact_five_frozen_checkpoints_present_for_every_required_arm": bool(
            provenance_verified
        ),
        "all_checkpoint_config_encoder_cache_corpus_and_code_hashes_match": bool(
            provenance_verified
        ),
        "shadow_slice_and_partition_disjointness_verified": True,
        "no_retraining_update_averaging_substitution_or_shadow_selection": bool(
            provenance_verified
        ),
        "official_test_query_qrel_ranking_and_metric_excluded": True,
    }

    arm_utility: dict[str, Any] = {}
    for arm in FROZEN_ARMS:
        arm_utility[arm] = {
            metric: {
                "mean": float(
                    np.mean(
                        [
                            grouped[arm][seed]["metrics"][metric]
                            for seed in FROZEN_SEEDS
                        ]
                    )
                ),
                "per_seed": [
                    {
                        "seed": seed,
                        "value": float(grouped[arm][seed]["metrics"][metric]),
                    }
                    for seed in FROZEN_SEEDS
                ],
            }
            for metric in ("recall@100", "ndcg@10")
        }
    decision = "h2_supported_on_shadow" if all(gate.values()) else "h2_not_supported"
    return {
        "analysis_kind": "prospective_shadow_recall_confirmation",
        "decision": decision,
        "claim_boundary": (
            "A passing result supports only fresh-current KD versus dynamic-noKD "
            "Recall@100 on the frozen NFCorpus train shadow holdout; it does not "
            "rescue candidate-freshness superiority."
        ),
        "protocol_constants": {
            "bootstrap_design": "paired_crossed_seed_query_cartesian",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
            "minimum_effect": MINIMUM_EFFECT,
            "noninferiority_margin": NONINFERIORITY_MARGIN,
        },
        "arm_utility": arm_utility,
        "primary_h2": fresh_dynamic_recall,
        "baseline_noninferiority": {
            "recall@100": fresh_baseline_recall,
            "ndcg@10": fresh_baseline_ndcg,
        },
        "static_descriptive_only": {
            "recall@100": fresh_static_recall,
            "ndcg@10": fresh_static_ndcg,
        },
        "gate": {
            "conditions": gate,
            "failed_conditions": [key for key, passed in gate.items() if not passed],
        },
        "official_test_accessed": False,
        "official_test_remains_locked": True,
    }


def _read_shadow_qrels(qrels_path: Path, shadow_ids: set[str]) -> dict[str, dict[str, float]]:
    qrels: dict[str, dict[str, float]] = {}
    with qrels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected train qrels header: {reader.fieldnames}")
        for row in reader:
            qid = str(row["query-id"])
            if qid not in shadow_ids:
                continue
            score = float(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[str(row["corpus-id"])] = score
    if set(qrels) != shadow_ids:
        raise ValueError("Shadow qrels are incomplete")
    return qrels


def evaluate_frozen_shadow(
    config: ShadowConfig,
    *,
    manifest_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all frozen hashes, evaluate exact checkpoints, and apply H2 once."""

    config.validate()
    output_dir = Path(config.output_dir)
    results_path = output_dir / "shadow_results.json"
    analysis_path = output_dir / "shadow_analysis.json"
    if results_path.exists() or analysis_path.exists():
        raise FileExistsError("Shadow metrics already exist; rerun is prohibited")

    manifest_path = Path(manifest_path)
    sidecar = manifest_path.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text(encoding="utf-8").strip() != sha256_file(
        manifest_path
    ):
        raise ValueError("Frozen manifest sidecar hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("metrics_computed_during_freeze") is not False:
        raise ValueError("Freeze stage was not metric-free")
    if manifest.get("official_test_accessed") is not False:
        raise ValueError("Freeze manifest does not exclude official test")
    constants = manifest.get("protocol_constants")
    required_constants = {
        "seeds": list(FROZEN_SEEDS),
        "arms": list(FROZEN_ARMS),
        "selection_seed": SELECTION_SEED,
        "update_count": UPDATE_COUNT,
        "internal_count": INTERNAL_COUNT,
        "shadow_slice": [SHADOW_START, SHADOW_END],
        "shadow_count": SHADOW_COUNT,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "confidence": CONFIDENCE,
        "minimum_effect": MINIMUM_EFFECT,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
    }
    if constants != required_constants:
        raise ValueError("Frozen manifest protocol constants changed")

    provenance = manifest["provenance"]
    for key, record in provenance.items():
        if isinstance(record, Mapping) and {"path", "sha256"} <= set(record):
            _verify_artifact(record)
        elif key == "analysis_sources":
            for source_record in record:
                _verify_artifact(source_record)
    for checkpoint in manifest["checkpoints"]:
        _verify_artifact(checkpoint)
    _verify_artifact(manifest["partitions"]["shadow_query_ids"])

    qrels_path = Path(config.dataset_root) / "qrels" / "train.tsv"
    train_ids = _read_train_ids_only(qrels_path)
    update_ids, internal_ids, shadow_ids = fixed_partitions(train_ids)
    partitions = manifest["partitions"]
    if (
        sha256_lines(update_ids) != partitions["update_sha256"]
        or sha256_lines(internal_ids) != partitions["internal_sha256"]
        or sha256_lines(shadow_ids) != partitions["shadow_sha256"]
        or any(int(value) != 0 for value in partitions["overlaps"].values())
    ):
        raise ValueError("Frozen shadow partition no longer matches")
    frozen_query_ids = (
        Path(partitions["shadow_query_ids"]["path"])
        .read_text(encoding="utf-8")
        .splitlines()
    )
    if frozen_query_ids != shadow_ids:
        raise ValueError("Frozen shadow query list changed")

    pilot = json.loads(Path(config.pilot_config).read_text(encoding="utf-8"))
    cache = np.load(Path(str(pilot["embedding_cache"])), allow_pickle=False)
    document_ids = cache["document_ids"].astype(str).tolist()
    query_ids = cache["query_ids"].astype(str).tolist()
    document_embeddings = cache["document_embeddings"].astype(np.float32)
    query_embeddings = cache["query_embeddings"].astype(np.float32)
    if sha256_lines(document_ids) != provenance["document_ids_sha256"]:
        raise ValueError("Document ordering changed")
    query_to_row = {qid: index for index, qid in enumerate(query_ids)}
    if any(qid not in query_to_row for qid in shadow_ids):
        raise ValueError("Shadow query is absent from the frozen query cache")
    shadow_qrels = _read_shadow_qrels(qrels_path, set(shadow_ids))

    import torch

    from .pilot import LowRankResidualAdapter

    document_tensor = torch.from_numpy(document_embeddings).to(config.device)
    query_tensor = torch.from_numpy(
        query_embeddings[[query_to_row[qid] for qid in shadow_ids]]
    ).to(config.device)
    checkpoint_index = {
        (str(row["arm"]), int(row["seed"])): row for row in manifest["checkpoints"]
    }
    if set(checkpoint_index) != {
        (arm, seed) for arm in FROZEN_ARMS for seed in FROZEN_SEEDS
    }:
        raise ValueError("Frozen checkpoint arm/seed cross is incomplete")

    results: list[dict[str, Any]] = []
    for arm in FROZEN_ARMS:
        for seed in FROZEN_SEEDS:
            record = checkpoint_index[(arm, seed)]
            checkpoint = torch.load(
                Path(record["path"]), map_location="cpu", weights_only=True
            )
            adapter = LowRankResidualAdapter.create(
                int(record["dimension"]),
                int(record["adapter_rank"]),
                seed,
                config.device,
            )
            adapter.load_state_dict(checkpoint["state_dict"])
            adapter.eval()
            with torch.inference_mode():
                adapted = adapter(query_tensor)
                top = torch.topk(
                    adapted @ document_tensor.T,
                    k=min(100, len(document_ids)),
                    dim=1,
                ).indices.cpu().numpy()
            rankings = {
                qid: [document_ids[int(index)] for index in row]
                for qid, row in zip(shadow_ids, top)
            }
            per_query = {
                qid: {
                    "recall@100": recall_at_k(
                        rankings[qid], shadow_qrels[qid], 100
                    ),
                    "ndcg@10": ndcg_at_k(rankings[qid], shadow_qrels[qid], 10),
                }
                for qid in shadow_ids
            }
            metrics = {
                metric: float(
                    np.mean([values[metric] for values in per_query.values()])
                )
                for metric in ("recall@100", "ndcg@10")
            }
            results.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "checkpoint_sha256": record["sha256"],
                    "metrics": metrics,
                    "per_query": per_query,
                }
            )
            del adapter

    payload = {
        "analysis_kind": "shadow_checkpoint_evaluation",
        "official_test_accessed": False,
        "opened_qrels": [str(qrels_path)],
        "exact_full_corpus_search": True,
        "shadow_query_count": SHADOW_COUNT,
        "shadow_query_ids_sha256": sha256_lines(shadow_ids),
        "frozen_manifest": str(manifest_path),
        "frozen_manifest_sha256": sha256_file(manifest_path),
        "results": results,
    }
    analysis = analyze_shadow_results(payload, provenance_verified=True)
    _atomic_json(results_path, payload)
    _atomic_json(analysis_path, analysis)
    return payload, analysis
