from __future__ import annotations

import copy
import gc
import hashlib
import itertools
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data import RetrievalDataset, load_beir_dataset
from .metrics import evaluate_run, ndcg_at_k, recall_at_k, reciprocal_rank
from .stats import paired_crossed_bootstrap


DECLARED_LEARNING_RATES = (1e-4, 3e-4, 1e-3)
DECLARED_TRUST_WEIGHTS = (0.1, 1.0)
DECLARED_SUPERVISED_WEIGHTS = (0.1, 1.0)
SELECTION_METRIC = "ndcg@10"
SELECTION_SPLIT = "internal_train_validation"
CALIBRATION_ARM = "dynamic_nokd"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CalibrationConfig:
    """Predeclared internal-train calibration protocol.

    The class deliberately has no development/test evaluation field and no
    teacher model field. Calibration is restricted to the dynamic-noKD arm and
    to a held-out subset of the training qrels.
    """

    dataset_root: str
    student_model: str
    output_dir: str
    embedding_cache: str
    ranking_cache: str
    device: str = "cuda"
    train_limit: int = 384
    internal_validation_limit: int = 128
    selection_seed: int = 20260812
    seeds: tuple[int, ...] = (13, 17, 23, 29, 31)
    learning_rates: tuple[float, ...] = DECLARED_LEARNING_RATES
    trust_weights: tuple[float, ...] = DECLARED_TRUST_WEIGHTS
    supervised_weights: tuple[float, ...] = DECLARED_SUPERVISED_WEIGHTS
    max_epochs: int = 3
    baseline_noninferiority_margin: float = -0.005
    bootstrap_confidence: float = 0.90
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20260812
    required_noninferior_seeds: int = 4
    require_all_learned_checkpoints: bool = True
    batch_size: int = 16
    candidate_k: int = 16
    served_n: int = 10
    static_pool_width: int = 128
    supervised_negatives: int = 8
    adapter_rank: int = 16
    weight_decay: float = 0.0001
    student_temperature: float = 0.05
    encoder_batch_size: int = 128
    max_length: int = 256

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibrationConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "seeds",
            "learning_rates",
            "trust_weights",
            "supervised_weights",
        ):
            if key in values:
                conversion = int if key == "seeds" else float
                values[key] = tuple(conversion(value) for value in values[key])
        return cls(**values)

    def validate(self) -> None:
        if tuple(self.learning_rates) != DECLARED_LEARNING_RATES:
            raise ValueError(
                f"learning_rates must equal the declared grid {DECLARED_LEARNING_RATES}"
            )
        if tuple(self.trust_weights) != DECLARED_TRUST_WEIGHTS:
            raise ValueError(
                f"trust_weights must equal the declared grid {DECLARED_TRUST_WEIGHTS}"
            )
        if tuple(self.supervised_weights) != DECLARED_SUPERVISED_WEIGHTS:
            raise ValueError(
                "supervised_weights must equal the declared grid "
                f"{DECLARED_SUPERVISED_WEIGHTS}"
            )
        if self.max_epochs != 3:
            raise ValueError("max_epochs must be exactly 3 (epochs 0, 1, 2, and 3)")
        if len(self.seeds) != 5 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Calibration requires exactly five unique fixed seeds")
        if self.train_limit < 1 or self.internal_validation_limit < 1:
            raise ValueError("train_limit and internal_validation_limit must be positive")
        if self.candidate_k < 2:
            raise ValueError("candidate_k must be at least 2")
        if self.static_pool_width < self.candidate_k:
            raise ValueError("static_pool_width must be at least candidate_k")
        if self.batch_size < 1 or self.supervised_negatives < 1:
            raise ValueError("batch_size and supervised_negatives must be positive")
        if self.adapter_rank < 1:
            raise ValueError("adapter_rank must be positive")
        if self.baseline_noninferiority_margin != -0.005:
            raise ValueError("baseline_noninferiority_margin must be exactly -0.005")
        if self.bootstrap_confidence != 0.90:
            raise ValueError("bootstrap_confidence must be exactly 0.90")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be positive")
        if self.required_noninferior_seeds != 4:
            raise ValueError("required_noninferior_seeds must be exactly 4 of 5")
        if self.require_all_learned_checkpoints is not True:
            raise ValueError("All five selected checkpoints must be genuinely learned")
        if Path(self.output_dir).resolve() in {
            Path("artifacts/nfcorpus_pilot").resolve(),
            Path("artifacts/nfcorpus_smoke").resolve(),
        }:
            raise ValueError("Calibration must use a new artifacts directory")


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    learning_rate: float
    trust_weight: float
    supervised_weight: float


def declared_trials(config: CalibrationConfig) -> tuple[TrialSpec, ...]:
    config.validate()
    triples = itertools.product(
        config.learning_rates,
        config.trust_weights,
        config.supervised_weights,
    )
    return tuple(
        TrialSpec(
            trial_id=f"trial_{index:02d}",
            learning_rate=float(learning_rate),
            trust_weight=float(trust_weight),
            supervised_weight=float(supervised_weight),
        )
        for index, (learning_rate, trust_weight, supervised_weight) in enumerate(triples)
    )


def build_execution_plan(config: CalibrationConfig) -> dict[str, Any]:
    trials = declared_trials(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "arm": CALIBRATION_ARM,
        "selection_split": SELECTION_SPLIT,
        "selection_metric": SELECTION_METRIC,
        "heldout_dev_or_test_metrics_allowed": False,
        "trial_count": len(trials),
        "seed_count": len(config.seeds),
        "training_runs": len(trials) * len(config.seeds),
        "epochs_evaluated": list(range(config.max_epochs + 1)),
        "seeds": list(config.seeds),
        "trials": [asdict(trial) for trial in trials],
        "output_dir": str(Path(config.output_dir)),
        "acceptance": {
            "baseline_noninferiority_margin": config.baseline_noninferiority_margin,
            "bootstrap_method": "paired_crossed_seed_query_cartesian",
            "bootstrap_confidence": config.bootstrap_confidence,
            "bootstrap_replicates": config.bootstrap_replicates,
            "bootstrap_seed": config.bootstrap_seed,
            "required_noninferior_seeds": config.required_noninferior_seeds,
            "require_all_learned_checkpoints": config.require_all_learned_checkpoints,
            "epoch_zero_is_eligible": False,
        },
    }


def split_train_query_ids(
    train_query_ids: Sequence[str],
    *,
    train_limit: int,
    internal_validation_limit: int,
    selection_seed: int,
) -> tuple[list[str], list[str]]:
    """Split only IDs supplied from train qrels; no held-out split is accepted."""

    ordered_input = sorted(str(query_id) for query_id in train_query_ids)
    if len(set(ordered_input)) != len(ordered_input):
        raise ValueError("Duplicate train query IDs")
    if train_limit + internal_validation_limit > len(ordered_input):
        raise ValueError("Requested train/internal-validation queries exceed train qrels")
    rng = np.random.default_rng(selection_seed)
    shuffled = np.asarray(ordered_input)[rng.permutation(len(ordered_input))].tolist()
    update_ids = [str(query_id) for query_id in shuffled[:train_limit]]
    internal_ids = [
        str(query_id)
        for query_id in shuffled[train_limit : train_limit + internal_validation_limit]
    ]
    if set(update_ids).intersection(internal_ids):
        raise AssertionError("Internal validation overlaps parameter-update queries")
    return update_ids, internal_ids


def _sha256_lines(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _evaluate_internal(
    adapter: Any,
    query_ids: Sequence[str],
    query_to_row: Mapping[str, int],
    query_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    document_ids: Sequence[str],
    train_qrels: Mapping[str, Mapping[str, float]],
    *,
    device: str,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    import torch

    if any(query_id not in train_qrels for query_id in query_ids):
        raise ValueError("Internal validation contains a query outside train qrels")
    adapter.eval()
    rows = [query_to_row[query_id] for query_id in query_ids]
    with torch.inference_mode():
        query_tensor = torch.from_numpy(query_embeddings[rows]).to(device)
        adapted = adapter(query_tensor)
        document_tensor = torch.from_numpy(document_embeddings).to(device)
        width = min(100, document_tensor.shape[0])
        top = torch.topk(adapted @ document_tensor.T, k=width, dim=1).indices.cpu().numpy()
    run = {
        query_id: [document_ids[int(index)] for index in row]
        for query_id, row in zip(query_ids, top)
    }
    aggregate = evaluate_run(run, train_qrels, cutoffs=(10, 100))
    per_query = {
        query_id: {
            "mrr@10": reciprocal_rank(run[query_id], train_qrels[query_id], 10),
            "ndcg@10": ndcg_at_k(run[query_id], train_qrels[query_id], 10),
            "recall@100": recall_at_k(run[query_id], train_qrels[query_id], 100),
        }
        for query_id in query_ids
    }
    return aggregate, per_query


def _supervised_indices(
    query_id: str,
    query_row: int,
    candidates: Sequence[int],
    train_qrels: Mapping[str, Mapping[str, float]],
    document_ids: Sequence[str],
    document_to_index: Mapping[str, int],
    dense_ranking: Sequence[int],
    *,
    epoch: int,
    seed: int,
    negative_count: int,
) -> list[int]:
    relevant_ids = sorted(train_qrels[query_id])
    positive_id = relevant_ids[(epoch + seed) % len(relevant_ids)]
    relevant = set(relevant_ids)
    negatives: list[int] = []
    seen: set[int] = {document_to_index[positive_id]}
    for source in (candidates, dense_ranking):
        for value in source:
            index = int(value)
            if index in seen or document_ids[index] in relevant:
                continue
            seen.add(index)
            negatives.append(index)
            if len(negatives) == negative_count:
                return [document_to_index[positive_id], *negatives]
    rng = np.random.default_rng(_stable_seed(seed, epoch, query_row, "supervised"))
    while len(negatives) < negative_count:
        index = int(rng.integers(0, len(document_ids)))
        if index in seen or document_ids[index] in relevant:
            continue
        seen.add(index)
        negatives.append(index)
    return [document_to_index[positive_id], *negatives]


def _cpu_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value.detach().cpu().clone() if hasattr(value, "detach") else copy.deepcopy(value)
        for key, value in state_dict.items()
    }


def _save_checkpoint(
    path: Path,
    *,
    adapter: Any,
    trial: TrialSpec,
    seed: int,
    epoch: int,
    updates: int,
) -> dict[str, Any]:
    import torch

    learned = epoch > 0 and updates > 0
    payload = {
        "schema_version": SCHEMA_VERSION,
        "arm": CALIBRATION_ARM,
        "selection_split": SELECTION_SPLIT,
        "trial": asdict(trial),
        "seed": int(seed),
        "epoch": int(epoch),
        "updates": int(updates),
        "learned": bool(learned),
        "adapter_state_dict": _cpu_state_dict(adapter.state_dict()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    metadata = {
        key: value for key, value in payload.items() if key != "adapter_state_dict"
    }
    metadata["checkpoint"] = str(path)
    metadata["checkpoint_sha256"] = _file_sha256(path)
    _atomic_json(path.with_suffix(".json"), metadata)
    return metadata


def _train_seed_trial(
    *,
    config: CalibrationConfig,
    trial: TrialSpec,
    seed: int,
    artifact_root: Path,
    dataset: RetrievalDataset,
    update_ids: Sequence[str],
    internal_ids: Sequence[str],
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    dense_rankings: np.ndarray,
) -> dict[str, Any]:
    import torch

    from .pilot import LowRankResidualAdapter

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    query_to_row = {query_id: index for index, query_id in enumerate(query_ids)}
    document_to_index = {document_id: index for index, document_id in enumerate(document_ids)}
    train_qrels = dataset.qrels["train"]
    adapter = LowRankResidualAdapter.create(
        document_embeddings.shape[1], config.adapter_rank, seed, config.device
    )
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=trial.learning_rate,
        weight_decay=config.weight_decay,
    )
    document_tensor = torch.from_numpy(document_embeddings).to(config.device)
    query_tensor = torch.from_numpy(query_embeddings).to(config.device)
    result_dir = artifact_root / "trials" / trial.trial_id / f"seed_{seed}"
    epochs: list[dict[str, Any]] = []
    cumulative_updates = 0
    start = time.perf_counter()

    def evaluate_and_checkpoint(epoch: int, epoch_training: Mapping[str, Any]) -> None:
        metrics, per_query = _evaluate_internal(
            adapter,
            internal_ids,
            query_to_row,
            query_embeddings,
            document_embeddings,
            document_ids,
            train_qrels,
            device=config.device,
        )
        checkpoint = _save_checkpoint(
            result_dir / "checkpoints" / f"epoch_{epoch}.pt",
            adapter=adapter,
            trial=trial,
            seed=seed,
            epoch=epoch,
            updates=cumulative_updates,
        )
        epochs.append(
            {
                "epoch": epoch,
                "learned": bool(checkpoint["learned"]),
                "updates": cumulative_updates,
                "metrics": metrics,
                "per_query": per_query,
                "training": dict(epoch_training),
                "checkpoint": checkpoint["checkpoint"],
                "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            }
        )
        partial = {
            "schema_version": SCHEMA_VERSION,
            "arm": CALIBRATION_ARM,
            "selection_split": SELECTION_SPLIT,
            "heldout_metrics_used": False,
            "trial": asdict(trial),
            "seed": seed,
            "epochs": epochs,
        }
        _atomic_json(result_dir / "result.json", partial)

    evaluate_and_checkpoint(
        0,
        {
            "mean_loss": 0.0,
            "mean_supervised_loss": 0.0,
            "mean_trust_loss": 0.0,
            "candidate_events": 0,
            "natural_positive_rate": None,
            "mean_judged_candidate_coverage": None,
        },
    )

    for epoch_index in range(config.max_epochs):
        epoch = epoch_index + 1
        losses: list[float] = []
        supervised_losses: list[float] = []
        trust_losses: list[float] = []
        candidate_events = 0
        natural_positive_events = 0
        judged_candidate_coverages: list[float] = []
        order_rng = np.random.default_rng(seed + 10_000 * epoch_index)
        ordered = np.asarray(update_ids)[order_rng.permutation(len(update_ids))].tolist()
        adapter.train()
        for batch_start in range(0, len(ordered), config.batch_size):
            batch_ids = [
                str(query_id)
                for query_id in ordered[batch_start : batch_start + config.batch_size]
            ]
            batch_rows = [query_to_row[query_id] for query_id in batch_ids]
            base_queries = query_tensor[batch_rows]
            with torch.inference_mode():
                current_queries = adapter(base_queries)
                current_width = min(
                    max(config.candidate_k * 4, config.candidate_k + 16),
                    len(document_ids),
                )
                current_rankings = torch.topk(
                    current_queries @ document_tensor.T,
                    k=current_width,
                    dim=1,
                ).indices.cpu().numpy()

            candidate_rows = [
                [int(index) for index in row[: config.candidate_k]]
                for row in current_rankings
            ]
            for query_id, candidates in zip(batch_ids, candidate_rows):
                if len(candidates) != config.candidate_k or len(set(candidates)) != len(candidates):
                    raise AssertionError("Current candidate pool is not fixed-width and unique")
                relevant = set(train_qrels[query_id])
                relevant_in_pool = sum(document_ids[index] in relevant for index in candidates)
                candidate_events += 1
                natural_positive_events += int(relevant_in_pool > 0)
                judged_candidate_coverages.append(
                    min(config.served_n, relevant_in_pool) / max(1, len(relevant))
                )

            supervised_rows = [
                _supervised_indices(
                    query_id,
                    query_row,
                    candidates,
                    train_qrels,
                    document_ids,
                    document_to_index,
                    dense_rankings[query_row],
                    epoch=epoch_index,
                    seed=seed,
                    negative_count=config.supervised_negatives,
                )
                for query_id, query_row, candidates in zip(
                    batch_ids, batch_rows, candidate_rows
                )
            ]
            optimizer.zero_grad(set_to_none=True)
            adapted = adapter(base_queries)
            supervised_documents = document_tensor[
                torch.as_tensor(supervised_rows, dtype=torch.long, device=config.device)
            ]
            logits = torch.einsum("bd,bnd->bn", adapted, supervised_documents)
            logits = logits / config.student_temperature
            supervised_loss = torch.nn.functional.cross_entropy(
                logits,
                torch.zeros(len(batch_ids), dtype=torch.long, device=config.device),
            )
            trust_loss = (1.0 - torch.sum(adapted * base_queries, dim=1)).mean()
            loss = (
                trial.supervised_weight * supervised_loss
                + trial.trust_weight * trust_loss
            )
            loss.backward()
            optimizer.step()
            cumulative_updates += 1
            losses.append(float(loss.detach().cpu()))
            supervised_losses.append(float(supervised_loss.detach().cpu()))
            trust_losses.append(float(trust_loss.detach().cpu()))

        evaluate_and_checkpoint(
            epoch,
            {
                "mean_loss": float(np.mean(losses)),
                "mean_supervised_loss": float(np.mean(supervised_losses)),
                "mean_trust_loss": float(np.mean(trust_losses)),
                "candidate_events": candidate_events,
                "natural_positive_rate": natural_positive_events / candidate_events,
                "mean_judged_candidate_coverage": float(
                    np.mean(judged_candidate_coverages)
                ),
            },
        )

    result = {
        "schema_version": SCHEMA_VERSION,
        "arm": CALIBRATION_ARM,
        "selection_split": SELECTION_SPLIT,
        "heldout_metrics_used": False,
        "trial": asdict(trial),
        "seed": seed,
        "duration_seconds": time.perf_counter() - start,
        "epochs": epochs,
    }
    _atomic_json(result_dir / "result.json", result)
    del adapter, optimizer, document_tensor, query_tensor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _epoch_record(result: Mapping[str, Any], epoch: int) -> Mapping[str, Any]:
    records = [record for record in result["epochs"] if int(record["epoch"]) == epoch]
    if len(records) != 1:
        raise ValueError(
            f"Expected exactly one epoch={epoch} record for trial={result['trial']} "
            f"seed={result['seed']}"
        )
    return records[0]


def _forbidden_heldout_key(key: object) -> bool:
    normalized = str(key).strip().lower().replace("-", "_")
    allowed_attestations = {
        "heldout_metrics_used",
        "heldout_dev_or_test_metrics_used",
        "heldout_dev_or_test_metrics_allowed",
    }
    if normalized in allowed_attestations:
        return False
    return (
        normalized in {"dev", "development", "test"}
        or normalized.startswith(("dev_", "development_", "test_"))
        or normalized.endswith(("_dev", "_development", "_test"))
        or "dev_metrics" in normalized
        or "development_metrics" in normalized
        or "test_metrics" in normalized
        or "dev_qrels" in normalized
        or "test_qrels" in normalized
    )


def _reject_heldout_sections(value: object, path: tuple[str, ...] = ()) -> None:
    """Fail closed if a calibration result embeds official dev/test material."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            if _forbidden_heldout_key(key):
                location = ".".join((*path, key_text))
                raise ValueError(f"Calibration refuses held-out field: {location}")
            _reject_heldout_sections(nested, (*path, key_text))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _reject_heldout_sections(nested, (*path, str(index)))


def _per_query_metric(
    record: Mapping[str, Any],
    metric: str,
) -> dict[str, float]:
    """Return a validated per-query metric vector for crossed bootstrapping."""

    raw_per_query = record.get("per_query")
    if not isinstance(raw_per_query, Mapping) or not raw_per_query:
        raise ValueError("Calibration requires non-empty per-query validation metrics")
    values: dict[str, float] = {}
    for query_id, metrics in raw_per_query.items():
        if not isinstance(metrics, Mapping) or metric not in metrics:
            raise ValueError(f"Missing per-query {metric} for query={query_id}")
        value = float(metrics[metric])
        if not np.isfinite(value):
            raise ValueError(f"Non-finite per-query {metric} for query={query_id}")
        values[str(query_id)] = value
    if len(values) != len(raw_per_query):
        raise ValueError("Duplicate query IDs after string normalization")

    aggregate_metrics = record.get("metrics")
    if not isinstance(aggregate_metrics, Mapping) or metric not in aggregate_metrics:
        raise ValueError(f"Missing aggregate calibration metric {metric}")
    aggregate = float(aggregate_metrics[metric])
    if not np.isfinite(aggregate):
        raise ValueError(f"Non-finite aggregate calibration metric {metric}")
    if not np.isclose(
        aggregate,
        float(np.mean(list(values.values()))),
        atol=1e-10,
        rtol=0.0,
    ):
        raise ValueError(f"Aggregate {metric} does not match its per-query values")
    return dict(sorted(values.items()))


def _same_metric_vector(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    return set(left) == set(right) and all(
        np.isclose(left[query_id], right[query_id], atol=1e-12, rtol=0.0)
        for query_id in left
    )


def select_calibration(
    config: CalibrationConfig,
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select solely from internal-validation nDCG@10 across fixed seeds."""

    trials = declared_trials(config)
    expected = {(trial.trial_id, int(seed)) for trial in trials for seed in config.seeds}
    indexed: dict[tuple[str, int], Mapping[str, Any]] = {}
    for result in results:
        _reject_heldout_sections(result)
        if result.get("selection_split") != SELECTION_SPLIT:
            raise ValueError("Calibration result is not from internal train validation")
        if result.get("heldout_metrics_used") is not False:
            raise ValueError("Calibration result does not attest held-out exclusion")
        key = (str(result["trial"]["trial_id"]), int(result["seed"]))
        if key in indexed:
            raise ValueError(f"Duplicate calibration result for {key}")
        indexed[key] = result
    missing = expected - set(indexed)
    extra = set(indexed) - expected
    if missing or extra:
        raise ValueError(f"Incomplete calibration grid: missing={len(missing)} extra={len(extra)}")

    baseline_by_seed: dict[int, float] = {}
    baseline_per_query_by_seed: dict[int, dict[str, float]] = {}
    for seed in config.seeds:
        records = [
            _epoch_record(indexed[(trial.trial_id, seed)], 0) for trial in trials
        ]
        values = [float(record["metrics"][SELECTION_METRIC]) for record in records]
        if not np.allclose(values, values[0], atol=1e-12, rtol=0.0):
            raise ValueError(f"Epoch-0 baseline differs across trials for seed={seed}")
        per_query_values = [
            _per_query_metric(record, SELECTION_METRIC) for record in records
        ]
        if not all(
            _same_metric_vector(per_query_values[0], value)
            for value in per_query_values[1:]
        ):
            raise ValueError(
                f"Epoch-0 per-query baseline differs across trials for seed={seed}"
            )
        baseline_by_seed[int(seed)] = values[0]
        baseline_per_query_by_seed[int(seed)] = per_query_values[0]

    baseline_mean = float(np.mean(list(baseline_by_seed.values())))
    candidates: list[dict[str, Any]] = []
    for trial in trials:
        for epoch in range(config.max_epochs + 1):
            seed_records = [
                _epoch_record(indexed[(trial.trial_id, seed)], epoch)
                for seed in config.seeds
            ]
            seed_scores = {
                str(seed): float(record["metrics"][SELECTION_METRIC])
                for seed, record in zip(config.seeds, seed_records)
            }
            selected_per_query = [
                _per_query_metric(record, SELECTION_METRIC) for record in seed_records
            ]
            baseline_per_query = [
                baseline_per_query_by_seed[int(seed)] for seed in config.seeds
            ]
            bootstrap = paired_crossed_bootstrap(
                selected_per_query,
                baseline_per_query,
                replicates=config.bootstrap_replicates,
                seed=config.bootstrap_seed,
                confidence=config.bootstrap_confidence,
            )
            if not np.isfinite(bootstrap["standardized_effect"]):
                # Preserve strict JSON interoperability for constant-effect fixtures
                # and for any real result with zero query-level variance.
                bootstrap["standardized_effect"] = None  # type: ignore[assignment]
            seed_effects = {
                str(seed): seed_scores[str(seed)] - baseline_by_seed[int(seed)]
                for seed in config.seeds
            }
            noninferior_seed_count = sum(
                effect > config.baseline_noninferiority_margin
                for effect in seed_effects.values()
            )
            learned_seed_count = sum(
                bool(record.get("learned"))
                and int(record.get("updates", 0)) > 0
                and bool(record.get("checkpoint"))
                and bool(record.get("checkpoint_sha256"))
                for record in seed_records
            )
            all_learned = epoch > 0 and learned_seed_count == len(config.seeds)
            score_mean = float(np.mean(list(seed_scores.values())))
            effect = float(bootstrap["effect"])
            bootstrap_noninferior = (
                float(bootstrap["one_sided_lower"])
                > config.baseline_noninferiority_margin
            )
            seed_count_noninferior = (
                noninferior_seed_count >= config.required_noninferior_seeds
            )
            eligible = (
                epoch > 0
                and all_learned
                and bootstrap_noninferior
                and seed_count_noninferior
            )
            candidates.append(
                {
                    "trial": asdict(trial),
                    "epoch": epoch,
                    "seed_scores": seed_scores,
                    "mean_internal_ndcg@10": score_mean,
                    "mean_effect_vs_epoch0": effect,
                    "per_seed_effects_vs_epoch0": seed_effects,
                    "paired_crossed_bootstrap": bootstrap,
                    "one_sided_lower": float(bootstrap["one_sided_lower"]),
                    "baseline_noninferior": bool(bootstrap_noninferior),
                    "noninferior_seed_count": noninferior_seed_count,
                    "per_seed_noninferiority_satisfied": bool(seed_count_noninferior),
                    "learned_seed_count": learned_seed_count,
                    "all_learned_checkpoints": bool(all_learned),
                    "eligible": bool(eligible),
                }
            )

    ordered_all = sorted(
        candidates,
        key=lambda candidate: (
            -candidate["mean_internal_ndcg@10"],
            candidate["trial"]["learning_rate"],
            -candidate["trial"]["trust_weight"],
            candidate["trial"]["supervised_weight"],
            candidate["epoch"],
        ),
    )
    eligible = [candidate for candidate in ordered_all if candidate["eligible"]]
    selected = eligible[0] if eligible else None
    decision = "accepted_for_development_run" if selected else "stop_invalid_adapter_training"
    selected_checkpoints: list[dict[str, Any]] = []
    if selected is not None:
        trial_id = selected["trial"]["trial_id"]
        epoch = int(selected["epoch"])
        for seed in config.seeds:
            record = _epoch_record(indexed[(trial_id, seed)], epoch)
            selected_checkpoints.append(
                {
                    "seed": int(seed),
                    "epoch": epoch,
                    "updates": int(record["updates"]),
                    "learned": bool(record["learned"]),
                    "checkpoint": str(record["checkpoint"]),
                    "checkpoint_sha256": str(record["checkpoint_sha256"]),
                }
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "decision": decision,
        "selection_split": SELECTION_SPLIT,
        "selection_metric": SELECTION_METRIC,
        "heldout_dev_or_test_metrics_used": False,
        "baseline_epoch0_by_seed": {str(key): value for key, value in baseline_by_seed.items()},
        "baseline_epoch0_mean": baseline_mean,
        "noninferiority_margin": config.baseline_noninferiority_margin,
        "bootstrap_method": "paired_crossed_seed_query_cartesian",
        "bootstrap_confidence": config.bootstrap_confidence,
        "bootstrap_replicates": config.bootstrap_replicates,
        "bootstrap_seed": config.bootstrap_seed,
        "required_noninferior_seeds": config.required_noninferior_seeds,
        "require_all_learned_checkpoints": config.require_all_learned_checkpoints,
        "best_overall_including_epoch0": ordered_all[0],
        "selected": selected,
        "selected_checkpoints": selected_checkpoints,
        "candidate_summaries": candidates,
        "tie_break_order": [
            "higher mean internal-validation nDCG@10",
            "lower learning rate",
            "higher trust weight",
            "lower supervised weight",
            "lower epoch",
        ],
    }


def _materialize_selected_outputs(
    config: CalibrationConfig,
    artifact_root: Path,
    selection: Mapping[str, Any],
) -> dict[str, Any] | None:
    if selection["decision"] != "accepted_for_development_run":
        return None
    selected = selection["selected"]
    selected_dir = artifact_root / "selected"
    checkpoint_dir = selected_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    for checkpoint in selection["selected_checkpoints"]:
        source = Path(checkpoint["checkpoint"])
        if not source.is_file() or _file_sha256(source) != checkpoint["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint is absent or corrupt: {source}")
        if not checkpoint["learned"] or checkpoint["epoch"] <= 0 or checkpoint["updates"] <= 0:
            raise ValueError(f"Selected checkpoint is not genuinely learned: {source}")
        destination = checkpoint_dir / f"seed_{checkpoint['seed']}.pt"
        shutil.copy2(source, destination)
        copied.append(
            {
                **checkpoint,
                "source_checkpoint": str(source),
                "checkpoint": str(destination),
                "checkpoint_sha256": _file_sha256(destination),
            }
        )
    if len(copied) != len(config.seeds) or {
        int(checkpoint["seed"]) for checkpoint in copied
    } != set(config.seeds):
        raise ValueError("All five genuine learned checkpoints must be materialized")
    overrides = {
        "learning_rate": selected["trial"]["learning_rate"],
        "trust_weight": selected["trial"]["trust_weight"],
        "supervised_weight": selected["trial"]["supervised_weight"],
        "epochs": selected["epoch"],
        "seeds": list(config.seeds),
        "selection_seed": config.selection_seed,
        "train_limit": config.train_limit,
        "internal_validation_limit": config.internal_validation_limit,
        "epoch_selection": "fixed_shared_epoch_from_internal_train_validation",
        "disable_per_arm_early_stopping": True,
        "source": str(artifact_root / "selection.json"),
    }
    _atomic_json(selected_dir / "pilot_overrides.json", overrides)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "selection": selected,
        "checkpoints": copied,
        "pilot_overrides": overrides,
    }
    _atomic_json(selected_dir / "manifest.json", manifest)
    return manifest


def run_internal_calibration(config: CalibrationConfig) -> dict[str, Any]:
    """Execute the declared calibration without evaluating dev or test qrels."""

    config.validate()
    artifact_root = Path(config.output_dir)
    if artifact_root.exists() and any(artifact_root.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty calibration directory: {artifact_root}"
        )
    artifact_root.mkdir(parents=True, exist_ok=True)
    _atomic_json(artifact_root / "declared_config.json", asdict(config))
    _atomic_json(artifact_root / "execution_plan.json", build_execution_plan(config))

    # These helpers operate on text/embedding caches only. All qrel access below
    # is explicitly restricted to dataset.qrels["train"].
    from .pilot import _load_or_build_static_rankings, _load_or_encode

    dataset = load_beir_dataset(config.dataset_root, splits=("train",))
    train_qrels = dataset.qrels["train"]
    update_ids, internal_ids = split_train_query_ids(
        list(train_qrels),
        train_limit=config.train_limit,
        internal_validation_limit=config.internal_validation_limit,
        selection_seed=config.selection_seed,
    )
    document_ids, query_ids, document_embeddings, query_embeddings = _load_or_encode(
        dataset, config  # type: ignore[arg-type]
    )
    dense_rankings, _ = _load_or_build_static_rankings(
        dataset,
        config,  # type: ignore[arg-type]
        query_ids,
        document_embeddings,
        query_embeddings,
    )
    split_manifest = {
        "selection_source": "train_qrels_only",
        "heldout_dev_or_test_metrics_used": False,
        "selection_seed": config.selection_seed,
        "parameter_update_queries": len(update_ids),
        "internal_validation_queries": len(internal_ids),
        "parameter_update_query_ids_sha256": _sha256_lines(update_ids),
        "internal_validation_query_ids_sha256": _sha256_lines(internal_ids),
        "overlap": len(set(update_ids).intersection(internal_ids)),
        "parameter_update_query_ids": update_ids,
        "internal_validation_query_ids": internal_ids,
    }
    _atomic_json(artifact_root / "split_manifest.json", split_manifest)

    results: list[dict[str, Any]] = []
    for trial in declared_trials(config):
        for seed in config.seeds:
            print(
                "CALIBRATE "
                f"trial={trial.trial_id} seed={seed} lr={trial.learning_rate} "
                f"trust={trial.trust_weight} supervised={trial.supervised_weight}",
                flush=True,
            )
            result = _train_seed_trial(
                config=config,
                trial=trial,
                seed=seed,
                artifact_root=artifact_root,
                dataset=dataset,
                update_ids=update_ids,
                internal_ids=internal_ids,
                document_ids=document_ids,
                query_ids=query_ids,
                document_embeddings=document_embeddings,
                query_embeddings=query_embeddings,
                dense_rankings=dense_rankings,
            )
            results.append(result)

    selection = select_calibration(config, results)
    _atomic_json(artifact_root / "selection.json", selection)
    selected_manifest = _materialize_selected_outputs(config, artifact_root, selection)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "decision": selection["decision"],
        "selection_split": SELECTION_SPLIT,
        "heldout_dev_or_test_metrics_used": False,
        "completed_runs": len(results),
        "expected_runs": len(declared_trials(config)) * len(config.seeds),
        "split_manifest": str(artifact_root / "split_manifest.json"),
        "selection": str(artifact_root / "selection.json"),
        "selected_manifest": str(artifact_root / "selected" / "manifest.json")
        if selected_manifest is not None
        else None,
    }
    _atomic_json(artifact_root / "summary.json", summary)
    return summary
