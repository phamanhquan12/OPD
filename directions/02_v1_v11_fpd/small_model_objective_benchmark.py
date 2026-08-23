from __future__ import annotations

"""Direct compact-model empirical comparison of retrieval-distillation objectives.

This is deliberately separate from the Qwen F0-F13 frontier experiment.  It is a
self-contained Colab-CLI script: the local repository is not assumed to exist in
the remote runtime, and every completed corpus/arm/seed unit is resumable from
Google Drive.

v11 leaves v10 excision. The Pareto tax is the uncertified write: v6 still
applies PairMSE when μ=0; v7/v8 apply MarginMSE. v11 uses the same
label-concordance gate as a write-enable: uncertified queries keep only the
frozen-MiniLM anchor. That is crossed with PairMSE-to-t vs PairMSE-to-σ*.
"""

import csv
import datetime as dt
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


BUILD_ID = "paper1-compact-objective-benchmark-v11-20260816"
CANDIDATE_ARM = "certified_only_frontier"
CONFIG: dict[str, Any] = {
    "protocol": "paper1_compact_objective_benchmark_v11_20260816",
    "protocol_document_sha256": "776cbff68cb416c257aefae6083f1e0cc424b3536877e6ec96b0ebbe0c1ecccb",
    "build_id": "paper1-compact-objective-benchmark-v11-20260816",
    "confirmatory": False,
    "datasets": ["nfcorpus", "scifact"],
    "allowed_qrels": "train",
    "student_repo": "sentence-transformers/all-MiniLM-L6-v2",
    "student_revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
    "teacher_repo": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "teacher_revision": "c5ee24cb16019beea0893ab7796b1df96625c6b8",
    "student_parameters": 22_700_000,
    "teacher_parameters": 22_700_000,
    "embedding_dimension": 384,
    "partition_fractions": {"update": 0.60, "validation": 0.20, "evaluation": 0.20},
    "partition_seed": 20260816,
    "seeds": [13, 17, 23, 29, 31],
    "arms": [
        "supervised_only",
        "static_forward_kl",
        "opd_forward_kl",
        "opd_margin_mse",
        "opd_pair_mse",
        "frontier_certified_opd",
        "certified_only_pair_mse",
        "certified_only_frontier",
    ],
    "kd_arms": [
        "static_forward_kl",
        "opd_forward_kl",
        "opd_margin_mse",
        "opd_pair_mse",
        "frontier_certified_opd",
        "certified_only_pair_mse",
        "certified_only_frontier",
    ],
    "projected_arms": ["frontier_certified_opd", "certified_only_frontier"],
    "certified_only_arms": ["certified_only_pair_mse", "certified_only_frontier"],
    "epochs": 2,
    "batch_size": 16,
    "candidate_k": 32,
    "served_n": 10,
    "supervised_negatives": 8,
    "max_length": 256,
    "student_temperature": 0.05,
    "teacher_temperature": 1.0,
    "supervised_weight": 1.0,
    "kd_weight": 1.0,
    "anchor_weight": 0.05,
    "frontier_score_step_eta": 1.0,
    "frontier_projection_steps": 8,
    "frontier_projection_lr": 0.5,
    "frontier_projection_lambda": 1.0,
    "frontier_projection_proximity": 0.01,
    "optimizer": {
        "name": "AdamW",
        "lr": 2e-5,
        "weight_decay": 0.01,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
    },
    "gradient_clip_norm": 1.0,
    "teacher_batch_size": 256,
    "encoder_batch_size": 256,
    "teacher_validity_queries": 128,
    "teacher_validity_point_gate": 0.55,
    "teacher_validity_lcb_gate": 0.50,
    "bootstrap_replicates": 10_000,
    "recall_noninferiority_margin": -0.005,
    "archive_name": "opd_exploratory_data_20260814.zip",
    "archive_sha256": "80ea73aca5e76d3513d68ab56167fade98d8ede1fac1f4e4d88a1a16bfb84b76",
    "archive_search_roots": [
        "/content/drive/MyDrive/OPD/paper1_routability/exploratory_data",
        "/content/drive/MyDrive/paper1_routability/exploratory_data",
        "/content/drive/MyDrive/OPD/exploratory_data",
        "/content/drive/MyDrive/exploratory_data",
    ],
    "result_drive_root": "/content/drive/MyDrive/OPD/paper1_routability/compact_objective_results",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


PROTOCOL_HASH = sha256_bytes(canonical_json(CONFIG).encode("utf-8"))


def atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)
    return path


def atomic_json(path: Path, value: Any) -> Path:
    return atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def stable_seed(*parts: Any) -> int:
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)


def configure_runtime() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark must run on a CUDA Colab runtime")
    random.seed(int(CONFIG["partition_seed"]))
    np.random.seed(int(CONFIG["partition_seed"]))
    torch.manual_seed(int(CONFIG["partition_seed"]))
    torch.cuda.manual_seed_all(int(CONFIG["partition_seed"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    properties = torch.cuda.get_device_properties(0)
    return {
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "vram_gib": properties.total_memory / (2**30),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "attention_backend": "math_sdpa/eager",
        "tf32": False,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def resolve_archive() -> Path:
    roots = [Path(value) for value in CONFIG["archive_search_roots"]]
    candidates = [root / str(CONFIG["archive_name"]) for root in roots]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected exactly one approved archive; found "
            f"{list(map(str, matches))}. Checked {list(map(str, candidates))}"
        )
    observed = sha256_file(matches[0])
    if observed != CONFIG["archive_sha256"]:
        raise ValueError(f"Archive SHA256 mismatch: expected {CONFIG['archive_sha256']}, got {observed}")
    return matches[0]


def normalized_member(name: str) -> PurePosixPath:
    value = name.replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive member: {name!r}")
    clean = PurePosixPath(*[part for part in path.parts if part not in {"", "."}])
    if not clean.parts:
        raise ValueError(f"Empty archive member: {name!r}")
    return clean


def extract_bundle(archive: Path) -> Path:
    extraction_root = Path("/content/paper1_compact_objective_input")
    if extraction_root.exists():
        resolved = extraction_root.resolve()
        if resolved != Path("/content/paper1_compact_objective_input"):
            raise RuntimeError(f"Refusing unexpected extraction target {resolved}")
        shutil.rmtree(resolved)
    extraction_root.mkdir(parents=True)
    with zipfile.ZipFile(archive) as handle:
        seen: set[PurePosixPath] = set()
        for info in handle.infolist():
            relative = normalized_member(info.filename)
            if relative in seen:
                raise ValueError(f"Duplicate normalized archive member: {relative}")
            seen.add(relative)
            destination = extraction_root.joinpath(*relative.parts)
            if info.is_dir() or info.filename.endswith(("/", "\\")):
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info, "r") as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    candidates = []
    for manifest in extraction_root.rglob("SHA256SUMS.json"):
        root = manifest.parent
        if all((root / "data" / corpus).is_dir() for corpus in CONFIG["datasets"]):
            candidates.append(root)
    if len(candidates) != 1:
        discovered = sorted(str(path.relative_to(extraction_root)) for path in extraction_root.rglob("*"))
        raise FileNotFoundError(
            f"Expected one extracted data bundle, found {list(map(str, candidates))}; "
            f"sample={discovered[:60]}"
        )
    return candidates[0]


def verify_inner_manifest(bundle_root: Path) -> dict[str, Any]:
    manifest_path = bundle_root / "SHA256SUMS.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list):
        raise TypeError("SHA256SUMS.json must contain a list")
    failures: list[dict[str, str]] = []
    verified = 0
    for entry in entries:
        raw_path = str(entry.get("path", entry.get("file", "")))
        relative = normalized_member(raw_path)
        target = bundle_root.joinpath(*relative.parts)
        expected = str(entry.get("sha256", "")).lower()
        if not target.is_file():
            failures.append({"path": str(relative), "error": "missing"})
            continue
        observed = sha256_file(target)
        if observed != expected:
            failures.append({"path": str(relative), "expected": expected, "observed": observed})
        else:
            verified += 1
    if failures:
        raise ValueError(f"Inner manifest verification failed: {failures[:10]}")
    return {"manifest_sha256": sha256_file(manifest_path), "verified_files": verified}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    return rows


def load_corpus(bundle_root: Path, corpus_name: str) -> dict[str, Any]:
    root = bundle_root / "data" / corpus_name
    forbidden = [root / "qrels" / "dev.tsv", root / "qrels" / "test.tsv"]
    qrels_path = root / "qrels" / "train.tsv"
    if not qrels_path.is_file():
        raise FileNotFoundError(qrels_path)
    documents: dict[str, str] = {}
    for row in read_jsonl(root / "corpus.jsonl"):
        did = str(row["_id"])
        documents[did] = f"{str(row.get('title', '')).strip()}\n{str(row.get('text', '')).strip()}".strip()
    all_queries = {str(row["_id"]): str(row["text"]).strip() for row in read_jsonl(root / "queries.jsonl")}
    qrels: dict[str, dict[str, float]] = defaultdict(dict)
    with qrels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"query-id", "corpus-id", "score"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected qrels header: {reader.fieldnames}")
        for row in reader:
            score = float(row["score"])
            if score > 0:
                qrels[str(row["query-id"])][str(row["corpus-id"])] = score
    queries = {qid: all_queries[qid] for qid in qrels}
    if any(did not in documents for rels in qrels.values() for did in rels):
        raise ValueError(f"{corpus_name} qrels reference missing documents")
    return {
        "name": corpus_name,
        "root": str(root),
        "documents": documents,
        "queries": queries,
        "qrels": dict(qrels),
        "opened_qrels": str(qrels_path),
        "forbidden_qrels_exist_but_were_not_opened": [str(path) for path in forbidden if path.exists()],
        "hashes": {
            "corpus": sha256_file(root / "corpus.jsonl"),
            "queries": sha256_file(root / "queries.jsonl"),
            "train_qrels": sha256_file(qrels_path),
        },
    }


def split_query_ids(corpus_name: str, query_ids: Sequence[str]) -> dict[str, list[str]]:
    ordered = sorted(
        map(str, query_ids),
        key=lambda qid: sha256_bytes(
            f"{CONFIG['partition_seed']}\x1f{corpus_name}\x1f{qid}".encode("utf-8")
        ),
    )
    n_update = int(math.floor(len(ordered) * float(CONFIG["partition_fractions"]["update"])))
    n_validation = int(math.floor(len(ordered) * float(CONFIG["partition_fractions"]["validation"])))
    parts = {
        "update": ordered[:n_update],
        "validation": ordered[n_update : n_update + n_validation],
        "evaluation": ordered[n_update + n_validation :],
    }
    if min(map(len, parts.values())) < 1:
        raise ValueError(f"Insufficient queries for partition: {dict(map(lambda x: (x[0], len(x[1])), parts.items()))}")
    flattened = [qid for values in parts.values() for qid in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(ordered):
        raise AssertionError("Query partition is not disjoint and exhaustive")
    return parts


def load_encoder(snapshot: str | Path) -> torch.nn.Module:
    try:
        model = AutoModel.from_pretrained(str(snapshot), local_files_only=True, attn_implementation="eager")
    except TypeError:
        model = AutoModel.from_pretrained(str(snapshot), local_files_only=True)
    return model.to("cuda")


def mean_pool(model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
    hidden = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
    return torch.nn.functional.normalize(pooled.float(), p=2, dim=1)


def tokenize(tokenizer: Any, texts: Sequence[str]) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=int(CONFIG["max_length"]),
        return_tensors="pt",
    )
    return {key: value.to("cuda") for key, value in encoded.items()}


def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    batch_size: int,
    gradients: bool = False,
) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    context = torch.enable_grad if gradients else torch.inference_mode
    for start in range(0, len(texts), batch_size):
        tokens = tokenize(tokenizer, texts[start : start + batch_size])
        with context(), torch.autocast("cuda", dtype=torch.bfloat16):
            pooled = mean_pool(model(**tokens), tokens["attention_mask"])
        rows.append(pooled if gradients else pooled.detach())
    if not rows:
        raise ValueError("Cannot encode an empty list")
    return torch.cat(rows, dim=0)


def exact_topk(query_embeddings: torch.Tensor, document_embeddings: torch.Tensor, k: int) -> torch.Tensor:
    if k > document_embeddings.shape[0]:
        raise ValueError("candidate k exceeds corpus size")
    return torch.topk(query_embeddings @ document_embeddings.T, k=k, dim=1, sorted=True).indices


class TeacherScorer:
    def __init__(self, snapshot: str | Path, cache_path: Path, corpus_name: str) -> None:
        self.corpus_name = corpus_name
        self.cache_path = cache_path
        self.cache: dict[str, float] = {}
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("protocol_hash") == PROTOCOL_HASH:
                self.cache = {str(key): float(value) for key, value in payload.get("scores", {}).items()}
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                str(snapshot), local_files_only=True, attn_implementation="eager"
            )
        except TypeError:
            model = AutoModelForSequenceClassification.from_pretrained(str(snapshot), local_files_only=True)
        self.model = model.to("cuda").eval()
        self.physical_misses = 0

    def _key(self, qid: str, did: str) -> str:
        return f"{self.corpus_name}\x1f{qid}\x1f{did}"

    def score_grid(
        self,
        query_ids: Sequence[str],
        candidate_rows: np.ndarray,
        queries: Mapping[str, str],
        document_ids: Sequence[str],
        documents: Mapping[str, str],
    ) -> tuple[np.ndarray, int]:
        missing_keys: list[str] = []
        missing_pairs: list[tuple[str, str]] = []
        for qid, row in zip(query_ids, candidate_rows):
            for index in row:
                did = document_ids[int(index)]
                key = self._key(qid, did)
                if key not in self.cache:
                    missing_keys.append(key)
                    missing_pairs.append((queries[qid], documents[did]))
        unique: dict[str, tuple[str, str]] = {}
        for key, pair in zip(missing_keys, missing_pairs):
            unique.setdefault(key, pair)
        keys = list(unique)
        pairs = [unique[key] for key in keys]
        for start in range(0, len(pairs), int(CONFIG["teacher_batch_size"])):
            batch = pairs[start : start + int(CONFIG["teacher_batch_size"])]
            encoded = self.tokenizer(
                [query for query, _ in batch],
                [document for _, document in batch],
                padding=True,
                truncation=True,
                max_length=int(CONFIG["max_length"]),
                return_tensors="pt",
            )
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(**encoded).logits
            if logits.shape[-1] == 1:
                values = logits[:, 0]
            elif logits.shape[-1] == 2:
                values = logits[:, 1] - logits[:, 0]
            else:
                raise ValueError(f"Unsupported teacher output shape {tuple(logits.shape)}")
            for key, value in zip(keys[start : start + len(batch)], values.float().cpu().tolist()):
                self.cache[key] = float(value)
        new_misses = len(keys)
        self.physical_misses += new_misses
        output = np.asarray(
            [
                [self.cache[self._key(qid, document_ids[int(index)])] for index in row]
                for qid, row in zip(query_ids, candidate_rows)
            ],
            dtype=np.float32,
        )
        return output, new_misses

    def save(self) -> None:
        atomic_json(
            self.cache_path,
            {
                "protocol_hash": PROTOCOL_HASH,
                "teacher_repo": CONFIG["teacher_repo"],
                "teacher_revision": CONFIG["teacher_revision"],
                "corpus": self.corpus_name,
                "scores": self.cache,
            },
        )

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def teacher_validity(
    corpus: Mapping[str, Any],
    partition: Mapping[str, list[str]],
    document_ids: Sequence[str],
    base_rankings: Mapping[str, np.ndarray],
    scorer: TeacherScorer,
) -> dict[str, Any]:
    document_to_index = {did: index for index, did in enumerate(document_ids)}
    qids = partition["validation"][: int(CONFIG["teacher_validity_queries"])]
    rows: list[list[int]] = []
    used_qids: list[str] = []
    for qid in qids:
        relevant = set(corpus["qrels"][qid])
        positive = sorted(relevant, key=lambda did: stable_seed("valid-positive", qid, did))[0]
        negative = next(document_ids[int(index)] for index in base_rankings[qid] if document_ids[int(index)] not in relevant)
        rows.append([document_to_index[positive], document_to_index[negative]])
        used_qids.append(qid)
    scores, misses = scorer.score_grid(
        used_qids,
        np.asarray(rows, dtype=np.int64),
        corpus["queries"],
        document_ids,
        corpus["documents"],
    )
    successes = int(np.sum(scores[:, 0] > scores[:, 1]))
    ties = int(np.sum(scores[:, 0] == scores[:, 1]))
    low, high = wilson_interval(successes, len(used_qids))
    point = successes / len(used_qids)
    return {
        "queries": len(used_qids),
        "successes": successes,
        "ties": ties,
        "pair_accuracy": point,
        "wilson_95": [low, high],
        "physical_cache_misses": misses,
        "passed": point > float(CONFIG["teacher_validity_point_gate"])
        and low > float(CONFIG["teacher_validity_lcb_gate"]),
    }


def dcg(ranking: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    return sum(
        (2.0 ** float(qrels.get(did, 0.0)) - 1.0) / math.log2(rank + 1.0)
        for rank, did in enumerate(ranking[:k], 1)
    )


def per_query_metrics(ranking: Sequence[str], qrels: Mapping[str, float]) -> dict[str, float]:
    relevant = {did for did, score in qrels.items() if float(score) > 0}
    ideal = sorted((float(score) for score in qrels.values() if float(score) > 0), reverse=True)[:10]
    idcg = sum((2.0**score - 1.0) / math.log2(rank + 1.0) for rank, score in enumerate(ideal, 1))
    ndcg10 = dcg(ranking, qrels, 10) / idcg if idcg else 0.0
    recall100 = len(relevant.intersection(ranking[:100])) / len(relevant) if relevant else 0.0
    first = next((rank for rank, did in enumerate(ranking[:10], 1) if did in relevant), None)
    mrr10 = 1.0 / first if first is not None else 0.0
    hits = 0
    precision_sum = 0.0
    for rank, did in enumerate(ranking[:100], 1):
        if did in relevant:
            hits += 1
            precision_sum += hits / rank
    map100 = precision_sum / len(relevant) if relevant else 0.0
    return {"ndcg@10": ndcg10, "recall@100": recall100, "mrr@10": mrr10, "map@100": map100}


def evaluate_model(
    model: torch.nn.Module,
    tokenizer: Any,
    query_ids: Sequence[str],
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, float]],
    document_ids: Sequence[str],
    document_embeddings: torch.Tensor,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    was_training = model.training
    model.eval()
    output: dict[str, dict[str, float]] = {}
    for start in range(0, len(query_ids), int(CONFIG["encoder_batch_size"])):
        batch_ids = list(query_ids[start : start + int(CONFIG["encoder_batch_size"])])
        embeddings = encode_texts(
            model,
            tokenizer,
            [queries[qid] for qid in batch_ids],
            batch_size=len(batch_ids),
        )
        top = exact_topk(embeddings, document_embeddings, min(100, len(document_ids))).cpu().numpy()
        for qid, row in zip(batch_ids, top):
            ranking = [document_ids[int(index)] for index in row]
            output[qid] = per_query_metrics(ranking, qrels[qid])
    if was_training:
        model.train()
    aggregate = {
        metric: float(np.mean([values[metric] for values in output.values()]))
        for metric in ("ndcg@10", "recall@100", "mrr@10", "map@100")
    }
    aggregate["queries"] = float(len(output))
    return aggregate, output


def supervised_rows(
    corpus: Mapping[str, Any],
    update_ids: Sequence[str],
    document_ids: Sequence[str],
    base_rankings: Mapping[str, np.ndarray],
    seed: int,
) -> dict[str, list[int]]:
    document_to_index = {did: index for index, did in enumerate(document_ids)}
    result: dict[str, list[int]] = {}
    for qid in update_ids:
        relevant = set(corpus["qrels"][qid])
        positive = sorted(relevant, key=lambda did: stable_seed("positive", seed, qid, did))[0]
        negatives = [
            int(index)
            for index in base_rankings[qid]
            if document_ids[int(index)] not in relevant
        ][: int(CONFIG["supervised_negatives"])]
        if len(negatives) != int(CONFIG["supervised_negatives"]):
            raise ValueError(f"Not enough supervised negatives for {qid}")
        result[qid] = [document_to_index[positive], *negatives]
    return result


def pair_mask(width: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(width, width, dtype=torch.bool, device=device), diagonal=1)


def pair_mse_loss(standardized_student: torch.Tensor, standardized_teacher: torch.Tensor) -> torch.Tensor:
    student_diff = standardized_student.unsqueeze(2) - standardized_student.unsqueeze(1)
    teacher_diff = standardized_teacher.unsqueeze(2) - standardized_teacher.unsqueeze(1)
    mask = pair_mask(standardized_student.shape[1], standardized_student.device)
    return torch.nn.functional.mse_loss(student_diff[:, mask], teacher_diff[:, mask])


def pair_mse_per_query(standardized_student: torch.Tensor, standardized_teacher: torch.Tensor) -> torch.Tensor:
    student_diff = standardized_student.unsqueeze(2) - standardized_student.unsqueeze(1)
    teacher_diff = standardized_teacher.unsqueeze(2) - standardized_teacher.unsqueeze(1)
    mask = pair_mask(standardized_student.shape[1], standardized_student.device)
    error = (student_diff - teacher_diff).pow(2)
    return error[:, mask].mean(dim=1)


def margin_mse_per_query(standardized_student: torch.Tensor, standardized_teacher: torch.Tensor) -> torch.Tensor:
    anchor = torch.argmax(standardized_teacher, dim=1, keepdim=True)
    student_margin = standardized_student.gather(1, anchor) - standardized_student
    teacher_margin = standardized_teacher.gather(1, anchor) - standardized_teacher
    mask = torch.ones_like(student_margin, dtype=torch.bool).scatter_(1, anchor, False)
    return ((student_margin - teacher_margin).pow(2) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def standardize_scores(scores: torch.Tensor) -> torch.Tensor:
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


def label_concordance_gate(
    teacher_scores: torch.Tensor,
    candidate_index: torch.Tensor,
    positive_index: torch.Tensor,
) -> torch.Tensor:
    """1 iff the supervised positive is in-slate and in the teacher's top-N."""
    match = candidate_index == positive_index.unsqueeze(1)
    in_slate = match.any(dim=1)
    positive_slot = match.long().argmax(dim=1)
    order = torch.argsort(teacher_scores, dim=1, descending=True)
    rank = (order == positive_slot.unsqueeze(1)).long().argmax(dim=1)
    certified = in_slate & (rank < int(CONFIG["served_n"]))
    return certified.float()


def certified_teacher_target(
    standardized_student: torch.Tensor,
    standardized_teacher: torch.Tensor,
    candidate_index: torch.Tensor,
    positive_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v6 target: teacher scores rewritten toward sigma* on label-certified queries."""
    gate = label_concordance_gate(standardized_teacher, candidate_index, positive_index)
    landing = virtual_pair_mse_landing(standardized_student, standardized_teacher)
    projected = project_score_displacement(landing, standardized_teacher, gate)
    rewritten = (1.0 - gate.unsqueeze(1)) * standardized_teacher + gate.unsqueeze(1) * projected
    return rewritten.detach(), gate.detach()


def kd_objective(
    arm: str,
    student_scores: torch.Tensor,
    teacher_scores: torch.Tensor,
    candidate_index: torch.Tensor | None = None,
    positive_index: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    student = student_scores.float() / float(CONFIG["student_temperature"])
    teacher = teacher_scores.float() / float(CONFIG["teacher_temperature"])
    extras: dict[str, float] = {}
    if arm in {"static_forward_kl", "opd_forward_kl"}:
        loss = torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(student, dim=1),
            torch.nn.functional.softmax(teacher, dim=1),
            reduction="batchmean",
        )
        return loss, extras
    standardized_student = standardize_scores(student)
    standardized_teacher = standardize_scores(teacher)
    if arm == "opd_margin_mse":
        return margin_mse_per_query(standardized_student, standardized_teacher).mean(), extras
    if arm == "opd_pair_mse":
        return pair_mse_loss(standardized_student, standardized_teacher), extras
    if arm in CONFIG["projected_arms"]:
        if candidate_index is None or positive_index is None:
            raise ValueError("The certified projection needs candidate slots and the supervised positive")
        with torch.autocast("cuda", enabled=False):
            student_f = standardized_student.float()
            teacher_f = standardized_teacher.float()
            rewritten, gate = certified_teacher_target(
                student_f,
                teacher_f,
                candidate_index,
                positive_index,
            )
            # stopgrad: sigma* is detached; the hinge never enters the encoder graph.
            loss = pair_mse_loss(student_f, rewritten)
        extras["mean_projection_gate"] = float(gate.mean().cpu())
        return loss, extras
    raise KeyError(f"Unknown KD objective arm {arm!r}")


def frontier_residual_per_query(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Equal-weight FPD hinge on teacher top-N vs rest. Shape: (batch,).

    Confidence tanh(|Δt|/2) is detached. This is not the v1 exponential kernel.
    """
    order = torch.argsort(teacher, dim=1, descending=True)
    n = min(int(CONFIG["served_n"]), student.shape[1] - 1)
    top = order[:, :n]
    bottom = order[:, n:]
    student_top = student.gather(1, top).unsqueeze(2)
    student_bottom = student.gather(1, bottom).unsqueeze(1)
    teacher_top = teacher.gather(1, top).unsqueeze(2)
    teacher_bottom = teacher.gather(1, bottom).unsqueeze(1)
    wrong_order_gap = student_bottom - student_top
    confidence = torch.tanh(torch.abs((teacher_top - teacher_bottom).detach()) / 2.0)
    weighted = confidence * torch.nn.functional.softplus(wrong_order_gap)
    return weighted.sum(dim=(1, 2)) / confidence.sum(dim=(1, 2)).clamp_min(1e-6)


def virtual_pair_mse_landing(
    standardized_student: torch.Tensor,
    standardized_teacher: torch.Tensor,
) -> torch.Tensor:
    """Score-space image of p_KD: one detached PairMSE step from the current student."""
    scores = standardized_student.detach().float().requires_grad_(True)
    teacher = standardized_teacher.detach().float()
    loss = pair_mse_per_query(scores, teacher).sum()
    (gradient,) = torch.autograd.grad(loss, scores)
    return (scores - float(CONFIG["frontier_score_step_eta"]) * gradient).detach()


def project_score_displacement(
    landing: torch.Tensor,
    standardized_teacher: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Project s_KD toward a lower served-prefix residual; identity when gate=0."""
    target = landing.detach()
    teacher = standardized_teacher.detach()
    mu = gate.detach().reshape(-1)
    sigma = target.clone().requires_grad_(True)
    step = float(CONFIG["frontier_projection_lr"])
    lam = float(CONFIG["frontier_projection_lambda"])
    proximity_weight = float(CONFIG["frontier_projection_proximity"])
    width = float(sigma.shape[1])
    for _ in range(int(CONFIG["frontier_projection_steps"])):
        proximity = ((sigma - target) ** 2).sum(dim=1) / width
        residual = frontier_residual_per_query(sigma, teacher)
        objective = (proximity_weight * proximity + lam * mu * residual).sum()
        (gradient,) = torch.autograd.grad(objective, sigma)
        sigma = (sigma - step * gradient).detach().requires_grad_(True)
    return sigma.detach()


def train_unit(
    arm: str,
    seed: int,
    corpus: Mapping[str, Any],
    partition: Mapping[str, list[str]],
    student_snapshot: str | Path,
    student_tokenizer: Any,
    document_ids: Sequence[str],
    document_embeddings: torch.Tensor,
    base_query_embeddings: Mapping[str, torch.Tensor],
    base_rankings: Mapping[str, np.ndarray],
    scorer: TeacherScorer,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = load_encoder(student_snapshot)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(CONFIG["optimizer"]["lr"]),
        betas=tuple(CONFIG["optimizer"]["betas"]),
        eps=float(CONFIG["optimizer"]["eps"]),
        weight_decay=float(CONFIG["optimizer"]["weight_decay"]),
    )
    fixed_supervision = supervised_rows(corpus, partition["update"], document_ids, base_rankings, seed)
    logical_teacher_scores = 0
    physical_misses = 0
    losses: list[float] = []
    supervised_losses: list[float] = []
    kd_losses: list[float] = []
    anchor_losses: list[float] = []
    projection_gates: list[float] = []
    write_rates: list[float] = []
    candidate_events = 0
    candidate_overlap: list[float] = []
    previous_candidates: dict[str, set[int]] = {}
    updates = 0
    start_time = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(int(CONFIG["epochs"])):
        rng = np.random.default_rng(stable_seed("order", seed, epoch))
        ordered = np.asarray(partition["update"], dtype=object)[rng.permutation(len(partition["update"]))].tolist()
        for batch_start in range(0, len(ordered), int(CONFIG["batch_size"])):
            batch_ids = [str(qid) for qid in ordered[batch_start : batch_start + int(CONFIG["batch_size"])]]
            model.eval()
            current_embeddings = encode_texts(
                model,
                student_tokenizer,
                [corpus["queries"][qid] for qid in batch_ids],
                batch_size=len(batch_ids),
            )
            if arm == "static_forward_kl":
                candidates = np.stack([base_rankings[qid][: int(CONFIG["candidate_k"])] for qid in batch_ids])
            else:
                candidates = exact_topk(
                    current_embeddings, document_embeddings, int(CONFIG["candidate_k"])
                ).cpu().numpy()
            for qid, row in zip(batch_ids, candidates):
                current = set(map(int, row))
                if qid in previous_candidates:
                    union = current | previous_candidates[qid]
                    candidate_overlap.append(len(current & previous_candidates[qid]) / len(union))
                previous_candidates[qid] = current
                candidate_events += 1
            teacher_values: np.ndarray | None = None
            if arm in CONFIG["kd_arms"]:
                teacher_values, misses = scorer.score_grid(
                    batch_ids,
                    candidates,
                    corpus["queries"],
                    document_ids,
                    corpus["documents"],
                )
                logical_teacher_scores += int(candidates.size)
                physical_misses += misses
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tokens = tokenize(student_tokenizer, [corpus["queries"][qid] for qid in batch_ids])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                adapted = mean_pool(model(**tokens), tokens["attention_mask"])
                supervised_index = torch.as_tensor(
                    [fixed_supervision[qid] for qid in batch_ids], dtype=torch.long, device="cuda"
                )
                supervised_documents = document_embeddings[supervised_index]
                supervised_logits = torch.einsum("bd,bnd->bn", adapted, supervised_documents) / float(
                    CONFIG["student_temperature"]
                )
                supervised_loss = torch.nn.functional.cross_entropy(
                    supervised_logits, torch.zeros(len(batch_ids), dtype=torch.long, device="cuda")
                )
                base_batch = torch.stack([base_query_embeddings[qid] for qid in batch_ids]).to("cuda")
                anchor_loss = (1.0 - torch.sum(adapted * base_batch, dim=1)).mean()
                kd_loss = torch.zeros((), device="cuda")
                if teacher_values is not None:
                    candidate_index = torch.as_tensor(candidates, dtype=torch.long, device="cuda")
                    candidate_documents = document_embeddings[candidate_index]
                    student_scores = torch.einsum("bd,bkd->bk", adapted, candidate_documents)
                    teacher_tensor = torch.as_tensor(teacher_values, dtype=torch.float32, device="cuda")
                    if arm in CONFIG["certified_only_arms"]:
                        with torch.autocast("cuda", enabled=False):
                            student_f = standardize_scores(
                                student_scores.float() / float(CONFIG["student_temperature"])
                            )
                            teacher_f = standardize_scores(
                                teacher_tensor.float() / float(CONFIG["teacher_temperature"])
                            )
                            gate = label_concordance_gate(
                                teacher_f, candidate_index, supervised_index[:, 0]
                            )
                            if arm == "certified_only_frontier":
                                rewritten, _ = certified_teacher_target(
                                    student_f,
                                    teacher_f,
                                    candidate_index,
                                    supervised_index[:, 0],
                                )
                                kd_i = pair_mse_per_query(student_f, rewritten)
                                projection_gates.append(float(gate.mean().cpu()))
                            else:
                                kd_i = pair_mse_per_query(student_f, teacher_f)
                            supervised_i = torch.nn.functional.cross_entropy(
                                supervised_logits.float(),
                                torch.zeros(len(batch_ids), dtype=torch.long, device="cuda"),
                                reduction="none",
                            )
                            supervised_loss = (gate * supervised_i).mean()
                            kd_loss = (gate * kd_i).mean()
                        write_rates.append(float(gate.mean().detach().cpu()))
                    else:
                        kd_loss, kd_extras = kd_objective(
                            arm,
                            student_scores,
                            teacher_tensor,
                            candidate_index,
                            supervised_index[:, 0],
                        )
                        if "mean_projection_gate" in kd_extras:
                            projection_gates.append(float(kd_extras["mean_projection_gate"]))
                loss = (
                    float(CONFIG["supervised_weight"]) * supervised_loss
                    + float(CONFIG["kd_weight"]) * kd_loss
                    + float(CONFIG["anchor_weight"]) * anchor_loss
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(CONFIG["gradient_clip_norm"]))
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach().cpu()))
            supervised_losses.append(float(supervised_loss.detach().cpu()))
            kd_losses.append(float(kd_loss.detach().cpu()))
            anchor_losses.append(float(anchor_loss.detach().cpu()))
        write_note = f" write={np.mean(write_rates):.3f}" if write_rates else ""
        print(
            f"[{corpus['name']}] {arm} seed={seed} epoch={epoch + 1}/{CONFIG['epochs']} "
            f"updates={updates} mean_loss={np.mean(losses):.6f}{write_note}",
            flush=True,
        )
    aggregate, per_query = evaluate_model(
        model,
        student_tokenizer,
        partition["evaluation"],
        corpus["queries"],
        corpus["qrels"],
        document_ids,
        document_embeddings,
    )
    duration = time.perf_counter() - start_time
    peak_vram = torch.cuda.max_memory_allocated() / (2**30)
    del optimizer
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "completed": True,
        "protocol_hash": PROTOCOL_HASH,
        "corpus": corpus["name"],
        "arm": arm,
        "seed": seed,
        "metrics": aggregate,
        "per_query": per_query,
        "training": {
            "epochs": int(CONFIG["epochs"]),
            "updates": updates,
            "mean_loss": float(np.mean(losses)),
            "mean_supervised_loss": float(np.mean(supervised_losses)),
            "mean_kd_loss": float(np.mean(kd_losses)),
            "mean_anchor_loss": float(np.mean(anchor_losses)),
            "mean_projection_gate": float(np.mean(projection_gates)) if projection_gates else None,
            "mean_write_rate": float(np.mean(write_rates)) if write_rates else None,
            "duration_seconds": duration,
            "peak_allocated_vram_gib": peak_vram,
        },
        "candidate_audit": {
            "policy": "static_initial" if arm == "static_forward_kl" else "current_exact",
            "events": candidate_events,
            "mean_consecutive_jaccard": float(np.mean(candidate_overlap)) if candidate_overlap else None,
            "candidate_k": int(CONFIG["candidate_k"]),
        },
        "teacher_budget": {
            "logical_scores": logical_teacher_scores,
            "physical_cache_misses": physical_misses,
        },
    }


def crossed_bootstrap(
    left: Mapping[int, Mapping[str, Mapping[str, float]]],
    right: Mapping[int, Mapping[str, Mapping[str, float]]],
    metric: str,
    seed: int,
) -> dict[str, Any]:
    seeds = sorted(set(left).intersection(right))
    if seeds != sorted(map(int, CONFIG["seeds"])):
        raise ValueError(f"Incomplete paired seeds: {seeds}")
    qids = sorted(set(left[seeds[0]]).intersection(right[seeds[0]]))
    if any(set(left[s]) != set(qids) or set(right[s]) != set(qids) for s in seeds):
        raise ValueError("Paired bootstrap query sets differ")
    differences = np.asarray(
        [[left[s][qid][metric] - right[s][qid][metric] for qid in qids] for s in seeds],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(int(CONFIG["bootstrap_replicates"]), dtype=np.float64)
    for index in range(len(draws)):
        seed_rows = rng.integers(0, len(seeds), size=len(seeds))
        query_columns = rng.integers(0, len(qids), size=len(qids))
        draws[index] = differences[np.ix_(seed_rows, query_columns)].mean()
    seed_effects = differences.mean(axis=1)
    return {
        "effect": float(differences.mean()),
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "one_sided_95_lcb": float(np.quantile(draws, 0.05)),
        "seed_effects": {str(s): float(value) for s, value in zip(seeds, seed_effects)},
        "positive_seeds": int(np.sum(seed_effects > 0)),
        "paired_seeds": seeds,
        "paired_queries": len(qids),
        "bootstrap_replicates": len(draws),
        "design": "crossed_seed_by_query_cartesian",
    }


def equal_corpus_macro_bootstrap(
    all_per_query: Mapping[str, Mapping[str, Mapping[int, Mapping[str, Mapping[str, float]]]]],
    left_arm: str,
    right_arm: str,
    metric: str,
    seed: int,
) -> dict[str, Any]:
    seeds = sorted(map(int, CONFIG["seeds"]))
    matrices: dict[str, np.ndarray] = {}
    query_counts: dict[str, int] = {}
    for corpus in CONFIG["datasets"]:
        left = all_per_query[corpus][left_arm]
        right = all_per_query[corpus][right_arm]
        if sorted(set(left).intersection(right)) != seeds:
            raise ValueError(f"Incomplete macro seeds for {corpus}")
        qids = sorted(set(left[seeds[0]]).intersection(right[seeds[0]]))
        if any(set(left[s]) != set(qids) or set(right[s]) != set(qids) for s in seeds):
            raise ValueError(f"Macro paired query sets differ for {corpus}")
        matrices[corpus] = np.asarray(
            [[left[s][qid][metric] - right[s][qid][metric] for qid in qids] for s in seeds],
            dtype=np.float64,
        )
        query_counts[corpus] = len(qids)
    rng = np.random.default_rng(seed)
    draws = np.empty(int(CONFIG["bootstrap_replicates"]), dtype=np.float64)
    for index in range(len(draws)):
        seed_rows = rng.integers(0, len(seeds), size=len(seeds))
        corpus_means = []
        for corpus in CONFIG["datasets"]:
            matrix = matrices[corpus]
            query_columns = rng.integers(0, matrix.shape[1], size=matrix.shape[1])
            corpus_means.append(matrix[np.ix_(seed_rows, query_columns)].mean())
        draws[index] = float(np.mean(corpus_means))
    per_corpus = {corpus: float(matrix.mean()) for corpus, matrix in matrices.items()}
    return {
        "effect": float(np.mean(list(per_corpus.values()))),
        "ci_95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "one_sided_95_lcb": float(np.quantile(draws, 0.05)),
        "per_corpus_effect": per_corpus,
        "paired_seeds": seeds,
        "paired_queries": query_counts,
        "bootstrap_replicates": len(draws),
        "design": "equal_corpus_macro_with_paired_seed_and_independent_query_resampling",
    }


def build_analysis(run_root: Path, teacher_checks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    all_per_query: dict[str, dict[str, dict[int, Mapping[str, Mapping[str, float]]]]] = {}
    means: dict[str, dict[str, dict[str, float]]] = {}
    budgets: dict[str, dict[str, dict[str, int]]] = {}
    diagnostics: dict[str, dict[str, dict[str, float | None]]] = {}
    for corpus in CONFIG["datasets"]:
        all_per_query[corpus] = defaultdict(dict)
        budgets[corpus] = defaultdict(dict)
        for arm in CONFIG["arms"]:
            for seed in CONFIG["seeds"]:
                path = run_root / corpus / arm / f"seed_{seed}.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                all_per_query[corpus][arm][int(seed)] = payload["per_query"]
                budgets[corpus][str(seed)][arm] = int(payload["teacher_budget"]["logical_scores"])
        initial = json.loads((run_root / corpus / "initial_student.json").read_text(encoding="utf-8"))
        means[corpus] = {"initial_student": initial["metrics"]}
        for arm in CONFIG["arms"]:
            arm_rows = [
                json.loads((run_root / corpus / arm / f"seed_{seed}.json").read_text(encoding="utf-8"))
                for seed in CONFIG["seeds"]
            ]
            means[corpus][arm] = {
                metric: float(np.mean([row["metrics"][metric] for row in arm_rows]))
                for metric in ("ndcg@10", "recall@100", "mrr@10", "map@100")
            }
            diagnostics.setdefault(corpus, {})[arm] = {
                key: (
                    float(np.mean([row["training"][key] for row in arm_rows]))
                    if all(row["training"].get(key) is not None for row in arm_rows)
                    else None
                )
                for key in ("mean_projection_gate", "mean_write_rate")
            }
    comparisons: dict[str, Any] = {}
    baseline_arms = [
        "supervised_only",
        "static_forward_kl",
        "opd_forward_kl",
        "opd_margin_mse",
        "opd_pair_mse",
        "frontier_certified_opd",
        "certified_only_pair_mse",
    ]
    for corpus in CONFIG["datasets"]:
        comparisons[corpus] = {}
        for baseline in baseline_arms:
            comparisons[corpus][f"{CANDIDATE_ARM}_minus_{baseline}"] = {
                metric: crossed_bootstrap(
                    all_per_query[corpus][CANDIDATE_ARM],
                    all_per_query[corpus][baseline],
                    metric,
                    stable_seed("bootstrap", corpus, baseline, metric),
                )
                for metric in ("ndcg@10", "recall@100", "mrr@10")
            }
    comparisons["equal_corpus_macro"] = {}
    for baseline in baseline_arms:
        comparisons["equal_corpus_macro"][f"{CANDIDATE_ARM}_minus_{baseline}"] = {
            metric: equal_corpus_macro_bootstrap(
                all_per_query,
                CANDIDATE_ARM,
                baseline,
                metric,
                stable_seed("macro-bootstrap", baseline, metric),
            )
            for metric in ("ndcg@10", "recall@100", "mrr@10")
        }
    budget_equality: dict[str, Any] = {}
    for corpus in CONFIG["datasets"]:
        rows = []
        passed = True
        for seed in map(str, CONFIG["seeds"]):
            kd_values = {arm: budgets[corpus][seed][arm] for arm in CONFIG["kd_arms"]}
            row_passed = len(set(kd_values.values())) == 1
            passed = passed and row_passed and budgets[corpus][seed]["supervised_only"] == 0
            rows.append({"seed": int(seed), "kd_logical_scores": kd_values, "passed": row_passed})
        budget_equality[corpus] = {"passed": passed, "by_seed": rows}
    uniform = [
        comparisons[corpus][f"{CANDIDATE_ARM}_minus_opd_forward_kl"]["ndcg@10"]
        for corpus in CONFIG["datasets"]
    ]
    macro = comparisons["equal_corpus_macro"]
    recall = [
        comparisons[corpus][f"{CANDIDATE_ARM}_minus_supervised_only"]["recall@100"]
        for corpus in CONFIG["datasets"]
    ]
    gates = {
        "positive_point_vs_uniform_in_each_corpus": all(row["effect"] > 0 for row in uniform),
        "equal_corpus_macro_lcb_vs_uniform_positive": macro[
            f"{CANDIDATE_ARM}_minus_opd_forward_kl"
        ]["ndcg@10"]["ci_95"][0]
        > 0,
        "equal_corpus_macro_lcb_vs_margin_positive": macro[
            f"{CANDIDATE_ARM}_minus_opd_margin_mse"
        ]["ndcg@10"]["ci_95"][0]
        > 0,
        "equal_corpus_macro_lcb_vs_pair_positive": macro[
            f"{CANDIDATE_ARM}_minus_opd_pair_mse"
        ]["ndcg@10"]["ci_95"][0]
        > 0,
        "recall_noninferior_to_supervised_in_each_corpus": all(
            row["one_sided_95_lcb"] > float(CONFIG["recall_noninferiority_margin"]) for row in recall
        ),
        "teacher_validity_both_corpora": all(teacher_checks[corpus]["passed"] for corpus in CONFIG["datasets"]),
        "logical_teacher_budget_equality": all(value["passed"] for value in budget_equality.values()),
    }
    method_claim_eligible = all(gates.values())
    return {
        "protocol_hash": PROTOCOL_HASH,
        "confirmatory": False,
        "claim_boundary": (
            "Exploratory compact-model evidence for using label concordance as a "
            "write-enable on supervised and KD terms, crossed with PairMSE-to-t "
            "vs the v6 certified projection; this is not an FPD validation and "
            "does not supersede the completed frontier study."
        ),
        "means": means,
        "diagnostics": diagnostics,
        "comparisons": comparisons,
        "budget_equality": budget_equality,
        "teacher_validity": teacher_checks,
        "gates": gates,
        "method_claim_eligible": method_claim_eligible,
        "decision": "PROMISING — requires independent confirmation" if method_claim_eligible else "NOT SUPPORTED under the frozen compact benchmark",
    }


def hash_manifest(root: Path, excluded: set[Path]) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path not in excluded and not path.name.endswith(".tmp"):
            records.append(
                {"path": str(path.relative_to(root)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            )
    return records


def select_run_root() -> tuple[Path, str]:
    namespace = Path(str(CONFIG["result_drive_root"])) / PROTOCOL_HASH
    namespace.mkdir(parents=True, exist_ok=True)
    active_path = namespace / "ACTIVE.json"
    session_id: str | None = None
    if active_path.is_file():
        active = json.loads(active_path.read_text(encoding="utf-8"))
        candidate = namespace / str(active.get("session_id", ""))
        if active.get("protocol_hash") == PROTOCOL_HASH and candidate.is_dir() and not (candidate / "COMPLETION.json").exists():
            session_id = str(active["session_id"])
    if session_id is None:
        session_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        atomic_json(active_path, {"protocol_hash": PROTOCOL_HASH, "session_id": session_id})
    root = namespace / session_id
    root.mkdir(parents=True, exist_ok=True)
    return root, session_id


def main() -> int:
    fingerprint = configure_runtime()
    if not Path("/content/drive/MyDrive").is_dir():
        raise FileNotFoundError(
            "Google Drive is not mounted at /content/drive/MyDrive; run the Colab CLI mount action first"
        )
    run_root, session_id = select_run_root()
    atomic_json(
        run_root / "RUN.json",
        {
            "protocol_hash": PROTOCOL_HASH,
            "session_id": session_id,
            "config": CONFIG,
            "environment": fingerprint,
            "started_or_resumed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    print(f"protocol_hash={PROTOCOL_HASH}", flush=True)
    print(f"session_id={session_id}", flush=True)
    print(f"result_root={run_root}", flush=True)
    archive = resolve_archive()
    bundle_root = extract_bundle(archive)
    inner_manifest = verify_inner_manifest(bundle_root)
    atomic_json(
        run_root / "INPUT.json",
        {
            "archive": str(archive),
            "archive_sha256": sha256_file(archive),
            "bundle_root": str(bundle_root),
            "inner_manifest": inner_manifest,
        },
    )
    print("Downloading/resolving pinned compact model snapshots...", flush=True)
    student_snapshot = snapshot_download(
        repo_id=str(CONFIG["student_repo"]), revision=str(CONFIG["student_revision"])
    )
    teacher_snapshot = snapshot_download(
        repo_id=str(CONFIG["teacher_repo"]), revision=str(CONFIG["teacher_revision"])
    )
    student_tokenizer = AutoTokenizer.from_pretrained(student_snapshot, local_files_only=True)
    teacher_checks: dict[str, Mapping[str, Any]] = {}
    for corpus_name in CONFIG["datasets"]:
        print(f"Preparing corpus {corpus_name}...", flush=True)
        corpus = load_corpus(bundle_root, str(corpus_name))
        partition = split_query_ids(str(corpus_name), sorted(corpus["queries"]))
        corpus_root = run_root / str(corpus_name)
        corpus_root.mkdir(parents=True, exist_ok=True)
        atomic_json(
            corpus_root / "partition.json",
            {
                "protocol_hash": PROTOCOL_HASH,
                "corpus": corpus_name,
                "partition": partition,
                "partition_sha256": sha256_bytes(canonical_json(partition).encode("utf-8")),
                "data_hashes": corpus["hashes"],
                "opened_qrels": corpus["opened_qrels"],
                "forbidden_qrels_exist_but_were_not_opened": corpus["forbidden_qrels_exist_but_were_not_opened"],
            },
        )
        document_ids = sorted(corpus["documents"])
        all_query_ids = sorted(corpus["queries"])
        base_model = load_encoder(student_snapshot).eval()
        document_embeddings = encode_texts(
            base_model,
            student_tokenizer,
            [corpus["documents"][did] for did in document_ids],
            batch_size=int(CONFIG["encoder_batch_size"]),
        )
        all_query_matrix = encode_texts(
            base_model,
            student_tokenizer,
            [corpus["queries"][qid] for qid in all_query_ids],
            batch_size=int(CONFIG["encoder_batch_size"]),
        )
        base_query_embeddings = {qid: all_query_matrix[index].detach().cpu() for index, qid in enumerate(all_query_ids)}
        ranking_width = min(
            len(document_ids),
            max(100, int(CONFIG["candidate_k"]), int(CONFIG["supervised_negatives"]) + 64),
        )
        ranking_tensor = exact_topk(all_query_matrix, document_embeddings, ranking_width).cpu().numpy()
        base_rankings = {qid: ranking_tensor[index] for index, qid in enumerate(all_query_ids)}
        initial_path = corpus_root / "initial_student.json"
        if initial_path.is_file():
            initial_existing = json.loads(initial_path.read_text(encoding="utf-8"))
            if (
                initial_existing.get("completed") is not True
                or initial_existing.get("protocol_hash") != PROTOCOL_HASH
                or initial_existing.get("corpus") != corpus_name
            ):
                raise ValueError(f"Invalid resumable initial-student result {initial_path}")
        else:
            aggregate, per_query = evaluate_model(
                base_model,
                student_tokenizer,
                partition["evaluation"],
                corpus["queries"],
                corpus["qrels"],
                document_ids,
                document_embeddings,
            )
            atomic_json(
                initial_path,
                {
                    "completed": True,
                    "protocol_hash": PROTOCOL_HASH,
                    "corpus": corpus_name,
                    "arm": "initial_student",
                    "metrics": aggregate,
                    "per_query": per_query,
                },
            )
        del base_model
        del all_query_matrix
        gc.collect()
        torch.cuda.empty_cache()
        scorer = TeacherScorer(
            teacher_snapshot,
            corpus_root / "teacher_score_cache.json",
            str(corpus_name),
        )
        teacher_check_path = corpus_root / "teacher_validity.json"
        if teacher_check_path.is_file():
            check = json.loads(teacher_check_path.read_text(encoding="utf-8"))
            if check.get("protocol_hash") != PROTOCOL_HASH:
                raise ValueError("Teacher validity protocol hash mismatch")
        else:
            check = {
                "protocol_hash": PROTOCOL_HASH,
                "corpus": corpus_name,
                **teacher_validity(corpus, partition, document_ids, base_rankings, scorer),
            }
            atomic_json(teacher_check_path, check)
            scorer.save()
        teacher_checks[str(corpus_name)] = check
        print(f"[{corpus_name}] teacher_validity={check['passed']} accuracy={check['pair_accuracy']:.4f}", flush=True)
        for arm in CONFIG["arms"]:
            for seed in CONFIG["seeds"]:
                unit_path = corpus_root / str(arm) / f"seed_{seed}.json"
                if unit_path.is_file():
                    existing = json.loads(unit_path.read_text(encoding="utf-8"))
                    if existing.get("completed") is True and existing.get("protocol_hash") == PROTOCOL_HASH:
                        print(f"[{corpus_name}] skip completed {arm} seed={seed}", flush=True)
                        continue
                    raise ValueError(f"Invalid resumable unit {unit_path}")
                print(f"[{corpus_name}] START {arm} seed={seed}", flush=True)
                result = train_unit(
                    str(arm),
                    int(seed),
                    corpus,
                    partition,
                    student_snapshot,
                    student_tokenizer,
                    document_ids,
                    document_embeddings,
                    base_query_embeddings,
                    base_rankings,
                    scorer,
                )
                atomic_json(unit_path, result)
                scorer.save()
                print(f"[{corpus_name}] DONE {arm} seed={seed} metrics={result['metrics']}", flush=True)
        scorer.save()
        scorer.close()
        del document_embeddings
        del base_query_embeddings
        del base_rankings
        del corpus
        gc.collect()
        torch.cuda.empty_cache()
    analysis = build_analysis(run_root, teacher_checks)
    analysis_path = atomic_json(run_root / "ANALYSIS.json", analysis)
    manifest_path = run_root / "MANIFEST.json"
    manifest_sha_path = run_root / "MANIFEST.sha256"
    completion_path = run_root / "COMPLETION.json"
    manifest = hash_manifest(run_root, {manifest_path, manifest_sha_path, completion_path})
    atomic_json(manifest_path, manifest)
    manifest_sha = sha256_file(manifest_path)
    atomic_text(manifest_sha_path, f"{manifest_sha}  MANIFEST.json\n")
    completion = {
        "completed": True,
        "protocol_hash": PROTOCOL_HASH,
        "session_id": session_id,
        "decision": analysis["decision"],
        "method_claim_eligible": analysis["method_claim_eligible"],
        "analysis": str(analysis_path),
        "manifest_sha256": manifest_sha,
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    atomic_json(completion_path, completion)
    print(json.dumps(completion, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
