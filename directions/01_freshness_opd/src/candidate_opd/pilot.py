from __future__ import annotations

import gc
import hashlib
import json
import math
import time
import copy
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .data import RetrievalDataset, load_beir_dataset
from .encoders import CrossEncoderTeacher, MeanPoolingEncoder
from .metrics import evaluate_run, ndcg_at_k, recall_at_k, reciprocal_rank


ARMS_WITH_KD = {
    "static_diverse_kd",
    "fresh_current_kd",
    "mixed_candidate_opd",
    "lagged_kd",
    "current_lexical_kd",
    "current_past_kd",
    "current_random_kd",
    "mixed_full_kd",
}
NO_KD_DYNAMIC_ARMS = {"dynamic_nokd", "static_diverse_nokd", "lagged_nokd"}
VALID_ARMS = {"baseline", *NO_KD_DYNAMIC_ARMS, *ARMS_WITH_KD}

# Study S: fixed exploration blends for K=16. The on-policy "current" source is
# always present; exploration arms add lexical, past-policy (theta_0 dense), and
# uniform-corpus sources. Duplicates across sources are removed and refilled
# from the same source, so the on-policy fraction is reported as planned/realized.
EXPLORATION_BLENDS: dict[str, dict[str, int]] = {
    "current_lexical_kd": {"current": 12, "lexical": 4},
    "current_past_kd": {"current": 12, "past": 4},
    "current_random_kd": {"current": 12, "random": 4},
    "mixed_full_kd": {"current": 8, "lexical": 4, "past": 2, "random": 2},
}

# Candidate-age label per arm for the Study F factorial. "current" arms retrieve
# with the live adapter; "lagged" arms retrieve with a stale snapshot; "static"
# arms use the immutable pretraining ranking. Baseline has no candidate policy.
ARM_CANDIDATE_AGE: dict[str, str] = {
    "baseline": "none",
    "dynamic_nokd": "current",
    "fresh_current_kd": "current",
    "static_diverse_nokd": "static",
    "static_diverse_kd": "static",
    "lagged_nokd": "lagged",
    "lagged_kd": "lagged",
    "mixed_candidate_opd": "current",
    **{arm: "current" for arm in EXPLORATION_BLENDS},
}


@dataclass(frozen=True)
class PilotConfig:
    dataset_root: str
    student_model: str
    teacher_model: str
    output_dir: str = "artifacts/nfcorpus_pilot"
    embedding_cache: str = "artifacts/nfcorpus_embeddings.npz"
    ranking_cache: str = "artifacts/nfcorpus_static_rankings.npz"
    teacher_cache: str = "artifacts/nfcorpus_teacher_scores.json"
    calibration_manifest: str | None = None
    calibration_manifest_sha256: str | None = None
    device: str = "cuda"
    eval_split: str = "dev"
    train_limit: int | None = 64
    internal_validation_limit: int = 128
    selection_seed: int = 20260812
    seeds: tuple[int, ...] = (13,)
    arms: tuple[str, ...] = (
        "baseline",
        "dynamic_nokd",
        "static_diverse_kd",
        "fresh_current_kd",
        "mixed_candidate_opd",
    )
    epochs: int = 1
    early_stop_on_internal_validation: bool = True
    batch_size: int = 16
    candidate_k: int = 8
    served_n: int = 10
    static_pool_width: int = 64
    supervised_negatives: int = 8
    adapter_rank: int = 16
    learning_rate: float = 0.002
    weight_decay: float = 0.0001
    student_temperature: float = 0.05
    teacher_temperature: float = 1.0
    supervised_weight: float = 1.0
    kd_weight: float = 1.0
    trust_weight: float = 0.01
    encoder_batch_size: int = 128
    teacher_batch_size: int = 128
    max_length: int = 256
    # Study A / Study F extensions (defaults preserve the historical pilot path).
    candidate_retrieval: str = "exact"
    ann_nlist: int = 128
    ann_nprobe: int = 8
    lag_epochs: int = 1
    shadow2_eval: bool = False
    shadow2_start: int = 1024
    shadow2_end: int = 1536
    shadow2_qrels_split: str = "train"
    dev_from_train_slice: bool = False
    dev_slice_start: int = 512
    dev_slice_end: int = 640

    @classmethod
    def from_json(cls, path: str | Path) -> "PilotConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if "seeds" in values:
            values["seeds"] = tuple(int(seed) for seed in values["seeds"])
        if "arms" in values:
            values["arms"] = tuple(str(arm) for arm in values["arms"])
        return cls(**values)

    def validate(self) -> None:
        unknown = set(self.arms) - VALID_ARMS
        if unknown:
            raise ValueError(f"Unknown arms: {sorted(unknown)}")
        if self.candidate_k < 2:
            raise ValueError("candidate_k must be at least 2")
        if self.served_n < 1:
            raise ValueError("served_n must be positive")
        if self.static_pool_width < self.candidate_k:
            raise ValueError("static_pool_width must be at least candidate_k")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.candidate_retrieval not in {"exact", "ivf_ann"}:
            raise ValueError("candidate_retrieval must be 'exact' or 'ivf_ann'")
        if self.lag_epochs < 0:
            raise ValueError("lag_epochs must be non-negative")
        if self.ann_nlist < 1 or self.ann_nprobe < 1:
            raise ValueError("ann_nlist and ann_nprobe must be positive")
        if self.shadow2_eval and self.shadow2_end <= self.shadow2_start:
            raise ValueError("shadow2_end must exceed shadow2_start")
        if self.shadow2_qrels_split not in {"train"}:
            raise ValueError("shadow2_qrels_split may only be 'train' (test is locked)")
        if self.dev_from_train_slice and self.dev_slice_end <= self.dev_slice_start:
            raise ValueError("dev_slice_end must exceed dev_slice_start")
        lagged_arms = [arm for arm in self.arms if "lagged" in arm]
        if lagged_arms and self.lag_epochs <= 0:
            raise ValueError("lagged arms require lag_epochs >= 1")
        blend_arms = [arm for arm in self.arms if arm in EXPLORATION_BLENDS]
        if blend_arms and any(
            sum(EXPLORATION_BLENDS[arm].values()) != self.candidate_k for arm in blend_arms
        ):
            raise ValueError("exploration blend totals must equal candidate_k")
        if self.internal_validation_limit < 1:
            raise ValueError("internal_validation_limit must be positive")
        if (self.calibration_manifest is None) != (
            self.calibration_manifest_sha256 is None
        ):
            raise ValueError(
                "calibration_manifest and calibration_manifest_sha256 must be supplied together"
            )
        if self.calibration_manifest is not None:
            manifest_path = Path(self.calibration_manifest)
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Calibration manifest not found: {manifest_path}")
            if _sha256_file(manifest_path) != self.calibration_manifest_sha256:
                raise ValueError("Calibration manifest hash mismatch")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            selected = manifest.get("selection", {})
            overrides = manifest.get("pilot_overrides", {})
            if selected.get("eligible") is not True:
                raise ValueError("Calibration manifest did not select an eligible configuration")
            expected = {
                "learning_rate": self.learning_rate,
                "trust_weight": self.trust_weight,
                "supervised_weight": self.supervised_weight,
                "epochs": self.epochs,
                "seeds": list(self.seeds),
                "selection_seed": self.selection_seed,
                "train_limit": self.train_limit,
                "internal_validation_limit": self.internal_validation_limit,
            }
            mismatches = {
                key: {"config": value, "calibration": overrides.get(key)}
                for key, value in expected.items()
                if overrides.get(key) != value
            }
            if mismatches:
                raise ValueError(f"Pilot config does not match calibration: {mismatches}")
            if overrides.get("disable_per_arm_early_stopping") is not True:
                raise ValueError("Calibration did not freeze per-arm early stopping")
            if self.early_stop_on_internal_validation:
                raise ValueError("Calibrated pilot must disable per-arm early stopping")


class LowRankResidualAdapter:
    """Factory wrapper that delays importing torch until runtime bootstrap is complete."""

    @staticmethod
    def create(dimension: int, rank: int, seed: int, device: str):
        import torch

        torch.manual_seed(seed)

        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.down = torch.nn.Linear(dimension, rank, bias=False)
                self.up = torch.nn.Linear(rank, dimension, bias=False)
                torch.nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
                torch.nn.init.zeros_(self.up.weight)

            def forward(self, values):
                residual = self.up(torch.tanh(self.down(values)))
                return torch.nn.functional.normalize(values + residual, p=2, dim=-1)

        return Module().to(device)


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_or_encode(
    dataset: RetrievalDataset,
    config: PilotConfig,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    cache_path = Path(config.embedding_cache)
    document_ids = sorted(dataset.corpus)
    query_ids = sorted(dataset.queries)
    if cache_path.exists():
        stored = np.load(cache_path, allow_pickle=False)
        cached_document_ids = stored["document_ids"].astype(str).tolist()
        cached_query_ids = stored["query_ids"].astype(str).tolist()
        if cached_document_ids == document_ids and cached_query_ids == query_ids:
            return (
                document_ids,
                query_ids,
                stored["document_embeddings"].astype(np.float32),
                stored["query_embeddings"].astype(np.float32),
            )

    encoder = MeanPoolingEncoder(
        config.student_model,
        device=config.device,
        max_length=config.max_length,
    )
    document_embeddings = encoder.encode(
        [dataset.corpus[doc_id] for doc_id in document_ids],
        batch_size=config.encoder_batch_size,
    )
    query_embeddings = encoder.encode(
        [dataset.queries[qid] for qid in query_ids],
        batch_size=config.encoder_batch_size,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        document_ids=np.asarray(document_ids),
        query_ids=np.asarray(query_ids),
        document_embeddings=document_embeddings,
        query_embeddings=query_embeddings,
    )
    del encoder
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return document_ids, query_ids, document_embeddings, query_embeddings


def _topk_rows(scores: np.ndarray, k: int) -> np.ndarray:
    partition = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[row, partition], axis=1, kind="stable")
    return partition[row, order]


_ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be by for from has have he in is it its of on that the to "
    "was were will with this these those they them their there here which who whom "
    "what when where why how all any both each few more most other some such no nor "
    "not only own same so than too very can do did does doing would should could "
    "i you your yours we our ours he him his she her hers they them their theirs "
    "about above after again against below between into through during before after "
    "up down out off over under again further once".split()
)


def _tokenize_text(text: str) -> list[str]:
    import re

    raw = re.findall(r"[a-z0-9]+", text.lower())
    grams = list(raw)
    for first, second in zip(raw, raw[1:]):
        grams.append(f"{first}_{second}")
    return grams


def _build_lexical_rankings_numpy(
    corpus_texts: Sequence[str],
    query_texts: Sequence[str],
    *,
    max_features: int,
    width: int,
) -> np.ndarray:
    """Pure-numpy/scipy TF-IDF lexical top-k, used when scikit-learn is unavailable.

    Not byte-identical to ``TfidfVectorizer``; it is a deterministic lexical
    baseline suitable for newly built corpora. Provenance records the backend.
    """

    from scipy.sparse import csr_matrix

    document_tokens = [_tokenize_text(text) for text in corpus_texts]
    document_frequency: dict[str, int] = {}
    for tokens in document_tokens:
        for term in set(tokens):
            if term in _ENGLISH_STOPWORDS:
                continue
            document_frequency[term] = document_frequency.get(term, 0) + 1
    ranked_terms = sorted(
        (term for term, freq in document_frequency.items() if freq > 0),
        key=lambda term: (-document_frequency[term], term),
    )[:max_features]
    vocabulary = {term: index for index, term in enumerate(ranked_terms)}
    if not vocabulary:
        return _topk_rows(np.zeros((len(query_texts), len(corpus_texts))), width).astype(np.int32)

    columns: list[int] = []
    rows: list[int] = []
    values: list[float] = []
    for doc_index, tokens in enumerate(document_tokens):
        counts: dict[str, int] = {}
        for term in tokens:
            if term in vocabulary:
                counts[term] = counts.get(term, 0) + 1
        for term, count in counts.items():
            rows.append(doc_index)
            columns.append(vocabulary[term])
            values.append(float(count))
    document_term = csr_matrix(
        (values, (rows, columns)),
        shape=(len(corpus_texts), len(vocabulary)),
        dtype=np.float32,
    )
    document_frequency_vector = np.asarray(
        [document_frequency[term] for term in ranked_terms], dtype=np.float32
    )
    idf = np.log((1.0 + len(corpus_texts)) / (1.0 + document_frequency_vector)) + 1.0
    document_tfidf = document_term.multiply(idf).tocsr()

    columns_q: list[int] = []
    rows_q: list[int] = []
    values_q: list[float] = []
    for query_index, text in enumerate(query_texts):
        counts: dict[str, int] = {}
        for term in _tokenize_text(text):
            if term in vocabulary:
                counts[term] = counts.get(term, 0) + 1
        for term, count in counts.items():
            rows_q.append(query_index)
            columns_q.append(vocabulary[term])
            values_q.append(float(count))
    query_term = csr_matrix(
        (values_q, (rows_q, columns_q)),
        shape=(len(query_texts), len(vocabulary)),
        dtype=np.float32,
    )
    query_tfidf = query_term.multiply(idf).tocsr()
    scores = (query_tfidf @ document_tfidf.T).toarray().astype(np.float32, copy=False)
    return _topk_rows(scores, width).astype(np.int32)


def _load_or_build_static_rankings(
    dataset: RetrievalDataset,
    config: PilotConfig,
    query_ids: list[str],
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lexical_backend = "sklearn"
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:
        TfidfVectorizer = None  # type: ignore[assignment]
        lexical_backend = "numpy"

    cache_path = Path(config.ranking_cache)
    width = min(config.static_pool_width, len(dataset.corpus))
    if cache_path.exists():
        stored = np.load(cache_path, allow_pickle=False)
        if (
            stored["query_ids"].astype(str).tolist() == query_ids
            and int(stored["width"][0]) >= width
        ):
            return stored["dense"][:, :width], stored["lexical"][:, :width]

    dense = _topk_rows(query_embeddings @ document_embeddings.T, width).astype(np.int32)
    corpus_texts = [dataset.corpus[doc_id] for doc_id in sorted(dataset.corpus)]
    query_texts = [dataset.queries[qid] for qid in query_ids]
    if TfidfVectorizer is not None:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50_000,
            dtype=np.float32,
        )
        document_matrix = vectorizer.fit_transform(corpus_texts)
        query_matrix = vectorizer.transform(query_texts)
        lexical_scores = (query_matrix @ document_matrix.T).toarray()
        lexical = _topk_rows(lexical_scores, width).astype(np.int32)
    else:
        lexical = _build_lexical_rankings_numpy(
            corpus_texts,
            query_texts,
            max_features=50_000,
            width=width,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        query_ids=np.asarray(query_ids),
        width=np.asarray([width], dtype=np.int32),
        dense=dense,
        lexical=lexical,
        backend=np.asarray([lexical_backend]),
    )
    return dense, lexical


class TeacherScoreCache:
    def __init__(
        self,
        path: str | Path,
        model_path: str,
        dataset: RetrievalDataset,
        document_ids: Sequence[str],
        *,
        device: str,
        max_length: int,
        batch_size: int,
    ) -> None:
        self.path = Path(path)
        self.model_path = str(Path(model_path).resolve())
        self.dataset = dataset
        self.document_ids = list(document_ids)
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._teacher: CrossEncoderTeacher | None = None
        self.scores: dict[str, float] = {}
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("model_path") != self.model_path:
                raise ValueError("Teacher cache was produced by a different model")
            self.scores = {str(key): float(value) for key, value in payload["scores"].items()}

    @staticmethod
    def key(query_id: str, document_id: str) -> str:
        return f"{query_id}\x1f{document_id}"

    @property
    def teacher(self) -> CrossEncoderTeacher:
        if self._teacher is None:
            self._teacher = CrossEncoderTeacher(
                self.model_path,
                device=self.device,
                max_length=self.max_length,
            )
        return self._teacher

    def score_grid(
        self,
        query_ids: Sequence[str],
        candidate_indices: np.ndarray,
        *,
        requested: set[str],
    ) -> tuple[np.ndarray, int]:
        keys: list[str] = []
        missing_keys: list[str] = []
        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[str] = set()
        for query_id, row in zip(query_ids, candidate_indices):
            for document_index in row:
                document_id = self.document_ids[int(document_index)]
                key = self.key(query_id, document_id)
                keys.append(key)
                requested.add(key)
                if key not in self.scores and key not in seen_missing:
                    seen_missing.add(key)
                    missing_keys.append(key)
                    missing_pairs.append(
                        (self.dataset.queries[query_id], self.dataset.corpus[document_id])
                    )
        if missing_pairs:
            predictions = self.teacher.score(missing_pairs, batch_size=self.batch_size)
            for key, score in zip(missing_keys, predictions):
                self.scores[key] = float(score)
        values = np.asarray([self.scores[key] for key in keys], dtype=np.float32)
        return values.reshape(candidate_indices.shape), len(missing_pairs)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model_path": self.model_path, "scores": self.scores}
        self.path.write_text(json.dumps(payload), encoding="utf-8")


class CandidateFactory:
    def __init__(
        self,
        dense_rankings: np.ndarray,
        lexical_rankings: np.ndarray,
        *,
        document_count: int,
        candidate_k: int,
    ) -> None:
        self.dense = dense_rankings
        self.lexical = lexical_rankings
        self.document_count = document_count
        self.k = candidate_k

    def _static_pool(self, query_row: int) -> list[int]:
        pool: list[int] = []
        seen: set[int] = set()
        for source in (self.dense[query_row], self.lexical[query_row]):
            for value in source:
                index = int(value)
                if index not in seen:
                    seen.add(index)
                    pool.append(index)
        return pool

    def static(self, query_row: int, epoch: int) -> tuple[list[int], list[str]]:
        pool = self._static_pool(query_row)
        if len(pool) < self.k:
            raise ValueError("Static pool is smaller than candidate_k")
        start = (epoch * self.k) % len(pool)
        rotated = pool[start:] + pool[:start]
        return rotated[: self.k], ["static"] * self.k

    def current(self, current_ranking: Sequence[int]) -> tuple[list[int], list[str]]:
        values = [int(index) for index in current_ranking[: self.k]]
        return values, ["current"] * len(values)

    def mixed(
        self,
        query_row: int,
        current_ranking: Sequence[int],
        *,
        epoch: int,
        seed: int,
        query_id: str,
    ) -> tuple[list[int], list[str]]:
        current_count = max(1, self.k // 2)
        lexical_count = max(1, self.k // 4)
        tail_count = 1 if self.k >= 4 else 0
        static_count = self.k - current_count - lexical_count - tail_count
        planned: list[tuple[Iterable[int], int, str]] = [
            (current_ranking, current_count, "current"),
            (self.lexical[query_row], lexical_count, "lexical"),
            (self.dense[query_row][self.k :], static_count, "score_stratified"),
        ]
        chosen: list[int] = []
        labels: list[str] = []
        seen: set[int] = set()
        for source, target_count, label in planned:
            added = 0
            for value in source:
                index = int(value)
                if index in seen:
                    continue
                seen.add(index)
                chosen.append(index)
                labels.append(label)
                added += 1
                if added == target_count:
                    break
        rng = np.random.default_rng(_stable_seed(seed, epoch, query_id, "tail"))
        while len(chosen) < self.k:
            index = int(rng.integers(0, self.document_count))
            if index in seen:
                continue
            seen.add(index)
            chosen.append(index)
            labels.append("random_tail" if tail_count else "refill")
            tail_count = max(0, tail_count - 1)
        return chosen, labels

    def lagged(self, lagged_ranking: Sequence[int]) -> tuple[list[int], list[str]]:
        """Candidates from a stale checkpoint's top-K (Study F lagged arm)."""

        values = [int(index) for index in list(lagged_ranking)[: self.k]]
        if len(values) < self.k:
            raise ValueError("lagged ranking is shorter than candidate_k")
        return values, ["lagged"] * self.k

    def exploration(
        self,
        query_row: int,
        current_ranking: Sequence[int],
        *,
        blend: Mapping[str, int],
        epoch: int,
        seed: int,
        query_id: str,
    ) -> tuple[list[int], list[str], dict[str, int]]:
        """Fixed exploration blend (Study S). Returns (candidates, sources, realized).

        ``realized`` reports the on-policy (current) fraction actually delivered
        after de-duplication, which is the support diagnostic, not the planned one.
        """

        sources_by_label: dict[str, Iterable[int]] = {
            "current": current_ranking,
            "lexical": self.lexical[query_row],
            "past": self.dense[query_row],
            "random": iter(()),
        }
        order = ["current", "lexical", "past", "random"]
        chosen: list[int] = []
        labels: list[str] = []
        seen: set[int] = set()
        rng = np.random.default_rng(_stable_seed(seed, epoch, query_id, "explore"))
        for label in order:
            target = int(blend.get(label, 0))
            if target <= 0:
                continue
            if label == "random":
                added = 0
                while added < target:
                    index = int(rng.integers(0, self.document_count))
                    if index in seen:
                        continue
                    seen.add(index)
                    chosen.append(index)
                    labels.append("random")
                    added += 1
                continue
            added = 0
            for value in sources_by_label[label]:
                index = int(value)
                if index in seen:
                    continue
                seen.add(index)
                chosen.append(index)
                labels.append(label)
                added += 1
                if added == target:
                    break
            while added < target:
                index = int(rng.integers(0, self.document_count))
                if index in seen:
                    continue
                seen.add(index)
                chosen.append(index)
                labels.append(label)
                added += 1
        while len(chosen) < self.k:
            index = int(rng.integers(0, self.document_count))
            if index in seen:
                continue
            seen.add(index)
            chosen.append(index)
            labels.append("refill")
        realized: dict[str, int] = {label: 0 for label in order}
        for label in labels:
            realized[label] = realized.get(label, 0) + 1
        return chosen[: self.k], labels[: self.k], realized


def _select_train_queries(
    dataset: RetrievalDataset,
    config: PilotConfig,
) -> dict[str, list[str]]:
    """Select disjoint update / internal / dev-slice / shadow2 query partitions.

    All four partitions are contiguous slices of a fixed permutation of the train
    split and are pairwise disjoint. The official ``eval_split`` is only used as
    the dev endpoint when ``dev_from_train_slice`` is False; in that case the
    dev endpoint is the full official split (not a train slice) and is checked
    for overlap with the train-update partition.
    """

    train_ids = dataset.query_ids("train")
    rng = np.random.default_rng(config.selection_seed)
    ordered = np.asarray(train_ids)[rng.permutation(len(train_ids))].tolist()
    train_count = len(ordered) if config.train_limit is None else config.train_limit
    if train_count < 1:
        raise ValueError("train_limit must be positive")
    if train_count + config.internal_validation_limit > len(ordered):
        raise ValueError("Requested train and internal-validation queries exceed the train split")

    update_ids = [str(qid) for qid in ordered[:train_count]]
    internal_ids = [
        str(qid)
        for qid in ordered[train_count : train_count + config.internal_validation_limit]
    ]

    dev_slice_ids: list[str] = []
    if config.dev_from_train_slice:
        if config.dev_slice_end > len(ordered):
            raise ValueError("dev_slice_end exceeds the train split")
        dev_slice_ids = [str(qid) for qid in ordered[config.dev_slice_start : config.dev_slice_end]]

    shadow2_ids: list[str] = []
    if config.shadow2_eval:
        if config.shadow2_end > len(ordered):
            raise ValueError("shadow2_end exceeds the train split")
        shadow2_ids = [str(qid) for qid in ordered[config.shadow2_start : config.shadow2_end]]

    within_train = [update_ids, internal_ids, dev_slice_ids, shadow2_ids]
    for first in range(len(within_train)):
        for second in range(first + 1, len(within_train)):
            left, right = within_train[first], within_train[second]
            if not left or not right:
                continue
            overlap = set(left).intersection(right)
            if overlap:
                raise ValueError(
                    f"Within-train partition overlap ({first},{second}): {len(overlap)} ids"
                )

    if not config.dev_from_train_slice:
        eval_ids = set(dataset.query_ids(config.eval_split))
        overlap = set(update_ids).intersection(eval_ids)
        if overlap:
            raise ValueError(f"Train/eval query leakage: {len(overlap)} overlapping IDs")

    return {
        "update": update_ids,
        "internal": internal_ids,
        "dev_slice": dev_slice_ids,
        "shadow2": shadow2_ids,
    }


def _positive_and_negative_indices(
    query_id: str,
    query_row: int,
    candidates: Sequence[int],
    qrels: Mapping[str, Mapping[str, float]],
    document_ids: Sequence[str],
    document_to_index: Mapping[str, int],
    dense_ranking: Sequence[int],
    *,
    epoch: int,
    seed: int,
    negative_count: int,
) -> list[int]:
    relevant_ids = sorted(qrels[query_id])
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


def _evaluate_adapter(
    adapter,
    query_ids: Sequence[str],
    query_to_row: Mapping[str, int],
    query_embeddings: np.ndarray,
    document_embeddings: np.ndarray,
    document_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, float]],
    *,
    device: str,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    import torch

    adapter.eval()
    rows = [query_to_row[qid] for qid in query_ids]
    with torch.inference_mode():
        query_tensor = torch.from_numpy(query_embeddings[rows]).to(device)
        adapted = adapter(query_tensor)
        document_tensor = torch.from_numpy(document_embeddings).to(device)
        k = min(100, document_tensor.shape[0])
        top = torch.topk(adapted @ document_tensor.T, k=k, dim=1).indices.cpu().numpy()
    run = {
        qid: [document_ids[int(index)] for index in row]
        for qid, row in zip(query_ids, top)
    }
    aggregate = evaluate_run(run, qrels, cutoffs=(10, 100))
    per_query = {
        qid: {
            "mrr@10": reciprocal_rank(run[qid], qrels[qid], 10),
            "ndcg@10": ndcg_at_k(run[qid], qrels[qid], 10),
            "recall@100": recall_at_k(run[qid], qrels[qid], 100),
        }
        for qid in query_ids
    }
    return aggregate, per_query


def _train_arm(
    arm: str,
    seed: int,
    config: PilotConfig,
    dataset: RetrievalDataset,
    train_ids: Sequence[str],
    internal_validation_ids: Sequence[str],
    eval_ids: Sequence[str],
    document_ids: Sequence[str],
    query_ids: Sequence[str],
    document_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    dense_rankings: np.ndarray,
    lexical_rankings: np.ndarray,
    teacher_cache: TeacherScoreCache,
    checkpoint_path: str | Path | None = None,
    candidate_log_path: str | Path | None = None,
    static_manifest_path: str | Path | None = None,
    trajectory_dir: str | Path | None = None,
    index_version: str | None = None,
    shadow2_ids: Sequence[str] | None = None,
    eval_qrels: Mapping[str, Mapping[str, float]] | None = None,
    ivf_index: Any = None,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    query_to_row = {qid: index for index, qid in enumerate(query_ids)}
    document_to_index = {doc_id: index for index, doc_id in enumerate(document_ids)}
    factory = CandidateFactory(
        dense_rankings,
        lexical_rankings,
        document_count=len(document_ids),
        candidate_k=config.candidate_k,
    )
    adapter = LowRankResidualAdapter.create(
        document_embeddings.shape[1], config.adapter_rank, seed, config.device
    )
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    is_lagged = "lagged" in arm
    lagged_adapter = None
    if is_lagged:
        lagged_adapter = LowRankResidualAdapter.create(
            document_embeddings.shape[1], config.adapter_rank, seed, config.device
        )
        lagged_adapter.load_state_dict(adapter.state_dict())
        lagged_adapter.eval()
    document_tensor = torch.from_numpy(document_embeddings).to(config.device)
    query_tensor = torch.from_numpy(query_embeddings).to(config.device)
    requested_teacher_pairs: set[str] = set()
    cache_misses = 0
    logical_teacher_calls = 0
    losses: list[float] = []
    supervised_losses: list[float] = []
    kd_losses: list[float] = []
    candidate_events = 0
    natural_positive_events = 0
    judged_candidate_coverages: list[float] = []
    source_counts: Counter[str] = Counter()
    exploration_realized: Counter[str] = Counter()
    exploration_total = 0
    ann_fallback_events = 0
    global_update = 0
    trajectory_directory: Path | None = None
    if arm != "baseline" and trajectory_dir is not None:
        trajectory_directory = Path(trajectory_dir)
        trajectory_directory.mkdir(parents=True, exist_ok=True)
    candidate_log_handle = None
    candidate_log_file: Path | None = None
    if arm != "baseline" and candidate_log_path is not None:
        candidate_log_file = Path(candidate_log_path)
        candidate_log_file.parent.mkdir(parents=True, exist_ok=True)
        candidate_log_handle = candidate_log_file.open("w", encoding="utf-8", newline="\n")

    static_manifest_file: Path | None = None
    static_manifest_sha256: str | None = None
    if arm.startswith("static_diverse") and static_manifest_path is not None:
        static_manifest_file = Path(static_manifest_path)
        static_manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_lines: list[str] = []
        for manifest_epoch in range(config.epochs):
            for qid in train_ids:
                query_row = query_to_row[qid]
                candidates, sources = factory.static(query_row, manifest_epoch)
                manifest_lines.append(
                    json.dumps(
                        {
                            "epoch": manifest_epoch,
                            "query_id": qid,
                            "candidate_ids": [document_ids[index] for index in candidates],
                            "sources": sources,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        static_manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
        static_manifest_sha256 = _sha256_file(static_manifest_file)
    start_time = time.perf_counter()
    initial_validation, _ = _evaluate_adapter(
        adapter,
        internal_validation_ids,
        query_to_row,
        query_embeddings,
        document_embeddings,
        document_ids,
        dataset.qrels["train"],
        device=config.device,
    )
    validation_history: list[dict[str, Any]] = [
        {"epoch": 0, "metrics": initial_validation}
    ]
    best_validation_score = float(initial_validation["ndcg@10"])
    best_epoch = 0
    best_state = copy.deepcopy(adapter.state_dict())

    if arm != "baseline":
        adapter.train()
        for epoch in range(config.epochs):
            order_rng = np.random.default_rng(seed + 10_000 * epoch)
            ordered = np.asarray(train_ids)[order_rng.permutation(len(train_ids))].tolist()
            for batch_start in range(0, len(ordered), config.batch_size):
                batch_ids = [str(qid) for qid in ordered[batch_start : batch_start + config.batch_size]]
                batch_rows = [query_to_row[qid] for qid in batch_ids]
                base_queries = query_tensor[batch_rows]
                with torch.inference_mode():
                    current_queries = adapter(base_queries)
                    retrieval_queries = (
                        lagged_adapter(base_queries) if is_lagged else current_queries
                    )
                    current_width = min(
                        max(config.candidate_k * 4, config.candidate_k + 16),
                        len(document_ids),
                    )
                    if ivf_index is not None:
                        ann_rows, ann_fallback = ivf_index.search(
                            retrieval_queries.detach().cpu().numpy(), k=current_width
                        )
                        ann_fallback_events += int(ann_fallback.sum())
                        retrieval_rankings = ann_rows
                    else:
                        retrieval_rankings = torch.topk(
                            retrieval_queries @ document_tensor.T,
                            k=current_width,
                            dim=1,
                        ).indices.cpu().numpy()

                candidate_rows: list[list[int]] = []
                candidate_sources: list[list[str]] = []
                for local_index, (qid, query_row) in enumerate(zip(batch_ids, batch_rows)):
                    if arm.startswith("static_diverse"):
                        candidates, sources = factory.static(query_row, epoch)
                    elif arm in {"fresh_current_kd", "dynamic_nokd"}:
                        candidates, sources = factory.current(retrieval_rankings[local_index])
                    elif arm in {"lagged_kd", "lagged_nokd"}:
                        candidates, sources = factory.lagged(retrieval_rankings[local_index])
                    elif arm == "mixed_candidate_opd":
                        candidates, sources = factory.mixed(
                            query_row,
                            retrieval_rankings[local_index],
                            epoch=epoch,
                            seed=seed,
                            query_id=qid,
                        )
                    elif arm in EXPLORATION_BLENDS:
                        candidates, sources, realized = factory.exploration(
                            query_row,
                            retrieval_rankings[local_index],
                            blend=EXPLORATION_BLENDS[arm],
                            epoch=epoch,
                            seed=seed,
                            query_id=qid,
                        )
                        exploration_total += len(candidates)
                        for label, count in realized.items():
                            exploration_realized[label] += count
                    else:
                        raise ValueError(f"Unsupported training arm: {arm}")
                    if len(candidates) != config.candidate_k or len(set(candidates)) != len(candidates):
                        raise AssertionError("Candidate pool is not fixed-width and deduplicated")
                    candidate_rows.append(candidates)
                    candidate_sources.append(sources)
                    source_counts.update(sources)
                    relevant = set(dataset.qrels["train"][qid])
                    relevant_in_pool = sum(document_ids[index] in relevant for index in candidates)
                    candidate_events += 1
                    natural_positive_events += int(relevant_in_pool > 0)
                    judged_candidate_coverages.append(
                        min(config.served_n, relevant_in_pool) / max(1, len(relevant))
                    )

                candidate_array = np.asarray(candidate_rows, dtype=np.int64)
                teacher_scores = None
                if arm in ARMS_WITH_KD:
                    teacher_scores, new_misses = teacher_cache.score_grid(
                        batch_ids,
                        candidate_array,
                        requested=requested_teacher_pairs,
                    )
                    logical_teacher_calls += int(candidate_array.size)
                    cache_misses += int(new_misses)

                with torch.inference_mode():
                    logged_candidate_documents = document_tensor[
                        torch.as_tensor(candidate_array, dtype=torch.long, device=config.device)
                    ]
                    logged_student_scores = torch.einsum(
                        "bd,bkd->bk", current_queries, logged_candidate_documents
                    ).cpu().numpy()
                trajectory_file: Path | None = None
                trajectory_sha256: str | None = None
                if trajectory_directory is not None:
                    trajectory_file = trajectory_directory / f"update_{global_update:06d}.pt"
                    torch.save(
                        {
                            "arm": arm,
                            "seed": seed,
                            "epoch": epoch,
                            "update": global_update,
                            "dimension": int(document_embeddings.shape[1]),
                            "adapter_rank": config.adapter_rank,
                            "state_dict": {
                                name: value.detach().cpu()
                                for name, value in adapter.state_dict().items()
                            },
                        },
                        trajectory_file,
                    )
                    trajectory_sha256 = _sha256_file(trajectory_file)
                if candidate_log_handle is not None:
                    for local_index, qid in enumerate(batch_ids):
                        event = {
                            "event_id": f"{arm}:{seed}:{global_update}:{qid}",
                            "arm": arm,
                            "seed": seed,
                            "epoch": epoch,
                            "update": global_update,
                            "model_version": global_update,
                            "model_checkpoint": str(trajectory_file)
                            if trajectory_file is not None
                            else None,
                            "model_checkpoint_sha256": trajectory_sha256,
                            "index_version": index_version,
                            "query_id": qid,
                            "candidate_ids": [
                                document_ids[index] for index in candidate_rows[local_index]
                            ],
                            "sources": candidate_sources[local_index],
                            "student_scores": [
                                float(value) for value in logged_student_scores[local_index]
                            ],
                            "teacher_scores": [
                                float(value) for value in teacher_scores[local_index]
                            ]
                            if teacher_scores is not None
                            else None,
                        }
                        candidate_log_handle.write(
                            json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
                        )
                    # Candidate IDs, provenance, and teacher targets must be durable before
                    # the corresponding parameter update is applied.
                    candidate_log_handle.flush()

                supervised_rows = [
                    _positive_and_negative_indices(
                        qid,
                        query_row,
                        candidates,
                        dataset.qrels["train"],
                        document_ids,
                        document_to_index,
                        dense_rankings[query_row],
                        epoch=epoch,
                        seed=seed,
                        negative_count=config.supervised_negatives,
                    )
                    for qid, query_row, candidates in zip(batch_ids, batch_rows, candidate_rows)
                ]

                optimizer.zero_grad(set_to_none=True)
                adapted = adapter(base_queries)
                supervised_documents = document_tensor[
                    torch.as_tensor(supervised_rows, dtype=torch.long, device=config.device)
                ]
                supervised_logits = torch.einsum(
                    "bd,bnd->bn", adapted, supervised_documents
                ) / config.student_temperature
                supervised_loss = torch.nn.functional.cross_entropy(
                    supervised_logits,
                    torch.zeros(len(batch_ids), dtype=torch.long, device=config.device),
                )
                kd_loss = torch.zeros((), device=config.device)
                if teacher_scores is not None:
                    candidate_documents = document_tensor[
                        torch.as_tensor(candidate_array, dtype=torch.long, device=config.device)
                    ]
                    student_logits = torch.einsum(
                        "bd,bkd->bk", adapted, candidate_documents
                    ) / config.student_temperature
                    teacher_logits = torch.as_tensor(
                        teacher_scores,
                        dtype=torch.float32,
                        device=config.device,
                    ) / config.teacher_temperature
                    kd_loss = torch.nn.functional.kl_div(
                        torch.nn.functional.log_softmax(student_logits, dim=1),
                        torch.nn.functional.softmax(teacher_logits, dim=1),
                        reduction="batchmean",
                    )
                trust_loss = (1.0 - torch.sum(adapted * base_queries, dim=1)).mean()
                loss = (
                    config.supervised_weight * supervised_loss
                    + config.kd_weight * kd_loss
                    + config.trust_weight * trust_loss
                )
                loss.backward()
                optimizer.step()
                global_update += 1
                losses.append(float(loss.detach().cpu()))
                supervised_losses.append(float(supervised_loss.detach().cpu()))
                kd_losses.append(float(kd_loss.detach().cpu()))

            epoch_validation, _ = _evaluate_adapter(
                adapter,
                internal_validation_ids,
                query_to_row,
                query_embeddings,
                document_embeddings,
                document_ids,
                dataset.qrels["train"],
                device=config.device,
            )
            validation_history.append({"epoch": epoch + 1, "metrics": epoch_validation})
            score = float(epoch_validation["ndcg@10"])
            if (config.early_stop_on_internal_validation and score > best_validation_score) or (
                not config.early_stop_on_internal_validation
            ):
                best_validation_score = score
                best_epoch = epoch + 1
                best_state = copy.deepcopy(adapter.state_dict())
            if (
                lagged_adapter is not None
                and config.lag_epochs > 0
                and (epoch + 1) % config.lag_epochs == 0
            ):
                lagged_adapter.load_state_dict(adapter.state_dict())

    if candidate_log_handle is not None:
        candidate_log_handle.close()
    candidate_log_sha256 = (
        _sha256_file(candidate_log_file) if candidate_log_file is not None else None
    )

    adapter.load_state_dict(best_state)
    checkpoint_file: Path | None = None
    checkpoint_sha256: str | None = None
    if checkpoint_path is not None:
        checkpoint_file = Path(checkpoint_path)
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "selected_epoch": best_epoch,
                "dimension": int(document_embeddings.shape[1]),
                "adapter_rank": config.adapter_rank,
                "state_dict": {
                    name: value.detach().cpu()
                    for name, value in adapter.state_dict().items()
                },
            },
            checkpoint_file,
        )
        checkpoint_sha256 = _sha256_file(checkpoint_file)

    aggregate, per_query = _evaluate_adapter(
        adapter,
        eval_ids,
        query_to_row,
        query_embeddings,
        document_embeddings,
        document_ids,
        eval_qrels if eval_qrels is not None else dataset.qrels[config.eval_split],
        device=config.device,
    )
    aggregate_shadow2: dict[str, float] | None = None
    per_query_shadow2: dict[str, dict[str, float]] | None = None
    if shadow2_ids:
        aggregate_shadow2, per_query_shadow2 = _evaluate_adapter(
            adapter,
            shadow2_ids,
            query_to_row,
            query_embeddings,
            document_embeddings,
            document_ids,
            dataset.qrels["train"],
            device=config.device,
        )
    duration = time.perf_counter() - start_time
    return {
        "arm": arm,
        "seed": seed,
        "metrics": aggregate,
        "per_query": per_query,
        "training": {
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "mean_supervised_loss": float(np.mean(supervised_losses)) if supervised_losses else 0.0,
            "mean_kd_loss": float(np.mean(kd_losses)) if kd_losses else 0.0,
            "updates": len(losses),
            "duration_seconds": duration,
            "selected_epoch": best_epoch,
            "epoch_selection": "best_internal_validation"
            if config.early_stop_on_internal_validation
            else "fixed_final_epoch",
            "internal_validation_history": validation_history,
        },
        "candidate_mechanism": {
            "events": candidate_events,
            "natural_positive_rate": natural_positive_events / candidate_events
            if candidate_events
            else None,
            "mean_judged_candidate_coverage": float(
                np.mean(judged_candidate_coverages)
            )
            if judged_candidate_coverages
            else None,
            "source_counts": dict(source_counts),
            "candidate_age": ARM_CANDIDATE_AGE.get(arm),
            "exploration_realized": dict(exploration_realized)
            if exploration_total
            else None,
            "exploration_on_policy_fraction": (
                exploration_realized["current"] / exploration_total
                if exploration_total
                else None
            ),
            "ann_fallback_events": ann_fallback_events,
            "ann_total_events": candidate_events,
            "lag_epochs": config.lag_epochs if is_lagged else None,
        },
        "teacher_budget": {
            "logical_pairs": logical_teacher_calls,
            "unique_pairs_requested_by_arm": len(requested_teacher_pairs),
            "new_cache_misses": cache_misses,
        },
        "shadow2": (
            {
                "metrics": aggregate_shadow2,
                "per_query": per_query_shadow2,
                "queries": len(shadow2_ids) if shadow2_ids else 0,
            }
            if aggregate_shadow2 is not None
            else None
        ),
        "audit": {
            "candidate_log": str(candidate_log_file) if candidate_log_file is not None else None,
            "candidate_log_sha256": candidate_log_sha256,
            "static_manifest": str(static_manifest_file)
            if static_manifest_file is not None
            else None,
            "static_manifest_sha256": static_manifest_sha256,
            "index_version": index_version,
            "candidate_events_persisted_before_update": candidate_events,
            "checkpoint": str(checkpoint_file) if checkpoint_file is not None else None,
            "checkpoint_sha256": checkpoint_sha256,
            "trajectory_dir": str(trajectory_directory)
            if trajectory_directory is not None
            else None,
            "trajectory_checkpoints": global_update,
        },
    }


def run_pilot(config: PilotConfig) -> dict[str, Any]:
    config.validate()
    load_splits: tuple[str, ...] = (
        ("train",) if config.dev_from_train_slice else ("train", config.eval_split)
    )
    dataset = load_beir_dataset(config.dataset_root, splits=load_splits)
    document_ids, query_ids, document_embeddings, query_embeddings = _load_or_encode(
        dataset, config
    )
    dense_rankings, lexical_rankings = _load_or_build_static_rankings(
        dataset,
        config,
        query_ids,
        document_embeddings,
        query_embeddings,
    )
    partitions = _select_train_queries(dataset, config)
    train_ids = partitions["update"]
    internal_validation_ids = partitions["internal"]
    if config.dev_from_train_slice:
        eval_ids = partitions["dev_slice"]
        eval_qrels = dataset.qrels["train"]
    else:
        eval_ids = dataset.query_ids(config.eval_split)
        eval_qrels = None
    shadow2_ids = partitions["shadow2"] if config.shadow2_eval else None

    teacher_cache = TeacherScoreCache(
        config.teacher_cache,
        config.teacher_model,
        dataset,
        document_ids,
        device=config.device,
        max_length=config.max_length,
        batch_size=config.teacher_batch_size,
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_version = hashlib.sha256(
        np.ascontiguousarray(document_embeddings).view(np.uint8)
    ).hexdigest()
    ivf_index = None
    ann_recall_probe: dict[str, Any] | None = None
    if config.candidate_retrieval == "ivf_ann":
        from .ann import IVFIndex, exact_topk_numpy, recall_at_k

        ivf_index = IVFIndex(
            document_embeddings,
            nlist=config.ann_nlist,
            nprobe=config.ann_nprobe,
            seed=config.selection_seed,
        )
        probe_rows = list(range(0, min(64, len(query_ids))))
        probe_queries = query_embeddings[probe_rows]
        exact_probe = exact_topk_numpy(probe_queries, document_embeddings, 100)
        ann_probe, _ = ivf_index.search(probe_queries, k=100)
        ann_recall_probe = {
            "nlist": config.ann_nlist,
            "nprobe": config.ann_nprobe,
            "probe_queries": len(probe_rows),
            "recall@100_vs_exact": recall_at_k(ann_probe, exact_probe, 100),
        }
    results: list[dict[str, Any]] = []
    for seed in config.seeds:
        for arm in config.arms:
            print(f"RUN seed={seed} arm={arm}", flush=True)
            result = _train_arm(
                arm,
                seed,
                config,
                dataset,
                train_ids,
                internal_validation_ids,
                eval_ids,
                document_ids,
                query_ids,
                document_embeddings,
                query_embeddings,
                dense_rankings,
                lexical_rankings,
                teacher_cache,
                output_dir / f"{arm}_seed{seed}.pt",
                output_dir / "candidate_logs" / f"{arm}_seed{seed}.jsonl",
                output_dir / "static_manifests" / f"{arm}_seed{seed}.jsonl",
                output_dir / "trajectories" / f"{arm}_seed{seed}",
                index_version,
                shadow2_ids=shadow2_ids,
                eval_qrels=eval_qrels,
                ivf_index=ivf_index,
            )
            results.append(result)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "arm": arm,
                        "metrics": result["metrics"],
                        "shadow2_metrics": result.get("shadow2", {}).get("metrics")
                        if result.get("shadow2")
                        else None,
                        "mechanism": result["candidate_mechanism"],
                        "teacher_budget": result["teacher_budget"],
                    }
                ),
                flush=True,
            )
            teacher_cache.save()
            partial = {
                "config": asdict(config),
                "train_query_ids_sha256": hashlib.sha256(
                    "\n".join(train_ids).encode("utf-8")
                ).hexdigest(),
                "train_queries": len(train_ids),
                "internal_validation_query_ids_sha256": hashlib.sha256(
                    "\n".join(internal_validation_ids).encode("utf-8")
                ).hexdigest(),
                "internal_validation_queries": len(internal_validation_ids),
                "eval_queries": len(eval_ids),
                "eval_split": "train_slice" if config.dev_from_train_slice else config.eval_split,
                "dev_from_train_slice": config.dev_from_train_slice,
                "shadow2_queries": len(shadow2_ids) if shadow2_ids else 0,
                "shadow2_query_ids_sha256": hashlib.sha256(
                    "\n".join(shadow2_ids).encode("utf-8")
                ).hexdigest()
                if shadow2_ids
                else None,
                "ann_recall_probe": ann_recall_probe,
                "candidate_retrieval": config.candidate_retrieval,
                "results": results,
            }
            (output_dir / "results.json").write_text(
                json.dumps(partial, indent=2), encoding="utf-8"
            )
    return partial
