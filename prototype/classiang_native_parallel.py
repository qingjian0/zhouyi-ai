"""Non-autoregressive sparse high-order composition head for native Classiang.

All relation slots are encoded independently, then combined by a factorized
hyperedge interaction. There is no recurrent state and no requirement that
adjacent relation slots share a symbol. Pair interactions cover every i < j,
including non-adjacent slots; a full-order interaction captures the complete
composition. This is a research model, not a claim of hardware-parallel speedup.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Sequence

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample,
    CLASSES,
    CounterexampleRevision,
    NativeCompositionQuery,
    _tokens,
)

MODEL_TYPE = "zhouyi-classiang-parallel-sparse-hyperedge-v1"


@dataclass(frozen=True)
class WeakCompositionExample:
    """Provenance-bound exploratory label; deliberately not a Gold/admission DTO."""

    example_id: str
    relation_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    context: tuple[str, ...]
    label: int
    confidence: float
    annotation_status: str
    source_id: str
    source_locator: str
    source_family_id: str
    group_id: str
    generator_version: str
    source_repository: str
    source_revision: str
    corpus_manifest_sha256: str
    license_id: str
    training_permitted: bool
    attribution_required: bool
    share_alike_required: bool
    split: str = "train"

    def validate(self, graph: SymbolGraph, *, max_order: int) -> None:
        for name in (
            "example_id", "source_id", "source_locator", "source_family_id",
            "group_id", "generator_version", "source_repository", "source_revision",
            "corpus_manifest_sha256", "license_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"weak example {name} must be non-empty")
        if len(self.corpus_manifest_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in self.corpus_manifest_sha256
        ):
            raise ValueError("weak corpus manifest SHA-256 must be lowercase hexadecimal")
        if self.license_id not in {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
            raise ValueError("weak training license is not in the supported allowlist")
        if self.training_permitted is not True:
            raise ValueError("weak corpus manifest must explicitly permit training")
        if not isinstance(self.attribution_required, bool) or not isinstance(self.share_alike_required, bool):
            raise ValueError("weak license obligations must be explicit booleans")
        if self.license_id in {"CC-BY-4.0", "CC-BY-SA-4.0"} and not self.attribution_required:
            raise ValueError("CC BY weak training must retain attribution")
        if self.license_id == "CC-BY-SA-4.0" and not self.share_alike_required:
            raise ValueError("CC BY-SA weak training must retain share-alike")
        if self.annotation_status not in {"weak", "pseudo", "unreviewed"}:
            raise ValueError("weak examples must remain weak/pseudo/unreviewed")
        if self.split != "train":
            raise ValueError("weak fitting accepts train split only")
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label not in {0, 1, 2}:
            raise ValueError("weak label must be one of the three composition classes")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not 0.0 < self.confidence <= 1.0
        ):
            raise ValueError("weak confidence must be finite and in (0, 1]")
        if (
            not isinstance(self.relation_ids, tuple)
            or not 2 <= len(self.relation_ids) <= max_order
            or len(set(self.relation_ids)) != len(self.relation_ids)
            or any(not isinstance(value, str) or not value for value in self.relation_ids)
        ):
            raise ValueError("weak relation_ids must be unique and fit configured max_order")
        if (
            not isinstance(self.evidence_ids, tuple)
            or not self.evidence_ids
            or len(set(self.evidence_ids)) != len(self.evidence_ids)
        ):
            raise ValueError("weak evidence_ids must be a non-empty unique tuple")
        if not isinstance(self.context, tuple) or any(not isinstance(v, str) or not v for v in self.context):
            raise ValueError("weak context must be a tuple of non-empty strings")
        evidence_map = {item.evidence_id: item for item in graph.evidence}
        if not set(self.evidence_ids) <= set(evidence_map):
            raise ValueError("weak example references unknown evidence")
        selected = [evidence_map[item] for item in self.evidence_ids]
        if any(item.reviewed for item in selected):
            raise ValueError("weak lane cannot consume reviewed evidence")
        if any(
            item.source_id != self.source_id
            or item.source_family != self.source_family_id
            or item.locator != self.source_locator
            or item.license_id != self.license_id
            for item in selected
        ):
            raise ValueError("weak example provenance does not match graph evidence")
        relation_map = {item.relation_id: item for item in graph.relations}
        if not set(self.relation_ids) <= set(relation_map):
            raise ValueError("weak example references unknown relation")
        referenced = set()
        symbol_map = {item.symbol_id: item for item in graph.symbols}
        for relation_id in self.relation_ids:
            relation = relation_map[relation_id]
            referenced.update(relation.evidence_ids)
            for _role, symbol_id in relation.roles:
                referenced.update(symbol_map[symbol_id].evidence_ids)
        if referenced != set(self.evidence_ids):
            raise ValueError("weak example evidence_ids must exactly cover its relation slots")


def _softmax(values: Sequence[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(max(-60.0, min(0.0, value - peak))) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _sigmoid_tanh(value: float) -> float:
    return math.tanh(max(-30.0, min(30.0, value)))


@dataclass
class ParallelSparseHyperedgeModel:
    """Trainable CP-factorized, order-sensitive high-order composition model.

    The model has O(n*r) slot projections and O(n^2*r) pair interactions for
    n relation slots and rank r. A full n-way interaction adds O(n*r), avoiding
    a dense tensor whose parameter count grows exponentially with n. Relation
    slots are projected independently; all pair and full-order interactions
    are computed from that same slot tensor without recurrent dependencies.
    """

    dimension: int
    max_order: int
    vocabulary: tuple[str, ...]
    embeddings: dict[str, list[float]]
    factors: list[list[float]]
    position_bias: list[list[float]]
    output_weights: list[list[float]]
    output_bias: list[float]
    trained_examples: int = 0
    epochs: int = 0
    confidence_threshold: float = 0.55
    minimum_vocabulary_coverage: float = 0.8
    target_decision_coverage: float = 0.8
    revision_history: list[dict] = field(default_factory=list)
    weak_trained_examples: int = 0
    weak_training_provenance: list[dict] | None = None

    @classmethod
    def initialize(
        cls, graph: SymbolGraph, *, dimension: int = 16,
        max_order: int = 8, seed: int = 17,
        context_values: Sequence[str] = (), require_reviewed: bool = True,
    ) -> "ParallelSparseHyperedgeModel":
        graph.validate(require_reviewed=require_reviewed)
        if not require_reviewed and any(item.reviewed for item in graph.evidence):
            raise ValueError("weak initialization graph must contain unreviewed evidence only")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not 4 <= dimension <= 128:
            raise ValueError("dimension must be between 4 and 128")
        if isinstance(max_order, bool) or not isinstance(max_order, int) or not 2 <= max_order <= 32:
            raise ValueError("max_order must be between 2 and 32")
        token_map = _tokens(graph)
        vocabulary = tuple(sorted(
            {token for values in token_map.values() for token in values}
            | {f"composition-context:{item}" for item in context_values}
        ))
        if not vocabulary:
            raise ValueError("graph must provide a non-empty relation vocabulary")
        rng = random.Random(seed)
        scale = 0.08 / math.sqrt(dimension)
        embeddings = {
            token: [rng.uniform(-scale, scale) for _ in range(dimension)]
            for token in vocabulary
        }
        factors = [
            [rng.uniform(-0.12, 0.12) for _ in range(dimension)]
            for _ in range(dimension)
        ]
        position_bias = [
            [rng.uniform(-0.04, 0.04) for _ in range(dimension)]
            for _ in range(max_order)
        ]
        pair_count = max_order * (max_order - 1) // 2
        feature_count = (max_order + pair_count + 1) * dimension
        output_weights = [
            [rng.uniform(-0.08, 0.08) for _ in range(feature_count)]
            for _ in range(3)
        ]
        return cls(
            dimension, max_order, vocabulary, embeddings, factors,
            position_bias, output_weights, [0.0, 0.0, 0.0],
        )

    def _slot_tokens(
        self, relation_id: str, token_map: dict[str, tuple[str, ...]],
        context: tuple[str, ...],
    ) -> tuple[str, ...]:
        if relation_id not in token_map:
            raise ValueError(f"unknown relation ID: {relation_id}")
        return token_map[relation_id] + tuple(
            f"composition-context:{item}" for item in context
        )

    def _forward_features_numpy(
        self, graph: SymbolGraph, relation_ids: tuple[str, ...],
        context: tuple[str, ...],
    ) -> tuple[list[float], list[list[float]], list[list[float]], float, list[tuple[str, ...]]]:
        """Vectorize slot projection and all pair/hyperedge interactions with NumPy."""
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("NumPy execution requires the optional numpy dependency") from exc
        if not isinstance(relation_ids, tuple) or not 2 <= len(relation_ids) <= self.max_order:
            raise ValueError(f"relation sequence length must be between 2 and {self.max_order}")
        if len(set(relation_ids)) != len(relation_ids):
            raise ValueError("relation sequence must not repeat relation IDs")
        token_map = _tokens(graph)
        slot_tokens = [self._slot_tokens(item, token_map, context) for item in relation_ids]
        vocabulary_index = {token: index for index, token in enumerate(self.vocabulary)}
        embedding_matrix = np.asarray(
            [self.embeddings[token] for token in self.vocabulary], dtype=np.float64,
        )
        slot_vectors = np.zeros((len(relation_ids), self.dimension), dtype=np.float64)
        coverages = []
        for position, tokens in enumerate(slot_tokens):
            known = [vocabulary_index[token] for token in tokens if token in vocabulary_index]
            coverages.append(len(known) / max(1, len(tokens)))
            if known:
                slot_vectors[position] = embedding_matrix[known].mean(axis=0)

        projected = np.tanh(
            slot_vectors @ np.asarray(self.factors, dtype=np.float64).T
            + np.asarray(self.position_bias[:len(relation_ids)], dtype=np.float64)
        )
        features = np.zeros(
            (self.max_order + self.max_order * (self.max_order - 1) // 2 + 1)
            * self.dimension,
            dtype=np.float64,
        )
        rank = self.dimension
        features[:len(relation_ids) * rank] = projected.reshape(-1)

        left, right = np.triu_indices(len(relation_ids), k=1)
        pair_features = projected[left] * projected[right]
        pair_offset = self.max_order * rank
        features[pair_offset:pair_offset + pair_features.size] = pair_features.reshape(-1)

        high_offset = pair_offset + (
            self.max_order * (self.max_order - 1) // 2
        ) * rank
        features[high_offset:high_offset + rank] = np.prod(1.0 + projected, axis=0)
        coverage = float(np.mean(coverages)) if coverages else 0.0
        return (
            features.tolist(), projected.tolist(), slot_vectors.tolist(),
            coverage, slot_tokens,
        )

    def _forward_features(
        self, graph: SymbolGraph, relation_ids: tuple[str, ...],
        context: tuple[str, ...], *, backend: str = "python",
    ) -> tuple[list[float], list[list[float]], list[list[float]], float, list[tuple[str, ...]]]:
        if backend == "numpy":
            return self._forward_features_numpy(graph, relation_ids, context)
        if backend != "python":
            raise ValueError("backend must be python or numpy")
        if not isinstance(relation_ids, tuple) or not 2 <= len(relation_ids) <= self.max_order:
            raise ValueError(f"relation sequence length must be between 2 and {self.max_order}")
        if len(set(relation_ids)) != len(relation_ids):
            raise ValueError("relation sequence must not repeat relation IDs")
        token_map = _tokens(graph)
        slot_tokens = [self._slot_tokens(item, token_map, context) for item in relation_ids]
        slot_vectors: list[list[float]] = []
        coverages: list[float] = []
        for tokens in slot_tokens:
            known = [token for token in tokens if token in self.embeddings]
            coverages.append(len(known) / max(1, len(tokens)))
            if known:
                slot_vectors.append([
                    sum(self.embeddings[token][j] for token in known) / len(known)
                    for j in range(self.dimension)
                ])
            else:
                slot_vectors.append([0.0] * self.dimension)

        # Independent slot projections: no slot consumes a previous slot state.
        projected: list[list[float]] = []
        for position, vector in enumerate(slot_vectors):
            projected.append([
                _sigmoid_tanh(
                    sum(vector[j] * self.factors[k][j] for j in range(self.dimension))
                    + self.position_bias[position][k]
                )
                for k in range(self.dimension)
            ])

        features = [0.0] * ((self.max_order + self.max_order * (self.max_order - 1) // 2 + 1) * self.dimension)
        rank = self.dimension
        for position, vector in enumerate(projected):
            offset = position * rank
            features[offset:offset + rank] = vector

        pair_offset = self.max_order * rank
        pair_index = 0
        for left in range(len(projected)):
            for right in range(left + 1, len(projected)):
                offset = pair_offset + pair_index * rank
                features[offset:offset + rank] = [
                    projected[left][k] * projected[right][k] for k in range(rank)
                ]
                pair_index += 1

        # A stable factorized all-slot hyperedge product. Expanding
        # product(1 + u_i) exposes every subset interaction, including the
        # full n-way term, while retaining non-vanishing gradients near zero.
        high_offset = pair_offset + (self.max_order * (self.max_order - 1) // 2) * rank
        features[high_offset:high_offset + rank] = [
            math.prod(1.0 + slot[k] for slot in projected) for k in range(rank)
        ]
        coverage = sum(coverages) / len(coverages) if coverages else 0.0
        return features, projected, slot_vectors, coverage, slot_tokens

    def _probabilities(self, features: Sequence[float]) -> list[float]:
        logits = [
            self.output_bias[c] + sum(w * x for w, x in zip(self.output_weights[c], features))
            for c in range(3)
        ]
        return _softmax(logits)

    def fit(
        self, graph: SymbolGraph, examples: Sequence[AdmittedCompositionExample],
        *, epochs: int = 80, learning_rate: float = 0.02,
        l2: float = 1e-5, seed: int = 17,
    ) -> list[float]:
        if self.weak_trained_examples:
            raise ValueError("Gold fit cannot update a model previously trained on weak labels")
        graph.validate()
        if not examples:
            raise ValueError("training examples must not be empty")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if isinstance(l2, bool) or not math.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and non-negative")
        for example in examples:
            if not isinstance(example, AdmittedCompositionExample):
                raise ValueError("training accepts typed M19/M1/M2 admitted examples only")
            example.validate(graph)
            if example.receipt.split != "train":
                raise ValueError("parallel model fitting accepts train split only")
            if len(example.order.relation_ids) > self.max_order:
                raise ValueError("training example exceeds configured max_order")
        if len({example.label.label for example in examples}) < 2:
            raise ValueError("training requires at least two target classes")

        rng = random.Random(seed)
        losses: list[float] = []
        self.trained_examples = len(examples)
        for _epoch in range(epochs):
            indices = list(range(len(examples)))
            rng.shuffle(indices)
            total_loss = 0.0
            for index in indices:
                example = examples[index]
                relation_ids = example.order.relation_ids
                features, projected, slot_vectors, _coverage, slot_tokens = self._forward_features(
                    graph, relation_ids, example.context,
                )
                probabilities = self._probabilities(features)
                target = example.label.label
                total_loss -= math.log(max(1e-12, probabilities[target]))
                delta = probabilities[:]
                delta[target] -= 1.0

                # Backpropagate through the classifier using the same
                # pre-update parameters that produced this forward pass.
                # Updating output_weights before computing feature_gradient
                # would mix two parameter versions in one SGD step.
                classifier_weights_before = [row[:] for row in self.output_weights]
                feature_gradient = [0.0] * len(features)
                for c in range(3):
                    for j, feature in enumerate(features):
                        feature_gradient[j] += delta[c] * classifier_weights_before[c][j]
                        self.output_weights[c][j] -= learning_rate * (
                            delta[c] * feature + l2 * self.output_weights[c][j]
                        )
                    self.output_bias[c] -= learning_rate * delta[c]

                rank = self.dimension
                projected_gradient = [[0.0] * rank for _ in projected]
                for position in range(len(projected)):
                    offset = position * rank
                    for k in range(rank):
                        projected_gradient[position][k] += feature_gradient[offset + k]

                pair_offset = self.max_order * rank
                pair_index = 0
                for left in range(len(projected)):
                    for right in range(left + 1, len(projected)):
                        offset = pair_offset + pair_index * rank
                        for k in range(rank):
                            grad = feature_gradient[offset + k]
                            projected_gradient[left][k] += grad * projected[right][k]
                            projected_gradient[right][k] += grad * projected[left][k]
                        pair_index += 1

                high_offset = pair_offset + (self.max_order * (self.max_order - 1) // 2) * rank
                for k in range(rank):
                    grad = feature_gradient[high_offset + k]
                    for position in range(len(projected)):
                        other_product = math.prod(
                            1.0 + projected[other][k]
                            for other in range(len(projected)) if other != position
                        )
                        projected_gradient[position][k] += grad * other_product

                factor_gradient = [[0.0] * self.dimension for _ in range(rank)]
                position_gradient = [[0.0] * rank for _ in range(self.max_order)]
                embedding_gradient: dict[str, list[float]] = {}
                for position, vector in enumerate(slot_vectors):
                    tokens = slot_tokens[position]
                    known = [token for token in tokens if token in self.embeddings]
                    if not known:
                        continue
                    for k in range(rank):
                        u = projected[position][k]
                        pre_gradient = projected_gradient[position][k] * (1.0 - u * u)
                        position_gradient[position][k] += pre_gradient
                        for j in range(self.dimension):
                            factor_gradient[k][j] += pre_gradient * vector[j]
                        for token in known:
                            grad = embedding_gradient.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                grad[j] += pre_gradient * self.factors[k][j] / len(known)

                for k in range(rank):
                    for j in range(self.dimension):
                        self.factors[k][j] -= learning_rate * (
                            factor_gradient[k][j] + l2 * self.factors[k][j]
                        )
                for position in range(self.max_order):
                    for k in range(rank):
                        self.position_bias[position][k] -= learning_rate * position_gradient[position][k]
                for token, gradient in embedding_gradient.items():
                    for j in range(self.dimension):
                        self.embeddings[token][j] -= learning_rate * (
                            gradient[j] + l2 * self.embeddings[token][j]
                        )
            losses.append(total_loss / len(examples))
        self.epochs += epochs
        return losses

    def fit_weak(
        self, graph: SymbolGraph, examples: Sequence[WeakCompositionExample], *,
        epochs: int = 20, learning_rate: float = 0.01,
        l2: float = 1e-5, seed: int = 17,
    ) -> list[float]:
        """Confidence-weighted exploratory fit on provenance-bound, unreviewed evidence.

        This path updates the same slot embeddings, position projections, pair
        interactions, full-order hyperedge and classifier as Gold fit(). It
        cannot create or consume M19/M1/M2 admission receipts and does not alter
        the stricter Gold fit() contract.
        """
        if self.trained_examples or self.revision_history:
            raise ValueError("weak fit requires a model that has not been updated by Gold training")
        if self.weak_trained_examples and self.weak_training_provenance is None:
            raise ValueError("legacy weak checkpoint lacks license provenance; initialize a separate model")
        graph.validate(require_reviewed=False)
        if any(item.reviewed for item in graph.evidence):
            raise ValueError("weak fit graph must contain unreviewed evidence only")
        if not examples:
            raise ValueError("weak training examples must not be empty")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if (
            isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0
            or isinstance(l2, bool) or not math.isfinite(l2) or l2 < 0
        ):
            raise ValueError("invalid weak optimizer configuration")
        example_ids = set()
        for example in examples:
            if not isinstance(example, WeakCompositionExample):
                raise TypeError("weak fitting accepts WeakCompositionExample only")
            example.validate(graph, max_order=self.max_order)
            if example.example_id in example_ids:
                raise ValueError("weak example IDs must be unique within a training batch")
            example_ids.add(example.example_id)
        batch_licenses = {item.license_id for item in examples}
        if len(batch_licenses) != 1:
            raise ValueError("weak training batch must use one isolated license cohort")
        existing_licenses = {
            row["license_id"] for row in (self.weak_training_provenance or [])
        }
        if existing_licenses and existing_licenses != batch_licenses:
            raise ValueError("weak model cannot mix license cohorts across training runs")
        manifest_bindings = {}
        manifest_counts = {}
        for item in examples:
            identity = (
                item.source_repository, item.source_revision, item.license_id,
                item.attribution_required, item.share_alike_required,
            )
            previous = manifest_bindings.setdefault(item.corpus_manifest_sha256, identity)
            if previous != identity:
                raise ValueError("one weak corpus manifest digest cannot identify conflicting provenance")
            manifest_counts[item.corpus_manifest_sha256] = manifest_counts.get(item.corpus_manifest_sha256, 0) + 1
        if len({item.label for item in examples}) < 2:
            raise ValueError("weak training requires at least two target classes")

        rng = random.Random(seed)
        losses: list[float] = []
        for _epoch in range(epochs):
            indices = list(range(len(examples)))
            rng.shuffle(indices)
            total_loss = 0.0
            for index in indices:
                example = examples[index]
                features, projected, slot_vectors, _coverage, slot_tokens = self._forward_features(
                    graph, example.relation_ids, example.context,
                )
                probabilities = self._probabilities(features)
                weight = float(example.confidence)
                total_loss -= weight * math.log(max(1e-12, probabilities[example.label]))
                delta = [value * weight for value in probabilities]
                delta[example.label] -= weight

                classifier_weights_before = [row[:] for row in self.output_weights]
                feature_gradient = [0.0] * len(features)
                for c in range(3):
                    for j, feature in enumerate(features):
                        feature_gradient[j] += delta[c] * classifier_weights_before[c][j]
                        self.output_weights[c][j] -= learning_rate * (
                            delta[c] * feature + l2 * self.output_weights[c][j]
                        )
                    self.output_bias[c] -= learning_rate * delta[c]

                rank = self.dimension
                projected_gradient = [[0.0] * rank for _ in projected]
                for position in range(len(projected)):
                    offset = position * rank
                    for k in range(rank):
                        projected_gradient[position][k] += feature_gradient[offset + k]

                pair_offset = self.max_order * rank
                pair_index = 0
                for left in range(len(projected)):
                    for right in range(left + 1, len(projected)):
                        offset = pair_offset + pair_index * rank
                        for k in range(rank):
                            grad = feature_gradient[offset + k]
                            projected_gradient[left][k] += grad * projected[right][k]
                            projected_gradient[right][k] += grad * projected[left][k]
                        pair_index += 1

                high_offset = pair_offset + (
                    self.max_order * (self.max_order - 1) // 2
                ) * rank
                for k in range(rank):
                    grad = feature_gradient[high_offset + k]
                    for position in range(len(projected)):
                        other_product = math.prod(
                            1.0 + projected[other][k]
                            for other in range(len(projected)) if other != position
                        )
                        projected_gradient[position][k] += grad * other_product

                factor_gradient = [[0.0] * self.dimension for _ in range(rank)]
                position_gradient = [[0.0] * rank for _ in range(self.max_order)]
                embedding_gradient: dict[str, list[float]] = {}
                for position, vector in enumerate(slot_vectors):
                    tokens = slot_tokens[position]
                    known = [token for token in tokens if token in self.embeddings]
                    if not known:
                        continue
                    for k in range(rank):
                        u = projected[position][k]
                        pre_gradient = projected_gradient[position][k] * (1.0 - u * u)
                        position_gradient[position][k] += pre_gradient
                        for j in range(self.dimension):
                            factor_gradient[k][j] += pre_gradient * vector[j]
                        for token in known:
                            grad = embedding_gradient.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                grad[j] += pre_gradient * self.factors[k][j] / len(known)

                for k in range(rank):
                    for j in range(self.dimension):
                        self.factors[k][j] -= learning_rate * (
                            factor_gradient[k][j] + l2 * self.factors[k][j]
                        )
                for position in range(self.max_order):
                    for k in range(rank):
                        self.position_bias[position][k] -= learning_rate * position_gradient[position][k]
                for token, gradient in embedding_gradient.items():
                    for j in range(self.dimension):
                        self.embeddings[token][j] -= learning_rate * (
                            gradient[j] + l2 * self.embeddings[token][j]
                        )
            losses.append(total_loss / len(examples))
            self._assert_finite_parameters()
        if self.weak_training_provenance is None:
            self.weak_training_provenance = []
        for digest, identity in sorted(manifest_bindings.items()):
            repository, revision, license_id, attribution, share_alike = identity
            existing = next((
                row for row in self.weak_training_provenance
                if row["corpus_manifest_sha256"] == digest
            ), None)
            if existing is None:
                self.weak_training_provenance.append({
                    "source_repository": repository,
                    "source_revision": revision,
                    "corpus_manifest_sha256": digest,
                    "license_id": license_id,
                    "training_permitted": True,
                    "attribution_required": attribution,
                    "share_alike_required": share_alike,
                    "example_count": manifest_counts[digest],
                })
            else:
                existing["example_count"] += manifest_counts[digest]
        self.weak_training_provenance.sort(key=lambda row: row["corpus_manifest_sha256"])
        self.weak_trained_examples += len(examples)
        self.epochs += epochs
        return losses

    def calibrate(
        self, graph: SymbolGraph, validation: Sequence[AdmittedCompositionExample], *,
        target_coverage: float = 0.8,
    ) -> dict:
        if self.weak_trained_examples:
            raise ValueError("Gold calibration cannot be applied to a weak-trained model")
        if not validation:
            raise ValueError("validation examples must not be empty")
        if isinstance(target_coverage, bool) or not math.isfinite(target_coverage) or not 0 < target_coverage <= 1:
            raise ValueError("target_coverage must be in (0, 1]")
        confidences: list[float] = []
        vocabulary_coverages: list[float] = []
        correct: list[bool] = []
        for example in validation:
            if not isinstance(example, AdmittedCompositionExample):
                raise ValueError("calibration accepts typed M19/M1/M2 admitted examples only")
            example.validate(graph)
            if example.receipt.split != "validation":
                raise ValueError("calibration accepts validation split only")
            if len(example.order.relation_ids) > self.max_order:
                raise ValueError("validation example exceeds configured max_order")
            features, _projected, _vectors, _coverage, _tokens_by_slot = self._forward_features(
                graph, example.order.relation_ids, example.context,
            )
            probabilities = self._probabilities(features)
            best = max(range(3), key=lambda index: probabilities[index])
            confidences.append(probabilities[best])
            vocabulary_coverages.append(_coverage)
            correct.append(CLASSES[best] == example.label.label)
        eligible = sorted(
            (
                confidence for confidence, coverage in zip(confidences, vocabulary_coverages)
                if coverage >= self.minimum_vocabulary_coverage
            ),
            reverse=True,
        )
        required = math.ceil(len(validation) * target_coverage)
        if len(eligible) < required:
            raise ValueError(
                "target decision coverage is infeasible under the minimum vocabulary coverage gate"
            )
        cutoff = max(0, required - 1)
        self.confidence_threshold = eligible[cutoff]
        self.target_decision_coverage = target_coverage
        accepted = [
            coverage >= self.minimum_vocabulary_coverage
            and confidence >= self.confidence_threshold
            for confidence, coverage in zip(confidences, vocabulary_coverages)
        ]
        accepted_count = sum(accepted)
        selective_correct = sum(
            is_correct for is_correct, keep in zip(correct, accepted) if keep
        )
        return {
            "validation_examples": len(validation),
            "target_coverage": target_coverage,
            "confidence_threshold": self.confidence_threshold,
            "achieved_coverage": accepted_count / len(validation),
            "selective_accuracy": (
                selective_correct / accepted_count if accepted_count else None
            ),
            "calibration_split": "validation",
        }

    def revise_from_counterexample(
        self, graph: SymbolGraph, example: AdmittedCompositionExample, *,
        responsible_relation_id: str, epochs: int = 5,
        learning_rate: float = 0.01, l2: float = 1e-5,
    ) -> CounterexampleRevision:
        """Apply an admitted counterexample update to one explicitly selected slot.

        The selected slot receives gradients from its unary, every incident
        pair, and the all-slot hyperedge channel. Other slot embeddings and
        position biases are left untouched; shared factors and the classifier
        remain shared model parameters.
        """
        if self.weak_trained_examples:
            raise ValueError("Gold counterexample revision cannot be applied to a weak-trained model")
        example.validate(graph)
        if example.receipt.split != "train":
            raise ValueError("counterexample revision requires a train-split M19/M1/M2 admission")
        if example.label.label not in (0, 1):
            raise ValueError("counterexample revision requires explicit positive or negative Gold")
        if responsible_relation_id not in example.order.relation_ids:
            raise ValueError("responsible relation must identify a slot in the adjudicated composition")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("revision epochs must be positive")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or isinstance(l2, bool)
            or not isinstance(l2, (int, float))
            or not math.isfinite(l2) or l2 < 0
        ):
            raise ValueError("invalid counterexample optimizer configuration")

        target_position = example.order.relation_ids.index(responsible_relation_id)
        before_features, *_ = self._forward_features(
            graph, example.order.relation_ids, example.context,
        )
        before = self._probabilities(before_features)
        if max(range(3), key=lambda index: before[index]) == example.label.label:
            raise ValueError("the supplied Gold example does not contradict the model's current top prediction")

        for _epoch in range(epochs):
            features, projected, slot_vectors, _coverage, slot_tokens = self._forward_features(
                graph, example.order.relation_ids, example.context,
            )
            probabilities = self._probabilities(features)
            delta = probabilities[:]
            delta[example.label.label] -= 1.0
            feature_gradient = [
                sum(delta[class_index] * self.output_weights[class_index][feature_index]
                    for class_index in range(3))
                for feature_index in range(len(features))
            ]

            rank = self.dimension
            position_offset = target_position * rank
            projected_gradient = feature_gradient[position_offset:position_offset + rank]
            pair_offset = self.max_order * rank
            pair_index = 0
            for left in range(len(projected)):
                for right in range(left + 1, len(projected)):
                    offset = pair_offset + pair_index * rank
                    if left == target_position:
                        for coordinate in range(rank):
                            projected_gradient[coordinate] += (
                                feature_gradient[offset + coordinate] * projected[right][coordinate]
                            )
                    elif right == target_position:
                        for coordinate in range(rank):
                            projected_gradient[coordinate] += (
                                feature_gradient[offset + coordinate] * projected[left][coordinate]
                            )
                    pair_index += 1

            high_offset = pair_offset + (
                self.max_order * (self.max_order - 1) // 2
            ) * rank
            for coordinate in range(rank):
                other_product = math.prod(
                    1.0 + projected[position][coordinate]
                    for position in range(len(projected)) if position != target_position
                )
                projected_gradient[coordinate] += (
                    feature_gradient[high_offset + coordinate] * other_product
                )

            pre_gradient = [
                projected_gradient[coordinate]
                * (1.0 - projected[target_position][coordinate] ** 2)
                for coordinate in range(rank)
            ]
            known_tokens = [
                token for token in slot_tokens[target_position]
                if token in self.embeddings
            ]
            embedding_gradient = {
                token: [
                    sum(pre_gradient[k] * self.factors[k][j] for k in range(rank))
                    / max(1, len(known_tokens))
                    for j in range(self.dimension)
                ]
                for token in known_tokens
            }

            for class_index in range(3):
                for feature_index, feature in enumerate(features):
                    self.output_weights[class_index][feature_index] -= learning_rate * (
                        delta[class_index] * feature
                        + l2 * self.output_weights[class_index][feature_index]
                    )
                self.output_bias[class_index] -= learning_rate * delta[class_index]

            for coordinate in range(rank):
                self.position_bias[target_position][coordinate] -= (
                    learning_rate * pre_gradient[coordinate]
                )
                for feature_index in range(self.dimension):
                    self.factors[coordinate][feature_index] -= learning_rate * (
                        pre_gradient[coordinate] * slot_vectors[target_position][feature_index]
                        + l2 * self.factors[coordinate][feature_index]
                    )
            for token, gradient in embedding_gradient.items():
                for feature_index in range(self.dimension):
                    self.embeddings[token][feature_index] -= learning_rate * (
                        gradient[feature_index]
                        + l2 * self.embeddings[token][feature_index]
                    )
            self._assert_finite_parameters()

        self.epochs += epochs
        after_features, *_ = self._forward_features(
            graph, example.order.relation_ids, example.context,
        )
        after = self._probabilities(after_features)
        record = CounterexampleRevision(
            revision_id=f"{example.label.example_id}:revision:{len(self.revision_history) + 1}",
            example_id=example.label.example_id,
            responsible_relation_id=responsible_relation_id,
            hop_index=target_position,
            target_label=example.label.label,
            before_probabilities=tuple(before),
            after_probabilities=tuple(after),
            evidence_ids=tuple(sorted(set(example.label.evidence_ids) | set(example.order.evidence_ids))),
            source_lineage=example.receipt.source_lineage,
            m2_verification_sha256=example.receipt.m2_verification_sha256,
            update_steps=epochs,
        )
        self.revision_history.append(json.loads(json.dumps(asdict(record))))
        return record

    def _assert_finite_parameters(self) -> None:
        vectors = list(self.embeddings.values()) + [self.output_bias]
        matrices = (self.factors, self.position_bias, self.output_weights)
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise ValueError("model update produced a non-finite parameter")
        if any(not math.isfinite(value) for matrix in matrices for row in matrix for value in row):
            raise ValueError("model update produced a non-finite matrix parameter")

    def predict_query(
        self, graph: SymbolGraph, query: NativeCompositionQuery, *, backend: str = "python",
    ) -> dict:
        query.validate(graph)
        _features, _projected, _vectors, coverage, _tokens_by_slot = self._forward_features(
            graph, query.ordered_relation_ids, query.context, backend=backend,
        )
        probabilities = self._probabilities(_features)
        best = max(range(3), key=lambda index: probabilities[index])
        evidence_ids: set[str] = set()
        relation_map = {item.relation_id: item for item in graph.relations}
        symbol_map = {item.symbol_id: item for item in graph.symbols}
        evidence_map = {item.evidence_id: item for item in graph.evidence}
        for relation_id in query.ordered_relation_ids:
            relation = relation_map[relation_id]
            evidence_ids.update(relation.evidence_ids)
            for _role, symbol_id in relation.roles:
                evidence_ids.update(symbol_map[symbol_id].evidence_ids)
        ordered_evidence = sorted(evidence_ids)
        unreviewed = [item for item in ordered_evidence if not evidence_map[item].reviewed]
        abstention_reason = (
            "LOW_TYPED_VOCABULARY_COVERAGE" if coverage < self.minimum_vocabulary_coverage
            else "LOW_PREDICTIVE_CONFIDENCE" if probabilities[best] < self.confidence_threshold
            else None
        )
        return {
            "decision": None if abstention_reason else CLASSES[best],
            "decision_status": "abstained" if abstention_reason else "classified",
            "predicted_class": CLASSES[best],
            "probabilities": {str(CLASSES[i]): probabilities[i] for i in range(3)},
            "coverage": coverage,
            "abstention_reason": abstention_reason,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "order_basis": "explicit_inference_hypothesis",
            "evidence_ids": ordered_evidence,
            "evidence_reviewed": not unreviewed,
            "unreviewed_evidence_ids": unreviewed,
            "gold_status": "not_gold",
            "model_type": MODEL_TYPE,
            "interaction": "all_pairs_plus_full_order_hyperedge",
            "interpretation_ceiling": "candidate_compatibility_under_explicit_order_hypothesis",
        }

    def predict(self, graph: SymbolGraph, example: AdmittedCompositionExample) -> dict:
        """Predict an admitted example using the shared native evaluator contract."""
        if self.weak_trained_examples:
            raise ValueError("Gold evaluation cannot use a weak-trained model")
        example.validate(graph)
        result = self.predict_query(
            graph, NativeCompositionQuery(example.order.relation_ids, example.context),
        )
        result["order_basis"] = "M19_adjudicated_Gold_order"
        result["evidence_ids"] = sorted(
            set(result["evidence_ids"]) | set(example.order.evidence_ids)
        )
        result["admission_verification_sha256"] = example.receipt.m2_verification_sha256
        return result

    def predict_many(
        self, graph: SymbolGraph, queries: Sequence[NativeCompositionQuery], *,
        backend: str = "python",
    ) -> list[dict]:
        """Score independent sparse hyperedges; NumPy also vectorizes each hyperedge internally."""
        return [self.predict_query(graph, query, backend=backend) for query in queries]

    def to_dict(self) -> dict:
        return {
            "model_type": MODEL_TYPE,
            "schema_version": 1,
            "dimension": self.dimension,
            "max_order": self.max_order,
            "vocabulary": list(self.vocabulary),
            "embeddings": self.embeddings,
            "factors": self.factors,
            "position_bias": self.position_bias,
            "output_weights": self.output_weights,
            "output_bias": self.output_bias,
            "trained_examples": self.trained_examples,
            "epochs": self.epochs,
            "confidence_threshold": self.confidence_threshold,
            "minimum_vocabulary_coverage": self.minimum_vocabulary_coverage,
            "target_decision_coverage": self.target_decision_coverage,
            "revision_history": self.revision_history,
            "weak_trained_examples": self.weak_trained_examples,
            "weak_training_provenance": self.weak_training_provenance,
        }

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        target.write_text(encoded + "\n", encoding="utf-8")
        return hashlib.sha256(target.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "ParallelSparseHyperedgeModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("model_type") != MODEL_TYPE or payload.get("schema_version") != 1:
            raise ValueError("unsupported parallel sparse hyperedge checkpoint")
        dimension = payload.get("dimension")
        max_order = payload.get("max_order")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not 4 <= dimension <= 128:
            raise ValueError("checkpoint dimension must be between 4 and 128")
        if isinstance(max_order, bool) or not isinstance(max_order, int) or not 2 <= max_order <= 32:
            raise ValueError("checkpoint max_order must be between 2 and 32")
        vocabulary = payload.get("vocabulary")
        embeddings = payload.get("embeddings")
        if (
            not isinstance(vocabulary, list)
            or any(not isinstance(token, str) or not token for token in vocabulary)
            or len(set(vocabulary)) != len(vocabulary)
            or not isinstance(embeddings, dict)
            or set(embeddings) != set(vocabulary)
        ):
            raise ValueError("checkpoint vocabulary/embedding keys are invalid")
        for name in (
            "confidence_threshold", "minimum_vocabulary_coverage",
            "target_decision_coverage",
        ):
            value = payload.get(name, {
                "confidence_threshold": 0.55,
                "minimum_vocabulary_coverage": 0.8,
                "target_decision_coverage": 0.8,
            }[name])
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"checkpoint {name} must be finite")
            if not 0.0 <= value <= 1.0 or (name == "target_decision_coverage" and value == 0.0):
                raise ValueError(f"checkpoint {name} is outside its valid range")
        revision_history = payload.get("revision_history", [])
        if not isinstance(revision_history, list) or any(not isinstance(row, dict) for row in revision_history):
            raise ValueError("checkpoint revision history must be a list of records")
        weak_trained_examples = payload.get("weak_trained_examples", 0)
        if isinstance(weak_trained_examples, bool) or not isinstance(weak_trained_examples, int) or weak_trained_examples < 0:
            raise ValueError("checkpoint weak training count must be a non-negative integer")
        weak_provenance = payload.get("weak_training_provenance")
        if weak_provenance is not None:
            if not isinstance(weak_provenance, list):
                raise ValueError("checkpoint weak training provenance must be a list or null")
            seen_digests = set()
            seen_licenses = set()
            provenance_count = 0
            for row in weak_provenance:
                required = {
                    "source_repository", "source_revision", "corpus_manifest_sha256",
                    "license_id", "training_permitted", "attribution_required",
                    "share_alike_required", "example_count",
                }
                if not isinstance(row, dict) or set(row) != required:
                    raise ValueError("checkpoint weak training provenance record is malformed")
                for key in ("source_repository", "source_revision"):
                    if not isinstance(row[key], str) or not row[key].strip():
                        raise ValueError("checkpoint weak training provenance source identity is invalid")
                digest = row["corpus_manifest_sha256"]
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("checkpoint weak training manifest digest is invalid")
                license_id = row["license_id"]
                if license_id not in {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}:
                    raise ValueError("checkpoint weak training license is unsupported")
                if row["training_permitted"] is not True:
                    raise ValueError("checkpoint weak training permission is missing")
                if not isinstance(row["attribution_required"], bool) or not isinstance(row["share_alike_required"], bool):
                    raise ValueError("checkpoint weak license obligations are invalid")
                if license_id in {"CC-BY-4.0", "CC-BY-SA-4.0"} and not row["attribution_required"]:
                    raise ValueError("checkpoint weak CC BY attribution obligation is missing")
                if license_id == "CC-BY-SA-4.0" and not row["share_alike_required"]:
                    raise ValueError("checkpoint weak CC BY-SA share-alike obligation is missing")
                count = row["example_count"]
                if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                    raise ValueError("checkpoint weak provenance example_count is invalid")
                if digest in seen_digests:
                    raise ValueError("checkpoint weak training manifest digests must be unique")
                seen_digests.add(digest)
                seen_licenses.add(license_id)
                provenance_count += count
            if len(seen_licenses) > 1:
                raise ValueError("checkpoint weak training provenance mixes license cohorts")
            if provenance_count != weak_trained_examples:
                raise ValueError("checkpoint weak provenance count does not match weak_trained_examples")
        elif weak_trained_examples == 0:
            weak_provenance = []
        model = cls(
            dimension=payload["dimension"], max_order=payload["max_order"],
            vocabulary=tuple(payload["vocabulary"]), embeddings=payload["embeddings"],
            factors=payload["factors"], position_bias=payload["position_bias"],
            output_weights=payload["output_weights"], output_bias=payload["output_bias"],
            trained_examples=payload.get("trained_examples", 0),
            epochs=payload.get("epochs", 0),
            confidence_threshold=payload.get("confidence_threshold", 0.55),
            minimum_vocabulary_coverage=payload.get("minimum_vocabulary_coverage", 0.8),
            target_decision_coverage=payload.get("target_decision_coverage", 0.8),
            revision_history=payload.get("revision_history", []),
            weak_trained_examples=weak_trained_examples,
            weak_training_provenance=weak_provenance,
        )
        if len(model.output_weights) != 3 or len(model.output_bias) != 3:
            raise ValueError("invalid classifier dimensions")
        if any(len(row) != len(model.output_weights[0]) for row in model.output_weights):
            raise ValueError("inconsistent classifier feature dimensions")
        expected_features = (
            model.max_order + model.max_order * (model.max_order - 1) // 2 + 1
        ) * model.dimension
        if any(len(row) != expected_features for row in model.output_weights):
            raise ValueError("checkpoint classifier feature shape mismatch")
        if len(model.embeddings) != len(model.vocabulary):
            raise ValueError("checkpoint vocabulary/embedding mismatch")
        if any(len(row) != model.dimension for row in model.embeddings.values()):
            raise ValueError("checkpoint embedding dimension mismatch")
        if len(model.factors) != model.dimension or any(
            len(row) != model.dimension for row in model.factors
        ):
            raise ValueError("checkpoint factor shape mismatch")
        if len(model.position_bias) != model.max_order or any(
            len(row) != model.dimension for row in model.position_bias
        ):
            raise ValueError("checkpoint position-bias shape mismatch")
        parameter_vectors = list(model.embeddings.values()) + [model.output_bias]
        parameter_matrices = (model.factors, model.position_bias, model.output_weights)
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for vector in parameter_vectors for value in vector
        ) or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for matrix in parameter_matrices for row in matrix for value in row
        ):
            raise ValueError("checkpoint contains non-finite or non-numeric model parameters")
        return model


def train_parallel_sparse_hyperedge_model(
    graph: SymbolGraph, examples: Sequence[AdmittedCompositionExample], *,
    dimension: int = 16, max_order: int = 8, epochs: int = 80,
    learning_rate: float = 0.02, seed: int = 17,
) -> tuple[ParallelSparseHyperedgeModel, list[float]]:
    context_values = tuple(sorted({
        value for example in examples for value in example.context
    }))
    model = ParallelSparseHyperedgeModel.initialize(
        graph, dimension=dimension, max_order=max_order, seed=seed,
        context_values=context_values,
    )
    losses = model.fit(
        graph, examples, epochs=epochs, learning_rate=learning_rate, seed=seed,
    )
    return model, losses
