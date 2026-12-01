"""Native multi-task Classiang foundation model.

The shared trunk is a non-autoregressive sparse hyperedge encoder. Task heads
are independently versioned readouts over the shared structural representation.
This module deliberately does not use Transformer self-attention or token-wise
autoregressive state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Mapping, Sequence

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample,
    NativeCompositionQuery,
    _tokens,
)

MODEL_TYPE = "zhouyi-classiang-native-foundation-v1"
ARCHITECTURE = "independent-role-bound-slot-encoder+all-pairs+n-way-composition+multi-task-heads"


def _softmax(values: Sequence[float]) -> list[float]:
    peak = max(values)
    exponentials = [math.exp(max(-60.0, min(0.0, value - peak))) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _finite(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


_TASK_AI_PROVENANCE_FIELDS = (
    "example_id", "task", "label", "source_family", "group_id",
    "evidence_ids", "reviewer_id", "adjudication_id", "scope",
    "reviewer_ids", "reviewer_invocation_ids", "adjudication_invocation_id",
    "model_provider", "reviewer_model_ids", "reviewer_model_versions",
    "adjudicator_model_id", "adjudicator_model_version", "label_basis",
)


def task_annotation_provenance_sha256(value) -> str:
    """Digest the complete AI task annotation and its reviewer/model invocation metadata."""
    sequence_fields = {
        "evidence_ids", "reviewer_ids", "reviewer_invocation_ids",
        "reviewer_model_ids", "reviewer_model_versions",
    }
    material = {}
    for field in _TASK_AI_PROVENANCE_FIELDS:
        item = value[field] if isinstance(value, Mapping) else getattr(value, field)
        material[field] = list(item) if field in sequence_fields else item
    raw = json.dumps(
        material, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ReviewedTaskAnnotation:
    """AI-reviewed task label bound to admitted evidence and invocation provenance."""

    example_id: str
    task: str
    label: str
    source_family: str
    group_id: str
    evidence_ids: tuple[str, ...]
    reviewer_id: str
    adjudication_id: str
    scope: str
    reviewer_ids: tuple[str, ...]
    reviewer_invocation_ids: tuple[str, ...]
    adjudication_invocation_id: str
    model_provider: str
    reviewer_model_ids: tuple[str, ...]
    reviewer_model_versions: tuple[str, ...]
    adjudicator_model_id: str
    adjudicator_model_version: str
    ai_review_provenance_sha256: str
    label_basis: str = "ai_reviewed_task"
    reviewed: bool = True

    def validate_for(
        self,
        example: AdmittedCompositionExample,
        *,
        task: str,
        label_space: set[str],
    ) -> None:
        if self.example_id != example.label.example_id:
            raise ValueError("task annotation example identity mismatch")
        if self.task != task:
            raise ValueError("task annotation task identity mismatch")
        if self.label not in label_space:
            raise ValueError(f"task {task!r} target is outside its declared label space")
        if self.source_family != example.label.source_family or self.group_id != example.label.group_id:
            raise ValueError("task annotation source-family/group identity mismatch")
        admitted_evidence = set(example.label.evidence_ids) | set(example.order.evidence_ids)
        if (
            not self.evidence_ids
            or len(set(self.evidence_ids)) != len(self.evidence_ids)
            or not set(self.evidence_ids).issubset(admitted_evidence)
        ):
            raise ValueError("task annotation evidence must be non-empty, unique and admitted for its example")
        scalar_values = (
            self.example_id, self.task, self.label, self.source_family,
            self.group_id, self.reviewer_id, self.adjudication_id, self.scope,
            self.adjudication_invocation_id, self.model_provider,
            self.adjudicator_model_id, self.adjudicator_model_version,
            self.label_basis,
        )
        if (
            not all(isinstance(value, str) and value.strip() for value in scalar_values)
            or not self.reviewed
            or self.label_basis != "ai_reviewed_task"
        ):
            raise ValueError("task annotation requires AI review and explicit AI adjudication")
        if (
            not isinstance(self.reviewer_ids, tuple) or len(self.reviewer_ids) != 2
            or any(not isinstance(value, str) or not value.strip() for value in self.reviewer_ids)
            or len(set(self.reviewer_ids)) != 2
            or self.reviewer_id not in self.reviewer_ids
        ):
            raise ValueError("task annotation requires exactly two distinct AI reviewer IDs")
        if (
            not isinstance(self.reviewer_invocation_ids, tuple)
            or len(self.reviewer_invocation_ids) != 2
            or any(not isinstance(value, str) or not value.strip() for value in self.reviewer_invocation_ids)
            or len(set(self.reviewer_invocation_ids)) != 2
            or self.adjudication_invocation_id in self.reviewer_invocation_ids
        ):
            raise ValueError("task annotation requires two blind AI invocations and a separate adjudication invocation")
        if self.adjudication_id in self.reviewer_ids:
            raise ValueError("task AI adjudicator must be distinct from both reviewers")
        if (
            not isinstance(self.reviewer_model_ids, tuple) or len(self.reviewer_model_ids) != 2
            or not isinstance(self.reviewer_model_versions, tuple) or len(self.reviewer_model_versions) != 2
            or any(not isinstance(value, str) or not value.strip()
                   for value in (*self.reviewer_model_ids, *self.reviewer_model_versions))
        ):
            raise ValueError("task annotation must record each AI reviewer model and version")
        digest = self.ai_review_provenance_sha256
        if (
            not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError("task annotation requires a lowercase AI review provenance SHA-256")
        if digest != task_annotation_provenance_sha256(self):
            raise ValueError("task annotation AI provenance digest does not match its result and invocation metadata")


STRUCTURE_ENCODER_MODEL_TYPE = "zhouyi-classiang-native-structure-encoder-v1"


@dataclass
class NativeStructureEncoder:
    """Independent role-bound graph encoder; not a wrapper around the C-stage model."""

    dimension: int
    max_order: int
    vocabulary: tuple[str, ...]
    embeddings: dict[str, list[float]]
    relation_embeddings: dict[str, list[float]]
    role_embeddings: dict[str, list[float]]
    position_embeddings: list[list[float]]
    slot_projection: list[list[float]]
    output_weights: list[list[float]]
    output_bias: list[float]
    minimum_vocabulary_coverage: float = 0.35
    trained_examples: int = 0
    epochs: int = 0

    @property
    def feature_count(self) -> int:
        return (self.max_order + self.max_order * (self.max_order - 1) // 2 + 1) * self.dimension

    @classmethod
    def initialize(cls, graph: SymbolGraph, *, dimension: int = 32, max_order: int = 8,
                   seed: int = 17, context_values: Sequence[str] = ()) -> "NativeStructureEncoder":
        graph.validate(require_reviewed=False)
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 2:
            raise ValueError("dimension must be an integer >= 2")
        if isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 2:
            raise ValueError("max_order must be an integer >= 2")
        if any(not isinstance(v, str) or not v.strip() for v in context_values):
            raise ValueError("context values must be non-empty strings")
        token_map = _tokens(graph)
        vocab = {token for values in token_map.values() for token in values}
        vocab.update(f"context:{value}" for value in context_values)
        relation_types = sorted({row.relation_type for row in graph.relations})
        roles = sorted({role for row in graph.relations for role, _ in row.roles})
        if not vocab or not relation_types or not roles:
            raise ValueError("initialization requires a typed relation graph")
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(dimension)

        def table(keys):
            return {key: [rng.uniform(-scale, scale) for _ in range(dimension)] for key in keys}

        projection = [[rng.uniform(-scale, scale) for _ in range(dimension)] for _ in range(dimension)]
        positions = [[rng.uniform(-scale, scale) for _ in range(dimension)] for _ in range(max_order)]
        feature_count = (max_order + max_order * (max_order - 1) // 2 + 1) * dimension
        output_weights = [[rng.uniform(-0.02, 0.02) for _ in range(feature_count)] for _ in range(3)]
        return cls(
            dimension, max_order, tuple(sorted(vocab)), table(sorted(vocab)),
            table(relation_types), table(roles), positions, projection,
            output_weights, [0.0, 0.0, 0.0],
        )

    def _forward_cache(self, graph: SymbolGraph, relation_ids: tuple[str, ...],
                       context: tuple[str, ...] = ()):
        graph.validate(require_reviewed=False)
        if not isinstance(relation_ids, tuple) or len(relation_ids) < 2:
            raise ValueError("at least two ordered relations are required")
        if len(relation_ids) > self.max_order or len(set(relation_ids)) != len(relation_ids):
            raise ValueError("invalid composition order or configured maximum order")
        if any(not isinstance(v, str) or not v.strip() for v in context):
            raise ValueError("context values must be non-empty strings")
        relation_map = {row.relation_id: row for row in graph.relations}
        token_map = _tokens(graph)
        projected, bases, component_rows, all_tokens = [], [], [], []
        known = total = 0
        for position, relation_id in enumerate(relation_ids):
            if relation_id not in relation_map:
                raise ValueError(f"unknown relation ID: {relation_id}")
            relation = relation_map[relation_id]
            components = [("embeddings", token) for token in token_map[relation_id]]
            components.append(("relation_embeddings", relation.relation_type))
            components.extend(("role_embeddings", role) for role, _ in relation.roles)
            components.extend(("embeddings", f"context:{value}") for value in context)
            total += len(components)
            rows = [(table_name, token) for table_name, token in components
                    if token in getattr(self, table_name)]
            known += len(rows)
            all_tokens.extend(token for table_name, token in components if table_name == "embeddings")
            if not rows:
                raise ValueError("relation has no known native vocabulary components")
            base = [sum(getattr(self, table_name)[token][i] for table_name, token in rows) / len(rows)
                    for i in range(self.dimension)]
            pre = [sum(self.slot_projection[o][i] * base[i] for i in range(self.dimension))
                   + self.position_embeddings[position][o] for o in range(self.dimension)]
            slot = [math.tanh(max(-30.0, min(30.0, value))) for value in pre]
            projected.append(slot)
            bases.append(base)
            component_rows.append(rows)

        slots = len(projected)
        features = []
        for i in range(self.max_order):
            features.extend(projected[i] if i < slots else [0.0] * self.dimension)
        for i in range(self.max_order):
            for j in range(i + 1, self.max_order):
                features.extend(
                    [projected[i][k] * projected[j][k] for k in range(self.dimension)]
                    if i < slots and j < slots else [0.0] * self.dimension
                )
        features.extend([math.prod(projected[i][k] for i in range(slots))
                         for k in range(self.dimension)])
        cache = {"slots": slots, "projected": projected, "bases": bases,
                 "components": component_rows}
        return features, projected, bases, known / max(1, total), all_tokens, cache

    def _forward_features(self, graph, relation_ids, context=(), *, backend="python"):
        if backend != "python":
            raise ValueError("native structure encoder supports backend='python' only")
        features, projected, bases, coverage, tokens, _ = self._forward_cache(graph, relation_ids, context)
        return features, projected, bases, coverage, tokens

    def _backprop_core(self, cache, feature_gradient, *, learning_rate, l2):
        slots, projected = cache["slots"], cache["projected"]
        dim = self.dimension
        cursor = 0
        slot_grad = [[0.0] * dim for _ in range(slots)]
        for i in range(self.max_order):
            block = feature_gradient[cursor:cursor + dim]
            cursor += dim
            if i < slots:
                slot_grad[i] = list(block)
        for i in range(self.max_order):
            for j in range(i + 1, self.max_order):
                block = feature_gradient[cursor:cursor + dim]
                cursor += dim
                if i < slots and j < slots:
                    for k, value in enumerate(block):
                        slot_grad[i][k] += value * projected[j][k]
                        slot_grad[j][k] += value * projected[i][k]
        full_grad = feature_gradient[cursor:cursor + dim]
        for i in range(slots):
            for k, value in enumerate(full_grad):
                slot_grad[i][k] += value * math.prod(projected[j][k] for j in range(slots) if j != i)

        grad_projection = [[0.0] * dim for _ in range(dim)]
        grad_positions = [[0.0] * dim for _ in range(self.max_order)]
        grad_tables = {}
        for i in range(slots):
            delta = [slot_grad[i][k] * (1.0 - projected[i][k] ** 2) for k in range(dim)]
            base = cache["bases"][i]
            for out in range(dim):
                grad_positions[i][out] += delta[out]
                for inp in range(dim):
                    grad_projection[out][inp] += delta[out] * base[inp]
            base_grad = [sum(self.slot_projection[out][inp] * delta[out] for out in range(dim))
                         for inp in range(dim)]
            rows = cache["components"][i]
            for table_name, token in rows:
                grad = grad_tables.setdefault((table_name, token), [0.0] * dim)
                for k in range(dim):
                    grad[k] += base_grad[k] / len(rows)

        for out in range(dim):
            for inp in range(dim):
                value = self.slot_projection[out][inp]
                self.slot_projection[out][inp] -= learning_rate * (grad_projection[out][inp] + l2 * value)
        for i in range(self.max_order):
            for k in range(dim):
                value = self.position_embeddings[i][k]
                self.position_embeddings[i][k] -= learning_rate * (grad_positions[i][k] + l2 * value)
        for (table_name, token), grad in grad_tables.items():
            vector = getattr(self, table_name)[token]
            for k in range(dim):
                vector[k] -= learning_rate * (grad[k] + l2 * vector[k])

    def _assert_finite_parameters(self):
        for table in (self.embeddings, self.relation_embeddings, self.role_embeddings):
            for vector in table.values():
                if any(not _finite(value) for value in vector):
                    raise ValueError("non-finite native foundation embedding")
        for matrix in (self.position_embeddings, self.slot_projection, self.output_weights):
            for row in matrix:
                if any(not _finite(value) for value in row):
                    raise ValueError("non-finite native foundation matrix")
        if any(not _finite(value) for value in self.output_bias):
            raise ValueError("non-finite native foundation bias")

    def fit(self, graph, examples, *, epochs=80, learning_rate=0.02, l2=1e-5, seed=17):
        graph.validate()
        if not examples:
            raise ValueError("native foundation training requires admitted examples")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be positive")
        if not _finite(learning_rate) or learning_rate <= 0 or not _finite(l2) or l2 < 0:
            raise ValueError("invalid native foundation optimizer configuration")
        for example in examples:
            if not isinstance(example, AdmittedCompositionExample):
                raise TypeError("training requires typed admitted examples")
            example.validate(graph)
            if example.receipt.split != "train":
                raise ValueError("foundation fitting accepts train split only")
        rng, losses = random.Random(seed), []
        for _ in range(epochs):
            order = list(range(len(examples)))
            rng.shuffle(order)
            total_loss = 0.0
            for index in order:
                example = examples[index]
                features, _slots, _bases, _coverage, _tokens, cache = self._forward_cache(
                    graph, example.order.relation_ids, example.context)
                logits = [self.output_bias[c] + sum(w * x for w, x in zip(self.output_weights[c], features))
                          for c in range(3)]
                probs = _softmax(logits)
                target = example.label.label
                total_loss -= math.log(max(1e-12, probs[target]))
                delta = probs[:]
                delta[target] -= 1.0
                feature_grad = [sum(self.output_weights[c][j] * delta[c] for c in range(3))
                                for j in range(self.feature_count)]
                for c in range(3):
                    for j, feature in enumerate(features):
                        self.output_weights[c][j] -= learning_rate * (
                            delta[c] * feature + l2 * self.output_weights[c][j])
                    self.output_bias[c] -= learning_rate * delta[c]
                self._backprop_core(cache, feature_grad, learning_rate=learning_rate, l2=l2)
            losses.append(total_loss / len(examples))
        self.trained_examples += len(examples)
        self.epochs += epochs
        self._assert_finite_parameters()
        return losses

    def predict_query(self, graph, query, *, backend="python"):
        query.validate(graph)
        features, _slots, _bases, coverage, tokens = self._forward_features(
            graph, query.ordered_relation_ids, query.context, backend=backend)
        logits = [self.output_bias[c] + sum(w * x for w, x in zip(self.output_weights[c], features))
                  for c in range(3)]
        probs = _softmax(logits)
        best = max(range(3), key=probs.__getitem__)
        confidence = probs[best]
        abstention = ("LOW_TYPED_VOCABULARY_COVERAGE" if coverage < self.minimum_vocabulary_coverage
                      else "LOW_COMPOSITION_CONFIDENCE" if confidence < 0.55 else None)
        return {
            "model_type": STRUCTURE_ENCODER_MODEL_TYPE,
            "predicted_class": best,
            "decision": None if abstention else best,
            "decision_status": "abstained" if abstention else "classified",
            "abstention_reason": abstention,
            "confidence": confidence,
            "probabilities": {str(i): probs[i] for i in range(3)},
            "coverage": coverage,
            "vocabulary_tokens_seen": len(tokens),
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "context": list(query.context),
        }

    def predict(self, graph, example):
        example.validate(graph)
        return self.predict_query(graph, NativeCompositionQuery(example.order.relation_ids, example.context))

    def to_dict(self):
        return {
            "schema_version": 1, "model_type": STRUCTURE_ENCODER_MODEL_TYPE,
            "architecture": "independent-role-bound-slot-encoder+all-pairs+n-way-composition",
            "dimension": self.dimension, "max_order": self.max_order,
            "vocabulary": list(self.vocabulary), "embeddings": self.embeddings,
            "relation_embeddings": self.relation_embeddings, "role_embeddings": self.role_embeddings,
            "position_embeddings": self.position_embeddings, "slot_projection": self.slot_projection,
            "output_weights": self.output_weights, "output_bias": self.output_bias,
            "minimum_vocabulary_coverage": self.minimum_vocabulary_coverage,
            "trained_examples": self.trained_examples, "epochs": self.epochs,
        }

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or data.get("model_type") != STRUCTURE_ENCODER_MODEL_TYPE:
            raise ValueError("unsupported native structure encoder checkpoint")
        d, order = data.get("dimension"), data.get("max_order")
        if isinstance(d, bool) or not isinstance(d, int) or d < 2 or isinstance(order, bool) or not isinstance(order, int) or order < 2:
            raise ValueError("invalid native structure encoder dimensions")
        vocab, embeddings = data.get("vocabulary"), data.get("embeddings")
        rels, roles = data.get("relation_embeddings"), data.get("role_embeddings")
        if not isinstance(vocab, list) or not vocab or len(set(vocab)) != len(vocab) or not isinstance(embeddings, dict) or set(vocab) != set(embeddings):
            raise ValueError("invalid native structure encoder vocabulary")
        for table in (embeddings, rels, roles):
            if not isinstance(table, dict) or not table:
                raise ValueError("invalid native structure encoder embedding table")
            if any(not isinstance(v, list) or len(v) != d or any(not _finite(x) for x in v) for v in table.values()):
                raise ValueError("invalid native structure encoder embedding vector")
        positions, projection = data.get("position_embeddings"), data.get("slot_projection")
        weights, bias = data.get("output_weights"), data.get("output_bias")
        feature_count = (order + order * (order - 1) // 2 + 1) * d
        if not isinstance(positions, list) or len(positions) != order or any(not isinstance(r, list) or len(r) != d for r in positions):
            raise ValueError("invalid native position embeddings")
        if not isinstance(projection, list) or len(projection) != d or any(not isinstance(r, list) or len(r) != d for r in projection):
            raise ValueError("invalid native slot projection")
        if not isinstance(weights, list) or len(weights) != 3 or any(not isinstance(r, list) or len(r) != feature_count for r in weights):
            raise ValueError("invalid native composition head")
        if not isinstance(bias, list) or len(bias) != 3:
            raise ValueError("invalid native composition bias")
        for matrix in (positions, projection, weights):
            if any(not _finite(x) for row in matrix for x in row):
                raise ValueError("non-finite native structure encoder parameters")
        if any(not _finite(x) for x in bias):
            raise ValueError("non-finite native structure encoder bias")
        coverage = data.get("minimum_vocabulary_coverage", 0.35)
        trained, epochs = data.get("trained_examples", 0), data.get("epochs", 0)
        if not _finite(coverage) or not 0 <= coverage <= 1:
            raise ValueError("invalid native vocabulary coverage threshold")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (trained, epochs)):
            raise ValueError("invalid native training counters")
        return cls(d, order, tuple(vocab), embeddings, rels, roles, positions, projection,
                   weights, bias, float(coverage), trained, epochs)


@dataclass
class NativeClassiangFoundationModel(NativeStructureEncoder):
    """Shared native structure encoder with independently trainable task heads.

    The composition head and shared encoder are trained using admitted
    composition labels. Additional heads are trained from explicit, separately
    reviewed task labels. Head-only knowledge updates keep the shared trunk
    fixed, are evidence-bound, and can be rolled back by restoring the prior
    sealed checkpoint.
    """

    task_heads: dict[str, dict] = field(default_factory=dict)
    model_version: int = 1
    update_history: list[dict] = field(default_factory=list)

    @classmethod
    def initialize(
        cls,
        graph: SymbolGraph,
        *,
        task_label_spaces: Mapping[str, Sequence[str]],
        dimension: int = 32,
        max_order: int = 8,
        seed: int = 17,
        context_values: Sequence[str] = (),
    ) -> "NativeClassiangFoundationModel":
        if not isinstance(task_label_spaces, Mapping) or not task_label_spaces:
            raise ValueError("at least one explicit task label space is required")
        core = NativeStructureEncoder.initialize(
            graph, dimension=dimension, max_order=max_order,
            seed=seed, context_values=context_values,
        )
        feature_count = (
            max_order + max_order * (max_order - 1) // 2 + 1
        ) * dimension
        rng = random.Random(seed + 1)
        heads: dict[str, dict] = {}
        for task, raw_labels in sorted(task_label_spaces.items()):
            if not isinstance(task, str) or not task.strip() or task == "composition":
                raise ValueError("task names must be non-empty and cannot shadow composition")
            if isinstance(raw_labels, (str, bytes)):
                raise ValueError(f"task {task!r} label space must be a sequence of labels, not text")
            labels = tuple(raw_labels)
            if (
                len(labels) < 2
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels)
            ):
                raise ValueError(f"task {task!r} requires at least two unique non-empty labels")
            heads[task] = {
                "labels": list(labels),
                "weights": [
                    [rng.uniform(-0.04, 0.04) for _ in range(feature_count)]
                    for _ in labels
                ],
                "bias": [0.0 for _ in labels],
                "confidence_threshold": 0.55,
                "target_coverage": 0.8,
                "updates": 0,
            }
        return cls(
            **core.__dict__,
            task_heads=heads,
            model_version=1,
            update_history=[],
        )

    def _validate_training_inputs(
        self,
        graph: SymbolGraph,
        examples: Sequence[AdmittedCompositionExample],
        task_targets: Mapping[str, Mapping[str, ReviewedTaskAnnotation]],
    ) -> dict[str, dict[str, str]]:
        if not examples:
            raise ValueError("foundation training requires admitted examples")
        if not isinstance(task_targets, Mapping) or not task_targets:
            raise ValueError("foundation training requires explicit task targets")
        by_id: dict[str, AdmittedCompositionExample] = {}
        for example in examples:
            if not isinstance(example, AdmittedCompositionExample):
                raise TypeError("foundation examples must be typed admitted examples")
            if example.label.example_id in by_id:
                raise ValueError("foundation example IDs must be unique")
            example.validate(graph)
            if example.receipt.split != "train":
                raise ValueError("foundation fitting accepts train-split receipts only")
            by_id[example.label.example_id] = example
        normalized: dict[str, dict[str, str]] = {}
        for task, values in task_targets.items():
            if task not in self.task_heads:
                raise ValueError(f"unknown foundation task head: {task}")
            if not isinstance(values, Mapping) or not values:
                raise ValueError(f"task {task!r} requires a non-empty target mapping")
            labels = set(self.task_heads[task]["labels"])
            normalized_values: dict[str, str] = {}
            for example_id, annotation in values.items():
                if example_id not in by_id:
                    raise ValueError(f"task {task!r} references an example outside the train split")
                if not isinstance(annotation, ReviewedTaskAnnotation):
                    raise TypeError("task targets must be independently reviewed ReviewedTaskAnnotation records")
                annotation.validate_for(by_id[example_id], task=task, label_space=labels)
                normalized_values[example_id] = annotation.label
            if len(set(normalized_values.values())) < 2:
                raise ValueError(f"task {task!r} requires at least two observed target classes")
            normalized[task] = normalized_values
        return normalized

    def _fit_task_heads(
        self,
        graph: SymbolGraph,
        examples: Sequence[AdmittedCompositionExample],
        task_targets: Mapping[str, Mapping[str, str]],
        *,
        epochs: int,
        learning_rate: float,
        l2: float,
        seed: int,
    ) -> dict[str, dict]:
        rng = random.Random(seed)
        example_by_id = {row.label.example_id: row for row in examples}
        reports: dict[str, dict] = {}
        calibrations: dict[str, tuple[float, float]] = {}
        for task, targets in task_targets.items():
            head = self.task_heads[task]
            labels = head["labels"]
            label_index = {label: index for index, label in enumerate(labels)}
            rows = [
                (example_by_id[example_id], label_index[target])
                for example_id, target in targets.items()
            ]
            losses: list[float] = []
            for _epoch in range(epochs):
                order = list(range(len(rows)))
                rng.shuffle(order)
                total_loss = 0.0
                for row_index in order:
                    example, target = rows[row_index]
                    features, *_ = self._forward_features(
                        graph, example.order.relation_ids, example.context,
                    )
                    logits = [
                        head["bias"][class_index]
                        + sum(weight * feature for weight, feature in zip(
                            head["weights"][class_index], features,
                        ))
                        for class_index in range(len(labels))
                    ]
                    probabilities = _softmax(logits)
                    total_loss -= math.log(max(1e-12, probabilities[target]))
                    delta = probabilities[:]
                    delta[target] -= 1.0
                    for class_index in range(len(labels)):
                        for feature_index, feature in enumerate(features):
                            head["weights"][class_index][feature_index] -= learning_rate * (
                                delta[class_index] * feature
                                + l2 * head["weights"][class_index][feature_index]
                            )
                        head["bias"][class_index] -= learning_rate * delta[class_index]
                    if any(
                        not _finite(value)
                        for row in head["weights"] for value in row
                    ) or any(not _finite(value) for value in head["bias"]):
                        raise ValueError(f"task head {task!r} produced non-finite parameters")
                losses.append(total_loss / len(rows))
            head["updates"] += len(rows) * epochs
            reports[task] = {
                "training_examples": len(rows),
                "epochs": epochs,
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "labels": list(labels),
            }
        return reports

    def fit_foundation(
        self,
        graph: SymbolGraph,
        examples: Sequence[AdmittedCompositionExample],
        task_targets: Mapping[str, Mapping[str, ReviewedTaskAnnotation]],
        *,
        epochs: int = 80,
        learning_rate: float = 0.02,
        l2: float = 1e-5,
        seed: int = 17,
    ) -> dict:
        """Jointly optimize the shared native encoder and every supervised task head.

        Composition labels and independently reviewed task annotations contribute
        gradients to the same native structural representation in each example step.
        """
        graph.validate()
        normalized = self._validate_training_inputs(graph, examples, task_targets)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not _finite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not _finite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and non-negative")
        previous_state = copy.deepcopy(self.__dict__)
        try:
            rng = random.Random(seed)
            example_by_id = {row.label.example_id: row for row in examples}
            task_label_indices = {
                task: {label: index for index, label in enumerate(self.task_heads[task]["labels"])}
                for task in normalized
            }
            task_epoch_losses = {task: [] for task in normalized}
            task_counts = {task: len(targets) for task, targets in normalized.items()}
            composition_epoch_losses: list[float] = []
            for _epoch in range(epochs):
                order = list(range(len(examples)))
                rng.shuffle(order)
                composition_total = 0.0
                task_totals = {task: 0.0 for task in normalized}
                task_seen = {task: 0 for task in normalized}
                for row_index in order:
                    example = examples[row_index]
                    features, _slots, _bases, _coverage, _tokens, cache = self._forward_cache(
                        graph, example.order.relation_ids, example.context,
                    )
                    feature_gradient = [0.0] * self.feature_count

                    # Composition objective contributes to the shared trunk.
                    composition_logits = [
                        self.output_bias[class_index]
                        + sum(weight * feature for weight, feature in zip(
                            self.output_weights[class_index], features,
                        ))
                        for class_index in range(3)
                    ]
                    composition_probabilities = _softmax(composition_logits)
                    composition_target = example.label.label
                    composition_total -= math.log(max(1e-12, composition_probabilities[composition_target]))
                    composition_delta = composition_probabilities[:]
                    composition_delta[composition_target] -= 1.0
                    for feature_index in range(self.feature_count):
                        feature_gradient[feature_index] += sum(
                            self.output_weights[class_index][feature_index] * composition_delta[class_index]
                            for class_index in range(3)
                        )
                    for class_index in range(3):
                        for feature_index, feature in enumerate(features):
                            self.output_weights[class_index][feature_index] -= learning_rate * (
                                composition_delta[class_index] * feature
                                + l2 * self.output_weights[class_index][feature_index]
                            )
                        self.output_bias[class_index] -= learning_rate * composition_delta[class_index]

                    # Each independently reviewed task objective contributes to
                    # the same feature gradient before the encoder is updated.
                    example_id = example.label.example_id
                    for task, targets in normalized.items():
                        target_label = targets.get(example_id)
                        if target_label is None:
                            continue
                        head = self.task_heads[task]
                        labels = head["labels"]
                        target = task_label_indices[task][target_label]
                        logits = [
                            head["bias"][class_index]
                            + sum(weight * feature for weight, feature in zip(
                                head["weights"][class_index], features,
                            ))
                            for class_index in range(len(labels))
                        ]
                        probabilities = _softmax(logits)
                        task_totals[task] -= math.log(max(1e-12, probabilities[target]))
                        delta = probabilities[:]
                        delta[target] -= 1.0
                        for feature_index in range(self.feature_count):
                            feature_gradient[feature_index] += sum(
                                head["weights"][class_index][feature_index] * delta[class_index]
                                for class_index in range(len(labels))
                            )
                        for class_index in range(len(labels)):
                            for feature_index, feature in enumerate(features):
                                head["weights"][class_index][feature_index] -= learning_rate * (
                                    delta[class_index] * feature
                                    + l2 * head["weights"][class_index][feature_index]
                                )
                            head["bias"][class_index] -= learning_rate * delta[class_index]
                        head["updates"] += 1
                        task_seen[task] += 1
                        if any(
                            not _finite(value)
                            for row in head["weights"] for value in row
                        ) or any(not _finite(value) for value in head["bias"]):
                            raise ValueError(f"task head {task!r} produced non-finite parameters")

                    self._backprop_core(
                        cache, feature_gradient, learning_rate=learning_rate, l2=l2,
                    )

                composition_epoch_losses.append(composition_total / len(examples))
                for task in normalized:
                    if task_seen[task] == 0:
                        raise ValueError(f"task {task!r} had no supervised updates in this epoch")
                    task_epoch_losses[task].append(task_totals[task] / task_seen[task])

            self.trained_examples += len(examples) * epochs
            self.epochs += epochs
            task_reports = {
                task: {
                    "training_examples": task_counts[task],
                    "epochs": epochs,
                    "initial_loss": task_epoch_losses[task][0],
                    "final_loss": task_epoch_losses[task][-1],
                    "labels": list(self.task_heads[task]["labels"]),
                    "joint_shared_encoder_optimization": True,
                }
                for task in normalized
            }
            self.model_version += 1
            self._assert_finite_parameters()
            return {
                "model_type": MODEL_TYPE,
                "model_version": self.model_version,
                "architecture": ARCHITECTURE,
                "composition_training_examples": len(examples),
                "training_source_families": sorted({
                    row.label.source_family for row in examples
                }),
                "training_evidence_ids": sorted({
                    evidence_id for row in examples
                    for evidence_id in (*row.label.evidence_ids, *row.order.evidence_ids)
                }),
                "m2_verification_sha256": sorted({
                    row.receipt.m2_verification_sha256 for row in examples
                }),
                "composition_initial_loss": composition_epoch_losses[0],
                "composition_final_loss": composition_epoch_losses[-1],
                "task_reports": task_reports,
                "training_split": "train",
                "task_targets_are_explicit": True,
                "joint_shared_encoder_optimization": True,
                "training_objectives": ["composition", *sorted(normalized)],
                "task_annotation_provenance": [
                    {
                        "task": task,
                        "example_id": annotation.example_id,
                        "label": annotation.label,
                        "source_family": annotation.source_family,
                        "group_id": annotation.group_id,
                        "evidence_ids": list(annotation.evidence_ids),
                        "reviewer_id": annotation.reviewer_id,
                        "reviewer_ids": list(annotation.reviewer_ids),
                        "reviewer_invocation_ids": list(annotation.reviewer_invocation_ids),
                        "adjudication_id": annotation.adjudication_id,
                        "adjudication_invocation_id": annotation.adjudication_invocation_id,
                        "model_provider": annotation.model_provider,
                        "reviewer_model_ids": list(annotation.reviewer_model_ids),
                        "reviewer_model_versions": list(annotation.reviewer_model_versions),
                        "adjudicator_model_id": annotation.adjudicator_model_id,
                        "adjudicator_model_version": annotation.adjudicator_model_version,
                        "ai_review_provenance_sha256": annotation.ai_review_provenance_sha256,
                        "scope": annotation.scope,
                    }
                    for task, annotations in sorted(task_targets.items())
                    for annotation in sorted(annotations.values(), key=lambda row: row.example_id)
                ],
            }
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(previous_state)
            raise

    def calibrate_task_heads(
        self,
        graph: SymbolGraph,
        validation_examples: Sequence[AdmittedCompositionExample],
        task_targets: Mapping[str, Mapping[str, ReviewedTaskAnnotation]],
        *,
        target_coverage: float = 0.8,
    ) -> dict[str, dict]:
        """Calibrate task-head selective decisions using validation receipts only."""
        graph.validate()
        if not validation_examples:
            raise ValueError("task calibration requires validation examples")
        if (
            isinstance(target_coverage, bool)
            or not _finite(target_coverage)
            or not 0.0 < target_coverage <= 1.0
        ):
            raise ValueError("target_coverage must be in (0, 1]")
        by_id: dict[str, AdmittedCompositionExample] = {}
        for example in validation_examples:
            if not isinstance(example, AdmittedCompositionExample):
                raise TypeError("validation examples must be typed admitted examples")
            example.validate(graph)
            if example.receipt.split != "validation":
                raise ValueError("task calibration accepts validation-split receipts only")
            if example.label.example_id in by_id:
                raise ValueError("validation example IDs must be unique")
            by_id[example.label.example_id] = example
        if not isinstance(task_targets, Mapping) or not task_targets:
            raise ValueError("task calibration requires explicit reviewed task targets")
        reports: dict[str, dict] = {}
        calibrations: dict[str, tuple[float, float]] = {}
        for task, targets in task_targets.items():
            if task not in self.task_heads or not isinstance(targets, Mapping) or not targets:
                raise ValueError(f"invalid validation targets for task {task!r}")
            if len(targets) < 2 or any(
                not isinstance(annotation, ReviewedTaskAnnotation)
                for annotation in targets.values()
            ):
                raise ValueError(f"task {task!r} requires at least two reviewed validation annotations")
            if len({annotation.label for annotation in targets.values()}) < 2:
                raise ValueError(f"task {task!r} requires at least two validation labels")
            labels = self.task_heads[task]["labels"]
            label_index = {label: index for index, label in enumerate(labels)}
            rows = []
            for example_id, annotation in targets.items():
                if example_id not in by_id:
                    raise ValueError(f"task {task!r} references an example outside validation")
                if not isinstance(annotation, ReviewedTaskAnnotation):
                    raise TypeError("validation targets must be independently reviewed ReviewedTaskAnnotation records")
                example = by_id[example_id]
                annotation.validate_for(example, task=task, label_space=set(labels))
                features, _projected, _vectors, coverage, _tokens = self._forward_features(
                    graph, example.order.relation_ids, example.context,
                )
                head = self.task_heads[task]
                logits = [
                    head["bias"][index]
                    + sum(weight * feature for weight, feature in zip(
                        head["weights"][index], features,
                    ))
                    for index in range(len(labels))
                ]
                probabilities = _softmax(logits)
                best = max(range(len(probabilities)), key=probabilities.__getitem__)
                rows.append((max(probabilities), coverage, best == label_index[annotation.label]))
            eligible = sorted(
                (confidence for confidence, coverage, _correct in rows
                 if coverage >= self.minimum_vocabulary_coverage),
                reverse=True,
            )
            required = math.ceil(len(rows) * target_coverage)
            if len(eligible) < required:
                raise ValueError(
                    f"task {task!r} target coverage is infeasible under vocabulary gate"
                )
            threshold = eligible[required - 1]
            accepted = [
                coverage >= self.minimum_vocabulary_coverage and confidence >= threshold
                for confidence, coverage, _correct in rows
            ]
            accepted_count = sum(accepted)
            correct_count = sum(
                correct for (_confidence, _coverage, correct), keep in zip(rows, accepted)
                if keep
            )
            calibrations[task] = (threshold, target_coverage)
            reports[task] = {
                "validation_examples": len(rows),
                "target_coverage": target_coverage,
                "achieved_coverage": accepted_count / len(rows),
                "confidence_threshold": threshold,
                "selective_accuracy": correct_count / accepted_count if accepted_count else None,
                "calibration_split": "validation",
            }
        for task, (threshold, coverage) in calibrations.items():
            self.task_heads[task]["confidence_threshold"] = threshold
            self.task_heads[task]["target_coverage"] = coverage
        return reports

    def update_task_heads(
        self,
        graph: SymbolGraph,
        examples: Sequence[AdmittedCompositionExample],
        task_targets: Mapping[str, Mapping[str, ReviewedTaskAnnotation]],
        *,
        epochs: int = 5,
        learning_rate: float = 0.005,
        l2: float = 1e-5,
        seed: int = 29,
    ) -> dict:
        """Apply an evidence-bound adapter update while freezing the shared trunk."""
        graph.validate()
        normalized = self._validate_training_inputs(graph, examples, task_targets)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if not _finite(learning_rate) or learning_rate <= 0 or not _finite(l2) or l2 < 0:
            raise ValueError("invalid incremental-update optimizer configuration")
        for example in examples:
            _, _, _, coverage, _ = self._forward_features(
                graph, example.order.relation_ids, example.context,
            )
            if coverage < self.minimum_vocabulary_coverage:
                raise ValueError("incremental update rejected: insufficient trained-vocabulary coverage")
        previous_heads = json.loads(json.dumps(self.task_heads))
        previous_version = self.model_version
        previous_history = copy.deepcopy(self.update_history)
        try:
            reports = self._fit_task_heads(
                graph, examples, normalized, epochs=epochs,
                learning_rate=learning_rate, l2=l2, seed=seed,
            )
            self.model_version += 1
            evidence_records = [
                {
                    "example_id": example.label.example_id,
                    "group_id": example.label.group_id,
                    "source_family": example.label.source_family,
                    "evidence_ids": sorted(set(
                        example.label.evidence_ids + example.order.evidence_ids
                    )),
                    "source_lineage": list(example.receipt.source_lineage),
                    "m2_verification_sha256": example.receipt.m2_verification_sha256,
                }
                for example in sorted(examples, key=lambda row: row.label.example_id)
            ]
            task_annotation_provenance = [
                {
                    "task": task,
                    "example_id": annotation.example_id,
                    "label": annotation.label,
                    "source_family": annotation.source_family,
                    "group_id": annotation.group_id,
                    "evidence_ids": list(annotation.evidence_ids),
                    "reviewer_id": annotation.reviewer_id,
                    "reviewer_ids": list(annotation.reviewer_ids),
                    "reviewer_invocation_ids": list(annotation.reviewer_invocation_ids),
                    "adjudication_id": annotation.adjudication_id,
                    "adjudication_invocation_id": annotation.adjudication_invocation_id,
                    "model_provider": annotation.model_provider,
                    "reviewer_model_ids": list(annotation.reviewer_model_ids),
                    "reviewer_model_versions": list(annotation.reviewer_model_versions),
                    "adjudicator_model_id": annotation.adjudicator_model_id,
                    "adjudicator_model_version": annotation.adjudicator_model_version,
                    "ai_review_provenance_sha256": annotation.ai_review_provenance_sha256,
                    "scope": annotation.scope,
                }
                for task, annotations in sorted(task_targets.items())
                for annotation in sorted(annotations.values(), key=lambda row: row.example_id)
            ]
            record = {
                "model_version": self.model_version,
                "previous_model_version": previous_version,
                "update_kind": "evidence_bound_task_head_update",
                "example_ids": sorted(example.label.example_id for example in examples),
                "task_names": sorted(normalized),
                "evidence_records": evidence_records,
                "task_annotation_provenance": task_annotation_provenance,
                "shared_encoder_frozen": True,
            }
            self.update_history.append(record)
            self._assert_finite_parameters()
            return {"update": record, "task_reports": reports}
        except Exception:
            self.task_heads = previous_heads
            self.model_version = previous_version
            self.update_history = previous_history
            raise

    def predict_query(
        self,
        graph: SymbolGraph,
        query: NativeCompositionQuery,
        *,
        backend: str = "python",
    ) -> dict:
        result = super().predict_query(graph, query, backend=backend)
        features, *_ = self._forward_features(
            graph, query.ordered_relation_ids, query.context, backend=backend,
        )
        task_predictions: dict[str, dict] = {}
        for task, head in sorted(self.task_heads.items()):
            logits = [
                head["bias"][index]
                + sum(weight * feature for weight, feature in zip(
                    head["weights"][index], features,
                ))
                for index in range(len(head["labels"]))
            ]
            probabilities = _softmax(logits)
            best = max(range(len(probabilities)), key=probabilities.__getitem__)
            confidence = probabilities[best]
            abstention_reason = (
                "LOW_TYPED_VOCABULARY_COVERAGE"
                if result["coverage"] < self.minimum_vocabulary_coverage
                else "LOW_TASK_CONFIDENCE"
                if confidence < head.get("confidence_threshold", 0.55)
                else None
            )
            task_predictions[task] = {
                "decision": None if abstention_reason else head["labels"][best],
                "predicted_label": head["labels"][best],
                "decision_status": "abstained" if abstention_reason else "classified",
                "abstention_reason": abstention_reason,
                "confidence": confidence,
                "confidence_threshold": head.get("confidence_threshold", 0.55),
                "probabilities": {
                    label: probabilities[index]
                    for index, label in enumerate(head["labels"])
                },
            }
        result.update({
            "model_type": MODEL_TYPE,
            "model_version": self.model_version,
            "architecture": ARCHITECTURE,
            "task_predictions": task_predictions,
            "task_head_names": sorted(self.task_heads),
        })
        return result

    def to_dict(self) -> dict:
        payload = super().to_dict()
        payload.update({
            "model_type": MODEL_TYPE,
            "foundation_architecture": ARCHITECTURE,
            "task_heads": self.task_heads,
            "model_version": self.model_version,
            "update_history": self.update_history,
        })
        return payload

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        temporary = target.with_name(target.name + ".tmp")
        with temporary.open("wb") as stream:
            stream.write(encoded + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "NativeClassiangFoundationModel":
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("model_type") != MODEL_TYPE
            or payload.get("foundation_architecture") != ARCHITECTURE
        ):
            raise ValueError("unsupported native Classiang foundation checkpoint")
        core_payload = dict(payload)
        for key in (
            "foundation_architecture", "task_heads", "model_version", "update_history",
        ):
            core_payload.pop(key, None)
        core_payload["model_type"] = STRUCTURE_ENCODER_MODEL_TYPE
        with tempfile.TemporaryDirectory(prefix="classiang-foundation-load-") as temp:
            core_path = Path(temp) / "core.json"
            core_path.write_text(
                json.dumps(core_payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            core = NativeStructureEncoder.load(core_path)
        task_heads = payload.get("task_heads")
        model_version = payload.get("model_version")
        update_history = payload.get("update_history")
        if not isinstance(task_heads, dict) or not task_heads:
            raise ValueError("foundation checkpoint requires task heads")
        if isinstance(model_version, bool) or not isinstance(model_version, int) or model_version < 1:
            raise ValueError("invalid foundation model version")
        if not isinstance(update_history, list) or any(not isinstance(row, dict) for row in update_history):
            raise ValueError("invalid foundation update history")
        feature_count = (
            core.max_order + core.max_order * (core.max_order - 1) // 2 + 1
        ) * core.dimension
        for task, head in task_heads.items():
            if not isinstance(task, str) or not task.strip() or not isinstance(head, dict):
                raise ValueError("invalid foundation task head")
            labels, weights, bias = head.get("labels"), head.get("weights"), head.get("bias")
            if (
                not isinstance(labels, list) or len(labels) < 2
                or any(not isinstance(label, str) or not label for label in labels)
                or len(set(labels)) != len(labels)
                or not isinstance(weights, list) or len(weights) != len(labels)
                or any(not isinstance(row, list) or len(row) != feature_count for row in weights)
                or not isinstance(bias, list) or len(bias) != len(labels)
                or any(not _finite(value) for row in weights for value in row)
                or any(not _finite(value) for value in bias)
            ):
                raise ValueError(f"invalid foundation task head: {task}")
            for name, default in (("confidence_threshold", 0.55), ("target_coverage", 0.8)):
                value = head.get(name, default)
                if not _finite(value) or not 0.0 <= value <= 1.0 or (
                    name == "target_coverage" and value == 0.0
                ):
                    raise ValueError(f"invalid task calibration field: {task}.{name}")
            updates = head.get("updates", 0)
            if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
                raise ValueError(f"invalid task update counter: {task}")
        return cls(
            **core.__dict__,
            task_heads=task_heads,
            model_version=model_version,
            update_history=update_history,
        )
