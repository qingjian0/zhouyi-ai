"""Trainable native relational-composition core (research prototype).

The model operates on typed SymbolGraph relations, not token sequences. Each
relation is encoded from its predicate, ordered role slots, typed symbols,
attributes, conditions and context. A recurrent composition operator consumes
an AI-adjudicated relation sequence. M19/M1/M2 admission receipts are
required for every training example. This is not yet a language foundation
model; it is the first trainable operator core for controlled validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Sequence

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
from prototype.training_rights_receipts import run_training_rights_preflight

MODEL_TYPE = "zhouyi-classiang-native-relational-composition-v2"
CLASSES = (0, 1, 2)  # explicit-negative, positive, adjudicated-unknown


def _tanh(x: float) -> float:
    return math.tanh(max(-30.0, min(30.0, x)))


def _softmax(values: Sequence[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(max(-60.0, min(0.0, value - peak))) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _matvec(matrix: list[list[float]], vector: Sequence[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def _transpose_matvec(matrix: list[list[float]], vector: Sequence[float]) -> list[float]:
    return [sum(matrix[i][j] * vector[i] for i in range(len(matrix)))
            for j in range(len(matrix[0]))]


def _tokens(graph: SymbolGraph) -> dict[str, tuple[str, ...]]:
    symbol_map = {item.symbol_id: item for item in graph.symbols}
    result: dict[str, tuple[str, ...]] = {}
    for relation in graph.relations:
        values = [f"relation:{relation.relation_type}"]
        values.extend(f"relation-condition:{item}" for item in relation.conditions)
        values.extend(f"relation-context:{item}" for item in relation.context)
        for role, symbol_id in relation.roles:
            symbol = symbol_map[symbol_id]
            values.extend((
                f"role:{role}", f"symbol-type:{symbol.symbol_type}",
                f"domain:{symbol.domain}",
                f"role-binding:{role}|type={symbol.symbol_type}|domain={symbol.domain}",
            ))
            values.extend(f"symbol-context:{item}" for item in symbol.context)
            values.extend(
                f"role-context:{role}|{item}" for item in symbol.context
            )
            for key, value in symbol.attributes:
                values.extend((
                    f"attribute-key:{key}", f"attribute-value:{key}={value}",
                    f"role-attribute:{role}|{key}={value}",
                ))
        result[relation.relation_id] = tuple(values)
    return result


def _composition_link_components(
    graph: SymbolGraph, left_relation_id: str, right_relation_id: str,
) -> tuple[tuple[str, float], ...]:
    """Directed role/symbol features for a shared-symbol transition."""
    relation_map = {item.relation_id: item for item in graph.relations}
    symbol_map = {item.symbol_id: item for item in graph.symbols}
    left, right = relation_map[left_relation_id], relation_map[right_relation_id]
    left_roles = {symbol_id: role for role, symbol_id in left.roles}
    right_roles = {symbol_id: role for role, symbol_id in right.roles}
    shared = sorted(set(left_roles) & set(right_roles))
    if not shared:
        return (("composition-link:disconnected", 1.0),)

    weights: dict[str, float] = {"composition-link:connected": 1.0}
    per_link = 1.0 / len(shared)
    for symbol_id in shared:
        symbol = symbol_map[symbol_id]
        left_role, right_role = left_roles[symbol_id], right_roles[symbol_id]
        weights[f"role:{left_role}"] = weights.get(f"role:{left_role}", 0.0) + per_link
        weights[f"role:{right_role}"] = weights.get(f"role:{right_role}", 0.0) - per_link
        features = [
            f"symbol-type:{symbol.symbol_type}",
            f"domain:{symbol.domain}",
            *(f"attribute-key:{key}" for key, _ in symbol.attributes),
            *(f"attribute-value:{key}={value}" for key, value in symbol.attributes),
            *(f"symbol-context:{item}" for item in symbol.context),
        ]
        feature_weight = per_link / max(1, len(features))
        for token in features:
            weights[token] = weights.get(token, 0.0) + feature_weight
    return tuple(sorted((token, weight) for token, weight in weights.items() if weight))


def _weighted_embedding(
    embeddings: dict[str, list[float]], components: tuple[tuple[str, float], ...],
    dimension: int,
) -> tuple[list[float], float]:
    known = [(token, weight) for token, weight in components if token in embeddings]
    vector = [0.0] * dimension
    for token, weight in known:
        for index, value in enumerate(embeddings[token]):
            vector[index] += weight * value
    return vector, len(known) / max(1, len(components))



@dataclass(frozen=True)
class OrderAdjudication:
    """Explicit sequence semantics; never derive order from sorted relation IDs."""
    relation_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    reviewer_id: str
    adjudicator_id: str
    scope: str

    def validate(self, label: CompositionLabel, receipt: NativeGoldAdmissionReceipt) -> None:
        if not isinstance(self.relation_ids, tuple) or len(self.relation_ids) < 2:
            raise ValueError("ordered composition requires at least two relation IDs")
        if len(set(self.relation_ids)) != len(self.relation_ids):
            raise ValueError("ordered composition relation IDs must be unique")
        if self.relation_ids != label.composition_order:
            raise ValueError("ordered sequence must exactly match the M19-adjudicated relation sequence")
        if not isinstance(self.evidence_ids, tuple) or not self.evidence_ids:
            raise ValueError("composition order requires explicit evidence IDs")
        if not set(self.evidence_ids) <= set(receipt.native_evidence_ids):
            raise ValueError("composition-order evidence is not covered by M19/M1/M2 admission")
        if self.evidence_ids != label.composition_order_evidence_ids:
            raise ValueError("composition-order evidence must exactly match the M19-adjudicated evidence mapping")
        if self.reviewer_id != label.reviewer_id or self.adjudicator_id != label.adjudication_id:
            raise ValueError("composition-order adjudicators must match the admitted M19 label")
        if not self.scope or not self.scope.strip():
            raise ValueError("composition-order scope must be explicit")


@dataclass(frozen=True)
class AdmittedCompositionExample:
    label: CompositionLabel
    receipt: NativeGoldAdmissionReceipt
    order: OrderAdjudication
    context: tuple[str, ...] = ()

    def validate(self, graph: SymbolGraph) -> None:
        self.label.validate(graph)
        if self.label.annotation_schema_version != 2:
            raise ValueError("order-sensitive native training requires M19 composition annotation schema-v2")
        if self.label.label_basis != "ai_reviewed_pair" or not self.label.reviewed:
            raise ValueError("native operator training only accepts adjudicated Gold")
        if not isinstance(self.receipt, NativeGoldAdmissionReceipt):
            raise ValueError("a typed M19/M1/M2 NativeGoldAdmissionReceipt is required")
        if self.receipt.example_id != self.label.example_id:
            raise ValueError("admission receipt example_id mismatch")
        if self.receipt.ai_review_provenance_sha256 != self.label.ai_review_provenance_sha256:
            raise ValueError("admission receipt AI provenance digest mismatch")
        if not set(self.label.evidence_ids) <= set(self.receipt.native_evidence_ids):
            raise ValueError("admission receipt does not cover all label evidence")
        if self.receipt.split not in ("train", "validation", "test", "ood_test"):
            raise ValueError("unsupported admitted M2 dataset split")
        if not isinstance(self.context, tuple) or any(not isinstance(x, str) or not x.strip() for x in self.context):
            raise ValueError("context must be a tuple of non-empty strings")
        self.order.validate(self.label, self.receipt)


@dataclass(frozen=True)
class NativeCompositionQuery:
    """Unlabelled inference input; its sequence is a hypothesis, not Gold."""
    ordered_relation_ids: tuple[str, ...]
    context: tuple[str, ...] = ()

    def validate(self, graph: SymbolGraph) -> None:
        graph.validate(require_reviewed=False)
        if not isinstance(self.ordered_relation_ids, tuple) or len(self.ordered_relation_ids) < 2:
            raise ValueError("an inference query requires at least two explicitly ordered relation IDs")
        if any(not isinstance(item, str) or not item.strip() for item in self.ordered_relation_ids):
            raise ValueError("inference relation IDs must be non-empty strings")
        if len(set(self.ordered_relation_ids)) != len(self.ordered_relation_ids):
            raise ValueError("inference relation sequence cannot repeat relation IDs")
        known = {item.relation_id for item in graph.relations}
        if not set(self.ordered_relation_ids) <= known:
            raise ValueError("inference query references an unknown relation ID")
        if not isinstance(self.context, tuple) or any(not isinstance(item, str) or not item.strip() for item in self.context):
            raise ValueError("inference context must be a tuple of non-empty strings")
        if len(set(self.context)) != len(self.context):
            raise ValueError("inference context values must be unique")


@dataclass(frozen=True)
class CounterexampleRevision:
    revision_id: str
    example_id: str
    responsible_relation_id: str
    hop_index: int
    target_label: int
    before_probabilities: tuple[float, float, float]
    after_probabilities: tuple[float, float, float]
    evidence_ids: tuple[str, ...]
    source_lineage: tuple[str, ...]
    m2_verification_sha256: str
    update_steps: int


@dataclass
class NativeRelationalCompositionModel:
    dimension: int
    vocabulary: tuple[str, ...]
    embeddings: dict[str, list[float]]
    recurrent: list[list[float]]
    relation_projection: list[list[float]]
    context_projection: list[list[float]]
    link_projection: list[list[float]]
    recurrent_bias: list[float]
    output_weights: list[list[float]]
    output_bias: list[float]
    trained_examples: int = 0
    epochs: int = 0
    confidence_threshold: float = 0.55
    minimum_coverage: float = 0.8
    revision_history: list[dict] = field(default_factory=list)

    @classmethod
    def initialize(cls, graph: SymbolGraph, *, dimension: int = 24, seed: int = 17, context_values: Sequence[str] = ()):
        graph.validate()
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not 4 <= dimension <= 256:
            raise ValueError("dimension must be between 4 and 256")
        rng = random.Random(seed)
        vocab = sorted({token for values in _tokens(graph).values() for token in values}
                       | {f"composition-context:{item}" for rel in graph.relations
                          for item in (*rel.conditions, *rel.context)}
                       | {f"composition-context:{item}" for item in context_values}
                       | {"composition-link:connected", "composition-link:disconnected"})
        scale = 0.08 / math.sqrt(dimension)
        embeddings = {token: [rng.uniform(-scale, scale) for _ in range(dimension)]
                      for token in vocab}
        def matrix(rows: int, cols: int, factor: float = 0.12):
            return [[rng.uniform(-factor, factor) for _ in range(cols)] for _ in range(rows)]
        return cls(
            dimension, tuple(vocab), embeddings,
            matrix(dimension, dimension, 0.08),
            matrix(dimension, dimension, 0.12),
            matrix(dimension, dimension, 0.08),
            matrix(dimension, dimension, 0.08),
            [0.0] * dimension,
            matrix(3, dimension, 0.08), [0.0] * 3,
        )

    def _relation_vector(self, relation_id: str, token_map: dict[str, tuple[str, ...]]) -> tuple[list[float], float]:
        if relation_id not in token_map:
            raise ValueError(f"unknown relation ID: {relation_id}")
        tokens = token_map[relation_id]
        known = [token for token in tokens if token in self.embeddings]
        coverage = len(known) / max(1, len(tokens))
        if not known:
            return [0.0] * self.dimension, coverage
        vector = [sum(self.embeddings[token][i] for token in known) / len(known)
                  for i in range(self.dimension)]
        return vector, coverage

    def _forward_sequence(self, graph: SymbolGraph, relation_ids: tuple[str, ...], context: tuple[str, ...]):
        token_map = _tokens(graph)
        relation_vectors, coverages = [], []
        for relation_id in relation_ids:
            vector, coverage = self._relation_vector(relation_id, token_map)
            relation_vectors.append(vector)
            coverages.append(coverage)
        context_tokens = tuple(f"composition-context:{item}" for item in context)
        context_vector = [0.0] * self.dimension
        known_context = [token for token in context_tokens if token in self.embeddings]
        if known_context:
            context_vector = [sum(self.embeddings[token][i] for token in known_context) / len(known_context)
                              for i in range(self.dimension)]
        states = []
        link_coverages = []
        h = [0.0] * self.dimension
        for step, relation_vector in enumerate(relation_vectors):
            previous = h
            if step == 0:
                link_components = ()
                link_vector = [0.0] * self.dimension
                link_coverage = 1.0
            else:
                link_components = _composition_link_components(
                    graph, relation_ids[step - 1], relation_ids[step],
                )
                link_vector, link_coverage = _weighted_embedding(
                    self.embeddings, link_components, self.dimension,
                )
            pre = [
                a + b + c + d + bias
                for a, b, c, d, bias in zip(
                    _matvec(self.recurrent, previous),
                    _matvec(self.relation_projection, relation_vector),
                    _matvec(self.context_projection, context_vector),
                    _matvec(self.link_projection, link_vector),
                    self.recurrent_bias,
                )
            ]
            h = [_tanh(value) for value in pre]
            states.append((previous, h, relation_vector, link_vector, link_components))
            if step:
                link_coverages.append(link_coverage)
        logits = [self.output_bias[k] + sum(w * x for w, x in zip(self.output_weights[k], h))
                  for k in range(3)]
        probabilities = _softmax(logits)
        relation_coverage = sum(coverages) / len(coverages) if coverages else 0.0
        context_coverage = len(known_context) / len(context_tokens) if context_tokens else 1.0
        link_coverage = sum(link_coverages) / len(link_coverages) if link_coverages else 1.0
        coverage = (relation_coverage + context_coverage + link_coverage) / 3.0
        return probabilities, states, context_vector, coverage, token_map

    def _forward(self, graph: SymbolGraph, example: AdmittedCompositionExample):
        return self._forward_sequence(graph, example.order.relation_ids, example.context)

    def predict_query(self, graph: SymbolGraph, query: NativeCompositionQuery) -> dict:
        """Predict on an unlabelled candidate without a Gold label or M1/M2 receipt."""
        query.validate(graph)
        probabilities, _, _, coverage, _ = self._forward_sequence(
            graph, query.ordered_relation_ids, query.context,
        )
        best = max(range(3), key=lambda index: probabilities[index])
        abstention_reason = (
            "LOW_TYPED_VOCABULARY_COVERAGE" if coverage < self.minimum_coverage
            else "LOW_PREDICTIVE_CONFIDENCE" if probabilities[best] < self.confidence_threshold
            else None
        )
        relation_map = {item.relation_id: item for item in graph.relations}
        symbol_map = {item.symbol_id: item for item in graph.symbols}
        evidence_ids_set = set().union(*(
            set(relation_map[item].evidence_ids) for item in query.ordered_relation_ids
        ))
        for relation_id in query.ordered_relation_ids:
            for _, symbol_id in relation_map[relation_id].roles:
                evidence_ids_set.update(symbol_map[symbol_id].evidence_ids)
        evidence_ids = sorted(evidence_ids_set)
        evidence_map = {item.evidence_id: item for item in graph.evidence}
        unreviewed_evidence_ids = sorted(
            item for item in evidence_ids if not evidence_map[item].reviewed
        )
        operator_trace = []
        for relation_id in query.ordered_relation_ids:
            relation = relation_map[relation_id]
            operator_trace.append({
                "relation_id": relation_id,
                "relation_type": relation.relation_type,
                "role_bindings": [
                    {
                        "role": role,
                        "symbol_id": symbol_id,
                        "symbol_type": symbol_map[symbol_id].symbol_type,
                        "domain": symbol_map[symbol_id].domain,
                        "attributes": [list(pair) for pair in symbol_map[symbol_id].attributes],
                        "context": list(symbol_map[symbol_id].context),
                    }
                    for role, symbol_id in relation.roles
                ],
                "conditions": list(relation.conditions),
                "context": list(relation.context),
                "evidence_ids": list(relation.evidence_ids),
            })
        composition_links = []
        for left_id, right_id in zip(
            query.ordered_relation_ids, query.ordered_relation_ids[1:],
        ):
            left, right = relation_map[left_id], relation_map[right_id]
            left_symbols = {symbol_id: role for role, symbol_id in left.roles}
            right_symbols = {symbol_id: role for role, symbol_id in right.roles}
            for symbol_id in sorted(set(left_symbols) & set(right_symbols)):
                composition_links.append({
                    "from_relation_id": left_id,
                    "from_role": left_symbols[symbol_id],
                    "to_relation_id": right_id,
                    "to_role": right_symbols[symbol_id],
                    "symbol_id": symbol_id,
                    "evidence_ids": sorted(
                        set(left.evidence_ids) | set(right.evidence_ids)
                    ),
                })
        return {
            # Raw argmax and selective decision are distinct: unknown class 2
            # must not be conflated with an abstention/rejection.
            "decision": None if abstention_reason else CLASSES[best],
            "decision_status": "abstained" if abstention_reason else "classified",
            "predicted_class": CLASSES[best],
            "probabilities": {str(label): probabilities[label] for label in CLASSES},
            "coverage": coverage,
            "abstention_reason": abstention_reason,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "order_basis": "explicit_inference_hypothesis",
            "operator_trace": operator_trace,
            "composition_links": composition_links,
            "structural_path_complete": all(
                any(link["from_relation_id"] == left_id
                    and link["to_relation_id"] == right_id
                    for link in composition_links)
                for left_id, right_id in zip(
                    query.ordered_relation_ids, query.ordered_relation_ids[1:],
                )
            ),
            "context": list(query.context),
            "evidence_ids": evidence_ids,
            "evidence_reviewed": not unreviewed_evidence_ids,
            "unreviewed_evidence_ids": unreviewed_evidence_ids,
            "gold_status": "not_gold",
            "interpretation_ceiling": "candidate_compatibility_under_explicit_order_hypothesis",
        }

    def predict(self, graph: SymbolGraph, example: AdmittedCompositionExample) -> dict:
        """Predict a verified example; use predict_query for general inference."""
        example.validate(graph)
        result = self.predict_query(
            graph, NativeCompositionQuery(example.order.relation_ids, example.context),
        )
        result["order_basis"] = "M19_adjudicated_training_or_validation_example"
        result["evidence_ids"] = sorted(set(result["evidence_ids"]) | set(example.order.evidence_ids))
        result["admission_verification_sha256"] = example.receipt.m2_verification_sha256
        return result

    def revise_from_counterexample(
        self, graph: SymbolGraph, example: AdmittedCompositionExample, *,
        responsible_relation_id: str, epochs: int = 5,
        learning_rate: float = 0.01, l2: float = 1e-5,
    ) -> CounterexampleRevision:
        """Target a reviewed counterexample update at one explicitly named hop."""
        example.validate(graph)
        if example.receipt.split != "train":
            raise ValueError("counterexample revision requires a train-split M19/M1/M2 admission")
        if example.label.label not in (0, 1):
            raise ValueError("counterexample revision requires explicit positive or negative Gold")
        if responsible_relation_id not in example.order.relation_ids:
            raise ValueError("responsible relation must identify a hop in the adjudicated composition")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("revision epochs must be positive")
        if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
                or not math.isfinite(learning_rate) or learning_rate <= 0
                or isinstance(l2, bool) or not isinstance(l2, (int, float))
                or not math.isfinite(l2) or l2 < 0):
            raise ValueError("invalid counterexample optimizer configuration")
        before, _, _, _, _ = self._forward(graph, example)
        if max(range(3), key=lambda index: before[index]) == example.label.label:
            raise ValueError("the supplied Gold example does not contradict the model's current top prediction")
        target_step = example.order.relation_ids.index(responsible_relation_id)
        context_tokens = tuple(f"composition-context:{item}" for item in example.context)
        for _ in range(epochs):
            probabilities, states, context_vector, _, token_map = self._forward(graph, example)
            delta = probabilities[:]
            delta[example.label.label] -= 1.0
            dh = _transpose_matvec(self.output_weights, delta)
            for step in range(len(states) - 1, -1, -1):
                previous, state, relation_vector, link_vector, link_components = states[step]
                dz = [dh[index] * (1.0 - state[index] * state[index]) for index in range(self.dimension)]
                if step == target_step:
                    dr = _transpose_matvec(self.relation_projection, dz)
                    dc = _transpose_matvec(self.context_projection, dz)
                    dl = _transpose_matvec(self.link_projection, dz)
                    for i in range(self.dimension):
                        self.recurrent_bias[i] -= learning_rate * dz[i]
                        for j in range(self.dimension):
                            self.recurrent[i][j] -= learning_rate * (dz[i] * previous[j] + l2 * self.recurrent[i][j])
                            self.relation_projection[i][j] -= learning_rate * (dz[i] * relation_vector[j] + l2 * self.relation_projection[i][j])
                            self.context_projection[i][j] -= learning_rate * (dz[i] * context_vector[j] + l2 * self.context_projection[i][j])
                            self.link_projection[i][j] -= learning_rate * (dz[i] * link_vector[j] + l2 * self.link_projection[i][j])
                    for token, weight in link_components:
                        if token in self.embeddings:
                            for j in range(self.dimension):
                                self.embeddings[token][j] -= learning_rate * (
                                    dl[j] * weight + l2 * self.embeddings[token][j]
                                )
                    relation_id = example.order.relation_ids[step]
                    relation_tokens = [token for token in token_map[relation_id] if token in self.embeddings]
                    for token in relation_tokens:
                        for j in range(self.dimension):
                            self.embeddings[token][j] -= learning_rate * (dr[j] / max(1, len(relation_tokens)) + l2 * self.embeddings[token][j])
                    known_context = [token for token in context_tokens if token in self.embeddings]
                    for token in known_context:
                        for j in range(self.dimension):
                            self.embeddings[token][j] -= learning_rate * (dc[j] / max(1, len(known_context)) + l2 * self.embeddings[token][j])
                    break
                dh = _transpose_matvec(self.recurrent, dz)
        self.epochs += epochs
        after, _, _, _, _ = self._forward(graph, example)
        self._assert_finite_parameters()
        record = CounterexampleRevision(
            revision_id=f"{example.label.example_id}:revision:{len(self.revision_history) + 1}",
            example_id=example.label.example_id,
            responsible_relation_id=responsible_relation_id,
            hop_index=target_step, target_label=example.label.label,
            before_probabilities=tuple(before), after_probabilities=tuple(after),
            evidence_ids=tuple(sorted(set(example.label.evidence_ids) | set(example.order.evidence_ids))),
            source_lineage=example.receipt.source_lineage,
            m2_verification_sha256=example.receipt.m2_verification_sha256,
            update_steps=epochs,
        )
        self.revision_history.append(json.loads(json.dumps(asdict(record))))
        return record

    def _assert_finite_parameters(self) -> None:
        vectors = list(self.embeddings.values()) + [self.recurrent_bias, self.output_bias]
        matrices = (self.recurrent, self.relation_projection, self.context_projection,
                    self.link_projection, self.output_weights)
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise ValueError("model update produced a non-finite parameter")
        if any(not math.isfinite(value) for matrix in matrices for row in matrix for value in row):
            raise ValueError("model update produced a non-finite matrix parameter")

    def fit(self, graph: SymbolGraph, examples: Sequence[AdmittedCompositionExample], *,
            epochs: int = 80, learning_rate: float = 0.025, l2: float = 1e-5,
            seed: int = 17) -> list[float]:
        graph.validate()
        if not examples:
            raise ValueError("training examples must not be empty")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be positive")
        if not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(l2) or l2 < 0:
            raise ValueError("invalid optimizer configuration")
        for example in examples:
            example.validate(graph)
            if example.receipt.split != "train":
                raise ValueError("fit accepts train-split M19/M1/M2 admission receipts only")
        if len({item.label.label for item in examples}) < 2:
            raise ValueError("training requires at least two target classes")
        rng = random.Random(seed)
        losses = []
        for _ in range(epochs):
            order = list(range(len(examples)))
            rng.shuffle(order)
            total = 0.0
            for index in order:
                example = examples[index]
                y = example.label.label
                probabilities, states, context_vector, _, token_map = self._forward(graph, example)
                total -= math.log(max(1e-12, probabilities[y]))
                delta = probabilities[:]
                delta[y] -= 1.0
                grad_out = [[delta[k] * states[-1][1][j] for j in range(self.dimension)]
                            for k in range(3)]
                grad_bias = delta[:]
                # Compute hidden gradient before mutating output weights.
                dh = _transpose_matvec(self.output_weights, delta)
                for k in range(3):
                    for j in range(self.dimension):
                        self.output_weights[k][j] -= learning_rate * (
                            grad_out[k][j] + l2 * self.output_weights[k][j])
                    self.output_bias[k] -= learning_rate * grad_bias[k]
                grad_u = [[0.0] * self.dimension for _ in range(self.dimension)]
                grad_v = [[0.0] * self.dimension for _ in range(self.dimension)]
                grad_c = [[0.0] * self.dimension for _ in range(self.dimension)]
                grad_l = [[0.0] * self.dimension for _ in range(self.dimension)]
                grad_b = [0.0] * self.dimension
                grad_embeddings: dict[str, list[float]] = {}
                for step in range(len(states) - 1, -1, -1):
                    previous, state, relation_vector, link_vector, link_components = states[step]
                    dz = [dh[j] * (1.0 - state[j] * state[j]) for j in range(self.dimension)]
                    for i in range(self.dimension):
                        grad_b[i] += dz[i]
                        for j in range(self.dimension):
                            grad_u[i][j] += dz[i] * previous[j]
                            grad_v[i][j] += dz[i] * relation_vector[j]
                            grad_c[i][j] += dz[i] * context_vector[j]
                            grad_l[i][j] += dz[i] * link_vector[j]
                    dr = _transpose_matvec(self.relation_projection, dz)
                    dl = _transpose_matvec(self.link_projection, dz)
                    relation_id = example.order.relation_ids[step]
                    tokens = [t for t in token_map[relation_id] if t in self.embeddings]
                    if tokens:
                        for token in tokens:
                            slot = grad_embeddings.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                slot[j] += dr[j] / len(tokens)
                    for token, weight in link_components:
                        if token in self.embeddings:
                            slot = grad_embeddings.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                slot[j] += dl[j] * weight
                    for token in (f"composition-context:{item}" for item in example.context):
                        if token in self.embeddings:
                            slot = grad_embeddings.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                slot[j] += _transpose_matvec(self.context_projection, dz)[j] / max(1, len(example.context))
                    dh = _transpose_matvec(self.recurrent, dz)
                for matrix, gradient in ((self.recurrent, grad_u),
                                         (self.relation_projection, grad_v),
                                         (self.context_projection, grad_c),
                                         (self.link_projection, grad_l)):
                    for i in range(self.dimension):
                        for j in range(self.dimension):
                            matrix[i][j] -= learning_rate * (
                                gradient[i][j] + l2 * matrix[i][j])
                for i in range(self.dimension):
                    self.recurrent_bias[i] -= learning_rate * grad_b[i]
                for token, gradient in grad_embeddings.items():
                    for j in range(self.dimension):
                        self.embeddings[token][j] -= learning_rate * (
                            gradient[j] + l2 * self.embeddings[token][j])
            losses.append(total / len(examples))
        self.trained_examples += len(examples)
        self.epochs += epochs
        return losses

    def calibrate(self, graph: SymbolGraph, validation: Sequence[AdmittedCompositionExample], *,
                  target_coverage: float = 0.9) -> float:
        if not validation or not 0.0 < target_coverage <= 1.0:
            raise ValueError("validation examples and valid target_coverage are required")
        for example in validation:
            example.validate(graph)
            if example.receipt.split != "validation":
                raise ValueError("calibration requires M2 validation-split admission receipts")
        confidences = sorted(max(self._forward(graph, row)[0]) for row in validation)
        index = min(len(confidences) - 1, max(0, math.floor((1.0 - target_coverage) * len(confidences))))
        self.confidence_threshold = confidences[index]
        return self.confidence_threshold

    def to_dict(self) -> dict:
        return {
            "schema_version": 2, "model_type": MODEL_TYPE, "dimension": self.dimension,
            "vocabulary": list(self.vocabulary), "embeddings": self.embeddings,
            "recurrent": self.recurrent, "relation_projection": self.relation_projection,
            "context_projection": self.context_projection, "link_projection": self.link_projection,
            "recurrent_bias": self.recurrent_bias,
            "output_weights": self.output_weights, "output_bias": self.output_bias,
            "trained_examples": self.trained_examples, "epochs": self.epochs,
            "confidence_threshold": self.confidence_threshold,
            "minimum_coverage": self.minimum_coverage,
            "revision_history": self.revision_history,
        }

    def save(self, path: str | Path) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(target)
        return hashlib.sha256(target.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "NativeRelationalCompositionModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("checkpoint root must be an object")
        if data.get("schema_version") != 2 or data.get("model_type") != MODEL_TYPE:
            raise ValueError("unsupported native relational-composition checkpoint")
        dimension = data.get("dimension")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not 4 <= dimension <= 256:
            raise ValueError("invalid checkpoint dimension")

        def finite_number(value: object) -> bool:
            return (not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(float(value)))

        def vector(name: str, length: int) -> list[float]:
            value = data.get(name)
            if (not isinstance(value, list) or len(value) != length
                    or any(not finite_number(item) for item in value)):
                raise ValueError(f"invalid checkpoint vector: {name}")
            return [float(item) for item in value]

        def matrix(name: str, rows: int, cols: int) -> list[list[float]]:
            value = data.get(name)
            if (not isinstance(value, list) or len(value) != rows
                    or any(not isinstance(row, list) or len(row) != cols for row in value)
                    or any(not finite_number(item) for row in value for item in row)):
                raise ValueError(f"invalid checkpoint matrix: {name}")
            return [[float(item) for item in row] for row in value]

        vocab = data.get("vocabulary")
        embeddings = data.get("embeddings")
        if (not isinstance(vocab, list)
                or any(not isinstance(token, str) or not token.strip() for token in vocab)
                or len(vocab) != len(set(vocab))
                or not isinstance(embeddings, dict)
                or set(vocab) != set(embeddings)):
            raise ValueError("checkpoint vocabulary/embedding mismatch")
        if any(
            not isinstance(values, list) or len(values) != dimension
            or any(not finite_number(value) for value in values)
            for values in embeddings.values()
        ):
            raise ValueError("invalid checkpoint embeddings")

        trained_examples = data.get("trained_examples", 0)
        epochs = data.get("epochs", 0)
        if (isinstance(trained_examples, bool) or not isinstance(trained_examples, int)
                or trained_examples < 0 or isinstance(epochs, bool)
                or not isinstance(epochs, int) or epochs < 0):
            raise ValueError("invalid checkpoint training counters")
        confidence_threshold = data.get("confidence_threshold", 0.55)
        minimum_coverage = data.get("minimum_coverage", 0.8)
        if (not finite_number(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0
                or not finite_number(minimum_coverage) or not 0.0 <= minimum_coverage <= 1.0):
            raise ValueError("invalid checkpoint confidence or coverage threshold")
        revision_history = data.get("revision_history", [])
        if not isinstance(revision_history, list) or any(
            not isinstance(item, dict) for item in revision_history
        ):
            raise ValueError("invalid checkpoint revision history")

        return cls(
            dimension, tuple(vocab),
            {key: [float(value) for value in values] for key, values in embeddings.items()},
            matrix("recurrent", dimension, dimension),
            matrix("relation_projection", dimension, dimension),
            matrix("context_projection", dimension, dimension),
            matrix("link_projection", dimension, dimension),
            vector("recurrent_bias", dimension),
            matrix("output_weights", 3, dimension),
            vector("output_bias", 3),
            trained_examples, epochs, float(confidence_threshold),
            float(minimum_coverage), list(revision_history),
        )



def build_examples_from_verified_admission(
    *, graph: SymbolGraph, labels: Sequence[CompositionLabel],
    admission_path: str | Path, m1_database: str | Path, split: str = "train",
) -> tuple[AdmittedCompositionExample, ...]:
    """Build examples only after live M1 SQLite/M2 byte verification."""
    from prototype.classiang_native_admission import verify_native_gold_admission_jsonl
    from prototype.m2_extraction_dataset import DatasetSplit
    split_map = {"train": DatasetSplit.TRAIN, "validation": DatasetSplit.VALIDATION,
                 "test": DatasetSplit.TEST, "ood_test": DatasetSplit.OOD_TEST}
    if split not in split_map:
        raise ValueError("split must be train, validation, test, or ood_test")
    receipts = verify_native_gold_admission_jsonl(
        graph=graph, labels=labels, admission_path=admission_path,
        m1_database=m1_database, expected_split=split_map[split],
    )
    by_id = {receipt.example_id: receipt for receipt in receipts}
    examples = []
    for label in labels:
        if label.example_id not in by_id:
            raise ValueError(f"verified admission receipt missing for {label.example_id}")
        if label.annotation_schema_version != 2:
            raise ValueError(f"M19 schema-v2 composition order missing for {label.example_id}")
        order = OrderAdjudication(
            relation_ids=label.composition_order,
            evidence_ids=label.composition_order_evidence_ids,
            reviewer_id=label.reviewer_id or "",
            adjudicator_id=label.adjudication_id or "",
            scope=label.scope or "",
        )
        example = AdmittedCompositionExample(label, by_id[label.example_id], order, label.conditions)
        example.validate(graph)
        examples.append(example)
    return tuple(examples)


def project_graph_for_examples(
    graph: SymbolGraph, examples: Sequence[AdmittedCompositionExample],
) -> SymbolGraph:
    """Project only train-admitted relations/symbols/evidence for vocabulary init."""
    from prototype.classiang_native import Symbol
    graph.validate()
    if not examples:
        raise ValueError("training graph projection requires admitted examples")
    relation_map = {item.relation_id: item for item in graph.relations}
    symbol_map = {item.symbol_id: item for item in graph.symbols}
    evidence_map = {item.evidence_id: item for item in graph.evidence}
    selected_relations: set[str] = set()
    selected_symbols: set[str] = set()
    selected_evidence: set[str] = set()
    for example in examples:
        example.validate(graph)
        if example.receipt.split != "train":
            raise ValueError("training projection refuses validation/test/OOD examples")
        selected_relations.update(example.order.relation_ids)
        selected_evidence.update(example.label.evidence_ids)
    for relation_id in selected_relations:
        relation = relation_map[relation_id]
        selected_evidence.update(relation.evidence_ids)
        selected_symbols.update(symbol_id for _, symbol_id in relation.roles)
    for symbol_id in selected_symbols:
        selected_evidence.update(symbol_map[symbol_id].evidence_ids)
    missing = selected_evidence - set(evidence_map)
    if missing:
        raise ValueError(f"training projection references missing evidence: {sorted(missing)}")
    projected = SymbolGraph(
        evidence=tuple(evidence_map[key] for key in sorted(selected_evidence)),
        symbols=tuple(symbol_map[key] for key in sorted(selected_symbols)),
        relations=tuple(relation_map[key] for key in sorted(selected_relations)),
        schema_version=graph.schema_version,
    )
    projected.validate()
    return projected



def _summarize_test_predictions(
    examples: Sequence[AdmittedCompositionExample], predictions: Sequence[dict],
) -> dict:
    """Report locked-test class predictions separately from selective abstentions."""
    if not examples or len(examples) != len(predictions):
        raise ValueError("test examples and predictions must be non-empty and aligned")
    confusion = {
        str(actual): {str(predicted): 0 for predicted in CLASSES}
        for actual in CLASSES
    }
    selective_confusion = {
        str(actual): {str(predicted): 0 for predicted in CLASSES}
        for actual in CLASSES
    }
    abstention_by_gold_class = {str(label): 0 for label in CLASSES}
    selective_correct = 0
    selective_count = 0
    for example, prediction in zip(examples, predictions):
        actual = example.label.label
        predicted = prediction.get("predicted_class")
        if actual not in CLASSES or predicted not in CLASSES:
            raise ValueError("test labels and predicted classes must be known Classiang classes")
        confusion[str(actual)][str(predicted)] += 1
        if prediction.get("abstention_reason") is None:
            if prediction.get("decision_status") != "classified" or prediction.get("decision") != predicted:
                raise ValueError("classified test prediction has inconsistent decision metadata")
            selective_confusion[str(actual)][str(predicted)] += 1
            selective_count += 1
            selective_correct += int(actual == predicted)
        else:
            if prediction.get("decision_status") != "abstained" or prediction.get("decision") is not None:
                raise ValueError("abstained test prediction must not emit a class decision")
            abstention_by_gold_class[str(actual)] += 1
    abstention_count = sum(abstention_by_gold_class.values())
    return {
        "test_confusion_matrix": confusion,
        "test_selective_confusion_matrix": selective_confusion,
        "test_abstention_count": abstention_count,
        "test_abstention_by_gold_class": abstention_by_gold_class,
        "test_decision_coverage": selective_count / len(examples),
        "test_selective_accuracy": (
            selective_correct / selective_count if selective_count else None
        ),
    }


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_native_gold_preflight(
    *, graph_path: str | Path, test_graph_path: str | Path,
    train_labels_path: str | Path, validation_labels_path: str | Path,
    test_labels_path: str | Path,
    train_admission_path: str | Path, validation_admission_path: str | Path,
    test_admission_path: str | Path, m1_database: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    required_use: str = "native_structural_model_training",
    test_task_annotations_path: str | Path | None = None,
) -> dict:
    import subprocess
    import sys

    command = [
        sys.executable, "-m", "prototype.classiang_native_gold_eval", "preflight",
        "--graph", str(graph_path),
        "--test-graph", str(test_graph_path),
        "--train-labels", str(train_labels_path),
        "--validation-labels", str(validation_labels_path),
        "--test-labels", str(test_labels_path),
        "--train-admission", str(train_admission_path),
        "--validation-admission", str(validation_admission_path),
        "--test-admission", str(test_admission_path),
        "--train-rights-receipts", str(train_rights_receipts_path),
        "--validation-rights-receipts", str(validation_rights_receipts_path),
        "--test-rights-receipts", str(test_rights_receipts_path),
        "--required-use", required_use,
        "--m1-database", str(m1_database),
    ]
    if test_task_annotations_path is not None:
        command.extend(["--test-task-annotations", str(test_task_annotations_path)])
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ValueError(f"native Gold preflight rejected the partitions: {detail}")
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("native Gold preflight returned invalid JSON") from exc
    if (report.get("schema_version") != 1
            or report.get("source_family_splits_disjoint") is not True
            or report.get("group_splits_disjoint") is not True
            or report.get("train_validation_test_graphs_disjoint") is not True):
        raise ValueError("native Gold preflight did not attest disjoint partitions")
    if report.get("rights_required_use") != required_use:
        raise ValueError("native Gold preflight did not attest the requested rights purpose")
    if set(report.get("rights_receipt_sha256", {})) != {"train", "validation", "test"}:
        raise ValueError("native Gold preflight omitted split rights receipt digests")
    if set(report.get("rights_admission_sha256", {})) != {"train", "validation", "test"}:
        raise ValueError("native Gold preflight omitted rights-checked admission digests")
    return report


def _run_native_locked_test_evaluator(
    *, test_graph_path: str | Path, test_labels_path: str | Path,
    test_admission_path: str | Path, test_rights_receipts_path: str | Path,
    m1_database: str | Path,
    checkpoint_path: str | Path, preflight: dict, checkpoint_sha256: str,
    test_task_annotations_path: str | Path | None = None,
) -> dict:
    import subprocess
    import sys

    hashes = preflight["artifact_sha256"]
    command = [
        sys.executable, "-m", "prototype.classiang_native_gold_eval", "evaluate",
        "--test-graph", str(test_graph_path),
        "--test-labels", str(test_labels_path),
        "--test-admission", str(test_admission_path),
        "--test-rights-receipts", str(test_rights_receipts_path),
        "--expected-test-rights-receipts-sha256",
        preflight["rights_receipt_sha256"]["test"],
        "--required-use", "native_structural_model_training",
        "--m1-database", str(m1_database),
        "--checkpoint", str(checkpoint_path),
        "--expected-test-graph-sha256", hashes["test_graph"],
        "--expected-test-labels-sha256", hashes["test_labels"],
        "--expected-test-admission-sha256", hashes["test_admission"],
        "--expected-checkpoint-sha256", checkpoint_sha256,
        "--expected-manifest-sha256", preflight["manifest_sha256"],
    ]
    if test_task_annotations_path is not None:
        command.extend([
            "--test-task-annotations", str(test_task_annotations_path),
            "--expected-test-task-annotations-sha256",
            hashes["test_task_annotations"],
        ])
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"isolated native locked-test evaluation failed: {detail}")
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("native locked-test evaluator returned invalid JSON") from exc
    if (report.get("evaluation_split") != "M2_test"
            or report.get("checkpoint_sealed_before_test_load") is not True
            or report.get("model_parameters_updated") is not False
            or report.get("checkpoint_sha256") != checkpoint_sha256
            or report.get("test_graph_sha256") != hashes["test_graph"]):
        raise ValueError("native locked-test evaluator returned an invalid seal report")
    if report.get("test_rights_required_use") != preflight["rights_required_use"]:
        raise ValueError("locked-test evaluator did not attest the same rights purpose")
    if report.get("test_rights_receipts_sha256") != preflight["rights_receipt_sha256"]["test"]:
        raise ValueError("locked-test evaluator did not attest the sealed test rights receipt digest")
    if not report.get("test_rights_receipt_ids"):
        raise ValueError("locked-test evaluator returned no verified test rights receipt IDs")
    return report


def _load_reviewed_task_annotations(path: str | Path):
    """Load explicit task annotations without deriving labels from composition labels."""
    from prototype.classiang_native_foundation import ReviewedTaskAnnotation
    grouped: dict[str, dict[str, ReviewedTaskAnnotation]] = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("annotation record must be an object")
                payload = dict(payload)
                evidence_ids = payload.get("evidence_ids")
                if not isinstance(evidence_ids, list):
                    raise ValueError("evidence_ids must be a JSON array")
                payload["evidence_ids"] = tuple(evidence_ids)
                for field in (
                    "reviewer_ids", "reviewer_invocation_ids",
                    "reviewer_model_ids", "reviewer_model_versions",
                ):
                    value = payload.get(field)
                    if not isinstance(value, list):
                        raise ValueError(f"{field} must be a JSON array")
                    payload[field] = tuple(value)
                annotation = ReviewedTaskAnnotation(**payload)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid reviewed task annotation at {path}:{line_number}: {exc}"
                ) from exc
            task_rows = grouped.setdefault(annotation.task, {})
            if annotation.example_id in task_rows:
                raise ValueError(
                    f"duplicate reviewed task annotation for {annotation.task}/"
                    f"{annotation.example_id}"
                )
            task_rows[annotation.example_id] = annotation
    if not grouped:
        raise ValueError(f"reviewed task annotation file is empty: {path}")
    return grouped


def train_verified_native_model(
    *, graph_path: str | Path, test_graph_path: str | Path,
    train_labels_path: str | Path, validation_labels_path: str | Path,
    test_labels_path: str | Path,
    train_admission_path: str | Path, validation_admission_path: str | Path,
    test_admission_path: str | Path, m1_database: str | Path,
    train_rights_receipts_path: str | Path | None = None,
    validation_rights_receipts_path: str | Path | None = None,
    test_rights_receipts_path: str | Path | None = None,
    checkpoint_path: str | Path, report_path: str | Path,
    dimension: int = 24, epochs: int = 80, learning_rate: float = 0.025,
    seed: int = 17, target_coverage: float = 0.9,
    model_backend: str = "recurrent", max_order: int = 8,
    task_label_spaces: dict[str, list[str]] | None = None,
    train_task_annotations_path: str | Path | None = None,
    validation_task_annotations_path: str | Path | None = None,
    test_task_annotations_path: str | Path | None = None,
) -> dict:
    """Preflight in isolation, train on train/dev only, then evaluate sealed test separately."""
    from prototype.classiang_native_learning import graph_from_json, labels_from_jsonl
    if model_backend not in {"recurrent", "parallel_sparse_hyperedge", "foundation"}:
        raise ValueError("model_backend must be recurrent, parallel_sparse_hyperedge, or foundation")
    task_inputs = (
        task_label_spaces, train_task_annotations_path,
        validation_task_annotations_path, test_task_annotations_path,
    )
    if model_backend == "foundation":
        if any(value is None for value in task_inputs):
            raise ValueError(
                "foundation backend requires task label spaces and independent train/validation task annotation files"
            )
        if not isinstance(task_label_spaces, dict) or not task_label_spaces:
            raise ValueError("foundation backend requires explicit task label spaces")
    elif any(value is not None for value in task_inputs):
        raise ValueError("task annotation inputs are supported only by the foundation backend")

    rights_paths = (
        train_rights_receipts_path,
        validation_rights_receipts_path,
        test_rights_receipts_path,
    )
    if any(value is None for value in rights_paths):
        raise ValueError(
            "native training requires source-specific train, validation, and locked-test rights receipt files"
        )
    rights_preflight = run_training_rights_preflight(
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use="native_structural_model_training",
    )

    preflight = _run_native_gold_preflight(
        graph_path=graph_path, test_graph_path=test_graph_path,
        train_labels_path=train_labels_path,
        validation_labels_path=validation_labels_path, test_labels_path=test_labels_path,
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path, m1_database=m1_database,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use="native_structural_model_training",
        test_task_annotations_path=test_task_annotations_path,
    )
    hashes = preflight["artifact_sha256"]
    if rights_preflight["rights_file_sha256"] != preflight["rights_receipt_sha256"]:
        raise ValueError("rights receipt files changed between isolated rights preflight and native Gold preflight")
    if rights_preflight["admission_file_sha256"] != preflight["rights_admission_sha256"]:
        raise ValueError("M2 admission files changed between isolated rights preflight and native Gold preflight")
    task_annotation_hashes = {}
    if model_backend == "foundation":
        task_annotation_hashes = {
            "train_task_annotations": _sha256_file(train_task_annotations_path),
            "validation_task_annotations": _sha256_file(validation_task_annotations_path),
        }

    # The trainer process deliberately opens only the graph, train labels,
    # validation labels, and the corresponding train/validation admissions.
    # It does not parse, deserialize, or open the locked-test label/admission.
    graph = graph_from_json(graph_path)
    train_labels = labels_from_jsonl(train_labels_path)
    validation_labels = labels_from_jsonl(validation_labels_path)
    for name, path in (
        ("graph", graph_path),
        ("train_labels", train_labels_path),
        ("validation_labels", validation_labels_path),
        ("train_admission", train_admission_path),
        ("validation_admission", validation_admission_path),
        ("train_rights_receipts", train_rights_receipts_path),
        ("validation_rights_receipts", validation_rights_receipts_path),
    ):
        if _sha256_file(path) != hashes[name]:
            raise ValueError(f"{name} changed after native Gold preflight")

    train_examples = build_examples_from_verified_admission(
        graph=graph, labels=train_labels, admission_path=train_admission_path,
        m1_database=m1_database, split="train",
    )
    validation_examples = build_examples_from_verified_admission(
        graph=graph, labels=validation_labels, admission_path=validation_admission_path,
        m1_database=m1_database, split="validation",
    )
    for name, path in (
        ("graph", graph_path),
        ("train_labels", train_labels_path),
        ("validation_labels", validation_labels_path),
        ("train_admission", train_admission_path),
        ("validation_admission", validation_admission_path),
        ("train_rights_receipts", train_rights_receipts_path),
        ("validation_rights_receipts", validation_rights_receipts_path),
    ):
        if _sha256_file(path) != hashes[name]:
            raise ValueError(f"{name} changed while native training examples were being admitted")
    if not train_examples or not validation_examples:
        raise ValueError("train and calibration validation Gold partitions must be non-empty")

    family_sets = {
        "train": {row.label.source_family for row in train_examples},
        "validation": {row.label.source_family for row in validation_examples},
    }
    group_sets = {
        "train": {row.label.group_id for row in train_examples},
        "validation": {row.label.group_id for row in validation_examples},
    }
    if family_sets["train"] & family_sets["validation"]:
        raise ValueError("native Gold source_family leakage across train/validation")
    if group_sets["train"] & group_sets["validation"]:
        raise ValueError("native Gold group_id leakage across train/validation")

    # Only train-admitted relations, evidence, symbols and contexts can shape
    # the vocabulary or parameters. Validation is used only for calibration.
    training_graph = project_graph_for_examples(graph, train_examples)
    train_context_values = sorted({value for row in train_examples for value in row.context})
    foundation_training_report = None
    task_calibration_report = None
    if model_backend == "foundation":
        from prototype.classiang_native_foundation import NativeClassiangFoundationModel
        train_task_targets = _load_reviewed_task_annotations(train_task_annotations_path)
        validation_task_targets = _load_reviewed_task_annotations(validation_task_annotations_path)
        expected_tasks = set(task_label_spaces)
        if set(train_task_targets) != expected_tasks or set(validation_task_targets) != expected_tasks:
            raise ValueError(
                "train and validation task annotation heads must exactly match declared task label spaces"
            )
        if (
            _sha256_file(train_task_annotations_path) != task_annotation_hashes["train_task_annotations"]
            or _sha256_file(validation_task_annotations_path) != task_annotation_hashes["validation_task_annotations"]
        ):
            raise ValueError("task annotation files changed while being read")
        model = NativeClassiangFoundationModel.initialize(
            training_graph,
            task_label_spaces=task_label_spaces,
            dimension=dimension,
            max_order=max_order,
            seed=seed,
            context_values=train_context_values,
        )
        foundation_training_report = model.fit_foundation(
            training_graph, train_examples, train_task_targets,
            epochs=epochs, learning_rate=learning_rate, seed=seed,
        )
        task_calibration_report = model.calibrate_task_heads(
            graph, validation_examples, validation_task_targets,
            target_coverage=target_coverage,
        )
        losses = [
            foundation_training_report["composition_initial_loss"],
            foundation_training_report["composition_final_loss"],
        ]
        calibrated_threshold = None
        calibration_report = {
            "calibration_backend": "foundation_task_heads",
            "task_calibration": task_calibration_report,
        }
    elif model_backend == "recurrent":
        model = NativeRelationalCompositionModel.initialize(
            training_graph, dimension=dimension, seed=seed,
            context_values=train_context_values,
        )
        losses = model.fit(
            training_graph, train_examples, epochs=epochs,
            learning_rate=learning_rate, seed=seed,
        )
        calibrated_threshold = model.calibrate(
            graph, validation_examples, target_coverage=target_coverage,
        )
        calibration_report = {
            "confidence_threshold": calibrated_threshold,
            "target_coverage": target_coverage,
            "calibration_backend": "recurrent_native_operator",
        }
    else:
        from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel
        model = ParallelSparseHyperedgeModel.initialize(
            training_graph, dimension=dimension, max_order=max_order, seed=seed,
            context_values=train_context_values,
        )
        losses = model.fit(
            training_graph, train_examples, epochs=epochs,
            learning_rate=learning_rate, seed=seed,
        )
        calibration_report = model.calibrate(
            graph, validation_examples, target_coverage=target_coverage,
        )
        calibrated_threshold = model.confidence_threshold

    # Seal the checkpoint before the evaluator process is allowed to load the
    # locked-test labels and M2 admission receipts.
    if model_backend == "foundation" and (
        _sha256_file(train_task_annotations_path) != task_annotation_hashes["train_task_annotations"]
        or _sha256_file(validation_task_annotations_path) != task_annotation_hashes["validation_task_annotations"]
    ):
        raise ValueError("task annotation files changed during foundation training")
    for name, path in (
        ("train_rights_receipts", train_rights_receipts_path),
        ("validation_rights_receipts", validation_rights_receipts_path),
        ("test_rights_receipts", test_rights_receipts_path),
    ):
        if _sha256_file(path) != hashes[name]:
            raise ValueError(f"{name} changed during native training")
    checkpoint_sha256 = model.save(checkpoint_path)
    test_report = _run_native_locked_test_evaluator(
        test_graph_path=test_graph_path, test_labels_path=test_labels_path,
        test_admission_path=test_admission_path,
        test_rights_receipts_path=test_rights_receipts_path,
        m1_database=m1_database,
        checkpoint_path=checkpoint_path, preflight=preflight,
        checkpoint_sha256=checkpoint_sha256,
        test_task_annotations_path=test_task_annotations_path,
    )

    report = {
        "schema_version": 2,
        "model_type": model.to_dict()["model_type"],
        "model_backend": model_backend,
        "max_order": max_order if model_backend in {"parallel_sparse_hyperedge", "foundation"} else None,
        "foundation_training_report": foundation_training_report,
        "task_calibration_report": task_calibration_report,
        "task_annotation_sha256": task_annotation_hashes,
        "rights_required_use": preflight["rights_required_use"],
        "rights_receipt_sha256": preflight["rights_receipt_sha256"],
        "rights_receipt_ids": preflight["rights_receipt_ids"],
        "seed": seed,
        "dimension": dimension,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "train_examples": len(train_examples),
        "calibration_examples": len(validation_examples),
        "test_examples": test_report["test_examples"],
        "train_source_families": sorted(family_sets["train"]),
        "calibration_source_families": sorted(family_sets["validation"]),
        "test_source_families": test_report["test_source_families"],
        "source_family_splits_disjoint": preflight["source_family_splits_disjoint"],
        "group_splits_disjoint": preflight["group_splits_disjoint"],
        "train_group_count": len(group_sets["train"]),
        "calibration_group_count": len(group_sets["validation"]),
        "test_group_count": test_report["test_group_count"],
        "training_graph_relation_count": len(training_graph.relations),
        "full_graph_relation_count": len(graph.relations),
        "training_vocabulary_size": len(model.vocabulary),
        "vocabulary_initialization": "train-only graph projection; calibration/test-only fields remain OOV",
        "train_gold_classes": sorted({row.label.label for row in train_examples}),
        "calibration_gold_classes": sorted({row.label.label for row in validation_examples}),
        "test_gold_classes": test_report["test_gold_classes"],
        "initial_train_loss": losses[0],
        "final_train_loss": losses[-1],
        "calibrated_confidence_threshold": calibrated_threshold,
        "target_calibration_coverage": target_coverage,
        "calibration_report": calibration_report,
        "task_evaluation": test_report.get("task_evaluation", {}),
        "evaluation_split": "M2_test",
        "test_evaluator_process": "prototype.classiang_native_gold_eval evaluate",
        "locked_test_loaded_by_training_process": False,
        "locked_test_graph_loaded_by_training_process": False,
        "train_validation_test_graphs_disjoint": preflight["train_validation_test_graphs_disjoint"],
        "locked_test_checkpoint_sealed_before_evaluation": test_report["checkpoint_sealed_before_test_load"],
        "locked_test_evaluation_read_only": test_report["model_parameters_updated"] is False,
        "checkpoint_sha256": checkpoint_sha256,
        **{key: value for key, value in test_report.items()
           if key.startswith("test_") and key not in {
               "test_examples", "test_source_families", "test_group_count", "test_gold_classes",
           }},
        "graph_sha256": hashes["graph"],
        "test_graph_sha256": hashes["test_graph"],
        "train_labels_sha256": hashes["train_labels"],
        "validation_labels_sha256": hashes["validation_labels"],
        "test_labels_sha256": hashes["test_labels"],
        "train_admission_sha256": hashes["train_admission"],
        "validation_admission_sha256": hashes["validation_admission"],
        "test_admission_sha256": hashes["test_admission"],
        "preflight": {
            "process": "prototype.classiang_native_gold_eval preflight",
            "example_count_by_split": preflight["example_count_by_split"],
            "source_family_count_by_split": preflight["source_family_count_by_split"],
            "group_count_by_split": preflight["group_count_by_split"],
            "split_disjoint": True,
        },
        "m1_database_name": Path(m1_database).name,
        "limitations": [
            "locked-test labels and admissions are loaded only by the post-seal evaluator process",
            "the preflight process independently verifies all M19/M1/M2 partitions before training",
            "locked-test graph, labels and admissions are opened only by the isolated preflight/evaluator processes",
            "validation fields are excluded from vocabulary initialization and parameter fitting",
            "separate cross-family, compositional-OOD, reversal and counterfactual evaluations remain required",
            "this does not establish a trained natural-language foundation model",
        ],
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description="Train the native Classiang operator core from M19/M1/M2-admitted Gold."
    )
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--test-graph", required=True, type=Path,
                        help="locked-test-only graph; opened only in preflight/evaluator subprocesses")
    parser.add_argument("--train-labels", required=True, type=Path)
    parser.add_argument("--validation-labels", required=True, type=Path,
                        help="M2 validation labels used only for confidence calibration")
    parser.add_argument("--test-labels", required=True, type=Path,
                        help="M2 locked test labels used only for final evaluation")
    parser.add_argument("--train-admission", required=True, type=Path)
    parser.add_argument("--validation-admission", required=True, type=Path)
    parser.add_argument("--test-admission", required=True, type=Path)
    parser.add_argument("--train-rights-receipts", required=True, type=Path)
    parser.add_argument("--validation-rights-receipts", required=True, type=Path)
    parser.add_argument("--test-rights-receipts", required=True, type=Path)
    parser.add_argument("--m1-database", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/classiang-native-operator.json"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/classiang-native-operator-report.json"))
    parser.add_argument("--dimension", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--target-coverage", type=float, default=0.9)
    parser.add_argument("--model-backend", choices=("recurrent", "parallel_sparse_hyperedge", "foundation"), default="recurrent")
    parser.add_argument("--max-order", type=int, default=8)
    parser.add_argument("--task-label-spaces-json", help="JSON object mapping task names to label arrays")
    parser.add_argument("--train-task-annotations", type=Path)
    parser.add_argument("--validation-task-annotations", type=Path)
    parser.add_argument("--test-task-annotations", type=Path)
    args = parser.parse_args(argv)
    report = train_verified_native_model(
        graph_path=args.graph, test_graph_path=args.test_graph,
        train_labels_path=args.train_labels,
        validation_labels_path=args.validation_labels, test_labels_path=args.test_labels,
        train_admission_path=args.train_admission,
        validation_admission_path=args.validation_admission,
        test_admission_path=args.test_admission,
        train_rights_receipts_path=args.train_rights_receipts,
        validation_rights_receipts_path=args.validation_rights_receipts,
        test_rights_receipts_path=args.test_rights_receipts,
        m1_database=args.m1_database, checkpoint_path=args.checkpoint,
        report_path=args.report, dimension=args.dimension, epochs=args.epochs,
        learning_rate=args.learning_rate, seed=args.seed,
        target_coverage=args.target_coverage, model_backend=args.model_backend,
        max_order=args.max_order,
        task_label_spaces=(
            json.loads(args.task_label_spaces_json)
            if args.task_label_spaces_json else None
        ),
        train_task_annotations_path=args.train_task_annotations,
        validation_task_annotations_path=args.validation_task_annotations,
        test_task_annotations_path=args.test_task_annotations,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
