"""Trainable native relational-composition core (research prototype).

The model operates on typed SymbolGraph relations, not token sequences. Each
relation is encoded from its predicate, ordered role slots, typed symbols,
attributes, conditions and context. A recurrent composition operator consumes
an explicitly adjudicated relation sequence. M19/M1/M2 admission receipts are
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

MODEL_TYPE = "zhouyi-classiang-native-relational-composition-v1"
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
            ))
            values.extend(f"symbol-context:{item}" for item in symbol.context)
            for key, value in symbol.attributes:
                values.extend((f"attribute-key:{key}", f"attribute-value:{key}={value}"))
        result[relation.relation_id] = tuple(values)
    return result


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
        if self.label.label_basis != "human_reviewed_pair" or not self.label.reviewed:
            raise ValueError("native operator training only accepts adjudicated Gold")
        if not isinstance(self.receipt, NativeGoldAdmissionReceipt):
            raise ValueError("a typed M19/M1/M2 NativeGoldAdmissionReceipt is required")
        if self.receipt.example_id != self.label.example_id:
            raise ValueError("admission receipt example_id mismatch")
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
        graph.validate()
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
                       | {f"composition-context:{item}" for item in context_values})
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
        h = [0.0] * self.dimension
        states = []
        for relation_vector in relation_vectors:
            previous = h
            pre = [
                a + b + c + bias
                for a, b, c, bias in zip(
                    _matvec(self.recurrent, previous),
                    _matvec(self.relation_projection, relation_vector),
                    _matvec(self.context_projection, context_vector),
                    self.recurrent_bias,
                )
            ]
            h = [_tanh(value) for value in pre]
            states.append((previous, h, relation_vector))
        logits = [self.output_bias[k] + sum(w * x for w, x in zip(self.output_weights[k], h))
                  for k in range(3)]
        probabilities = _softmax(logits)
        relation_coverage = sum(coverages) / len(coverages) if coverages else 0.0
        context_coverage = len(known_context) / len(context_tokens) if context_tokens else 1.0
        coverage = (relation_coverage + context_coverage) / 2.0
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
        evidence_ids = sorted(set().union(*(
            set(relation_map[item].evidence_ids) for item in query.ordered_relation_ids
        )))
        return {
            "decision": 2 if abstention_reason else CLASSES[best],
            "predicted_class": CLASSES[best],
            "probabilities": {str(label): probabilities[label] for label in CLASSES},
            "coverage": coverage,
            "abstention_reason": abstention_reason,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "order_basis": "explicit_inference_hypothesis",
            "context": list(query.context),
            "evidence_ids": evidence_ids,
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
                previous, state, relation_vector = states[step]
                dz = [dh[index] * (1.0 - state[index] * state[index]) for index in range(self.dimension)]
                if step == target_step:
                    dr = _transpose_matvec(self.relation_projection, dz)
                    dc = _transpose_matvec(self.context_projection, dz)
                    for i in range(self.dimension):
                        self.recurrent_bias[i] -= learning_rate * dz[i]
                        for j in range(self.dimension):
                            self.recurrent[i][j] -= learning_rate * (dz[i] * previous[j] + l2 * self.recurrent[i][j])
                            self.relation_projection[i][j] -= learning_rate * (dz[i] * relation_vector[j] + l2 * self.relation_projection[i][j])
                            self.context_projection[i][j] -= learning_rate * (dz[i] * context_vector[j] + l2 * self.context_projection[i][j])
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
        self.revision_history.append(asdict(record))
        return record

    def _assert_finite_parameters(self) -> None:
        vectors = list(self.embeddings.values()) + [self.recurrent_bias, self.output_bias]
        matrices = (self.recurrent, self.relation_projection, self.context_projection, self.output_weights)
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
                grad_b = [0.0] * self.dimension
                grad_embeddings: dict[str, list[float]] = {}
                for step in range(len(states) - 1, -1, -1):
                    previous, state, relation_vector = states[step]
                    dz = [dh[j] * (1.0 - state[j] * state[j]) for j in range(self.dimension)]
                    for i in range(self.dimension):
                        grad_b[i] += dz[i]
                        for j in range(self.dimension):
                            grad_u[i][j] += dz[i] * previous[j]
                            grad_v[i][j] += dz[i] * relation_vector[j]
                            grad_c[i][j] += dz[i] * context_vector[j]
                    dr = _transpose_matvec(self.relation_projection, dz)
                    relation_id = example.order.relation_ids[step]
                    tokens = [t for t in token_map[relation_id] if t in self.embeddings]
                    if tokens:
                        for token in tokens:
                            slot = grad_embeddings.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                slot[j] += dr[j] / len(tokens)
                    for token in (f"composition-context:{item}" for item in example.context):
                        if token in self.embeddings:
                            slot = grad_embeddings.setdefault(token, [0.0] * self.dimension)
                            for j in range(self.dimension):
                                slot[j] += _transpose_matvec(self.context_projection, dz)[j] / max(1, len(example.context))
                    dh = _transpose_matvec(self.recurrent, dz)
                for matrix, gradient in ((self.recurrent, grad_u),
                                         (self.relation_projection, grad_v),
                                         (self.context_projection, grad_c)):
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
            "schema_version": 1, "model_type": MODEL_TYPE, "dimension": self.dimension,
            "vocabulary": list(self.vocabulary), "embeddings": self.embeddings,
            "recurrent": self.recurrent, "relation_projection": self.relation_projection,
            "context_projection": self.context_projection, "recurrent_bias": self.recurrent_bias,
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
        if data.get("schema_version") != 1 or data.get("model_type") != MODEL_TYPE:
            raise ValueError("unsupported native relational-composition checkpoint")
        dimension = data.get("dimension")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or not 4 <= dimension <= 256:
            raise ValueError("invalid checkpoint dimension")
        def matrix(name, rows, cols):
            value = data.get(name)
            if not isinstance(value, list) or len(value) != rows or any(
                not isinstance(row, list) or len(row) != cols for row in value
            ):
                raise ValueError(f"invalid checkpoint matrix: {name}")
            if any(not math.isfinite(float(x)) for row in value for x in row):
                raise ValueError(f"non-finite checkpoint matrix: {name}")
            return [[float(x) for x in row] for row in value]
        vocab = data.get("vocabulary")
        embeddings = data.get("embeddings")
        if not isinstance(vocab, list) or not isinstance(embeddings, dict) or set(vocab) != set(embeddings):
            raise ValueError("checkpoint vocabulary/embedding mismatch")
        if any(not isinstance(v, list) or len(v) != dimension or
               any(not math.isfinite(float(x)) for x in v) for v in embeddings.values()):
            raise ValueError("invalid checkpoint embeddings")
        return cls(
            dimension, tuple(vocab), {k: [float(x) for x in v] for k, v in embeddings.items()},
            matrix("recurrent", dimension, dimension),
            matrix("relation_projection", dimension, dimension),
            matrix("context_projection", dimension, dimension),
            [float(x) for x in data["recurrent_bias"]],
            matrix("output_weights", 3, dimension),
            [float(x) for x in data["output_bias"]],
            int(data.get("trained_examples", 0)), int(data.get("epochs", 0)),
            float(data.get("confidence_threshold", 0.55)),
            float(data.get("minimum_coverage", 0.8)),
            list(data.get("revision_history", [])),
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
