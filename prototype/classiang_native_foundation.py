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
)
from prototype.classiang_native_parallel import (
    MODEL_TYPE as PARALLEL_MODEL_TYPE,
    ParallelSparseHyperedgeModel,
)

MODEL_TYPE = "zhouyi-classiang-native-foundation-v1"
ARCHITECTURE = "role-aware-independent-slots+sparse-pairs+factorized-hyperedge+multi-task-heads"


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


@dataclass(frozen=True)
class ReviewedTaskAnnotation:
    """Independent human-reviewed task label bound to admitted evidence."""

    example_id: str
    task: str
    label: str
    source_family: str
    group_id: str
    evidence_ids: tuple[str, ...]
    reviewer_id: str
    adjudication_id: str
    scope: str
    label_basis: str = "human_reviewed_task"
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
        if (
            not all(isinstance(value, str) for value in (
                self.example_id, self.task, self.label, self.source_family,
                self.group_id, self.reviewer_id, self.adjudication_id,
                self.scope, self.label_basis,
            ))
            or not self.reviewed
            or self.label_basis != "human_reviewed_task"
            or not self.reviewer_id.strip()
            or not self.adjudication_id.strip()
            or not self.scope.strip()
        ):
            raise ValueError("task annotation requires independent human review and adjudication")


@dataclass
class NativeClassiangFoundationModel(ParallelSparseHyperedgeModel):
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
        core = ParallelSparseHyperedgeModel.initialize(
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
        """Fit the shared composition trunk, then task-specific readout heads.

        All records must carry train-split M19/M1/M2 receipts. Task labels are
        explicit inputs; this method never synthesizes semantic annotations.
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
            composition_losses = super().fit(
                graph, examples, epochs=epochs, learning_rate=learning_rate,
                l2=l2, seed=seed,
            )
            task_reports = self._fit_task_heads(
                graph, examples, normalized, epochs=epochs,
                learning_rate=learning_rate, l2=l2, seed=seed + 1,
            )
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
                "composition_initial_loss": composition_losses[0],
                "composition_final_loss": composition_losses[-1],
                "task_reports": task_reports,
                "training_split": "train",
                "task_targets_are_explicit": True,
                "task_annotation_provenance": [
                    {
                        "task": task,
                        "example_id": annotation.example_id,
                        "label": annotation.label,
                        "source_family": annotation.source_family,
                        "group_id": annotation.group_id,
                        "evidence_ids": list(annotation.evidence_ids),
                        "reviewer_id": annotation.reviewer_id,
                        "adjudication_id": annotation.adjudication_id,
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
                    "adjudication_id": annotation.adjudication_id,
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
        core_payload["model_type"] = PARALLEL_MODEL_TYPE
        with tempfile.TemporaryDirectory(prefix="classiang-foundation-load-") as temp:
            core_path = Path(temp) / "core.json"
            core_path.write_text(
                json.dumps(core_payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            core = ParallelSparseHyperedgeModel.load(core_path)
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
