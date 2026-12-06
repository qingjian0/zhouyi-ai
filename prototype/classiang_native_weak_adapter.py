"""Isolated weak-supervision bridge into the shared native Classiang workspace.

The legacy sparse-hyperedge feature contract is preserved exactly. No legacy
weights are copied into the Gold encoder: a trainable projection maps the
legacy feature vector into the frozen shared language workspace, followed by
a separate weak-only classification head. Weak labels never become Gold.
"""
from __future__ import annotations

import math
import random
from typing import Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_language import NativeClassiangLanguageModel
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_native_parallel import (
    ParallelSparseHyperedgeModel,
    WeakCompositionExample,
)

WEAK_BRIDGE_MODEL_TYPE = "zhouyi-classiang-weak-shared-workspace-bridge-v1"


def _feature_count(model: ParallelSparseHyperedgeModel) -> int:
    return (
        model.max_order
        + model.max_order * (model.max_order - 1) // 2
        + 1
    ) * model.dimension


class NativeClassiangWeakBridge(nn.Module):
    """Map exact legacy weak features into the frozen shared Classiang space.

    Only the feature projection and weak classifier are trainable. The
    language model, its shared workspaces, and its Gold classifier stay frozen.
    This is deliberate isolation, not joint Gold/weak optimization.
    """

    model_type = WEAK_BRIDGE_MODEL_TYPE

    def __init__(
        self,
        language_model: NativeClassiangLanguageModel,
        *,
        feature_count: int,
    ) -> None:
        super().__init__()
        if not isinstance(language_model, NativeClassiangLanguageModel):
            raise TypeError("language_model must be NativeClassiangLanguageModel")
        if isinstance(feature_count, bool) or not isinstance(feature_count, int) or feature_count < 1:
            raise ValueError("feature_count must be a positive integer")
        self.language_model = language_model
        self.feature_count = feature_count
        width = language_model.config.d_model
        self.feature_projection = nn.Linear(feature_count, width)
        self.weak_classifier = nn.Linear(width, 3)
        self.language_model.requires_grad_(False)
        self.language_model.eval()
        self.training_provenance: dict | None = None
        self.weak_trained_examples = 0

    def train(self, mode: bool = True):
        super().train(mode)
        self.language_model.eval()
        return self

    def forward(self, legacy_features: Tensor) -> dict[str, Tensor]:
        if legacy_features.ndim != 2 or legacy_features.shape[1] != self.feature_count:
            raise ValueError("legacy_features must have shape [batch, feature_count]")
        if legacy_features.shape[0] < 1:
            raise ValueError("legacy_features batch must not be empty")
        structure_input = self.feature_projection(legacy_features)
        shared = self.language_model.encode_structure_vectors(structure_input)
        shared_vectors = shared["shared_vectors"]
        return {
            "logits": self.weak_classifier(shared_vectors),
            "shared_vectors": shared_vectors,
            "structure_input": structure_input,
        }


def _validated_weak_batch(
    graph: SymbolGraph,
    weak_model: ParallelSparseHyperedgeModel,
    examples: Sequence[WeakCompositionExample],
) -> tuple[list[list[float]], list[int], list[float], dict]:
    if not isinstance(weak_model, ParallelSparseHyperedgeModel):
        raise TypeError("weak_model must be ParallelSparseHyperedgeModel")
    if weak_model.weak_trained_examples < 1 or not weak_model.weak_training_provenance:
        raise ValueError("legacy weak model must have a provenance-bound weak training run")
    if weak_model.trained_examples or weak_model.revision_history:
        raise ValueError("weak bridge refuses a Gold-trained or revised legacy model")
    graph.validate(require_reviewed=False)
    if any(row.reviewed for row in graph.evidence):
        raise ValueError("weak bridge accepts unreviewed evidence only")
    if not examples:
        raise ValueError("weak bridge batch must not be empty")

    if any(not isinstance(example, WeakCompositionExample) for example in examples):
        raise TypeError("weak bridge accepts WeakCompositionExample only")
    if any(example.training_permitted is not True for example in examples):
        raise ValueError("weak bridge requires explicit training permission for every example")

    ids: set[str] = set()
    licenses = {row.license_id for row in examples}
    if len(licenses) != 1:
        raise ValueError("weak bridge batch must use one isolated license cohort")
    known_manifests = {
        (row["corpus_manifest_sha256"], row["license_id"])
        for row in weak_model.weak_training_provenance
    }
    features: list[list[float]] = []
    labels: list[int] = []
    weights: list[float] = []
    manifests: set[str] = set()
    for example in examples:
        example.validate(graph, max_order=weak_model.max_order)
        if example.example_id in ids:
            raise ValueError("weak bridge example IDs must be unique")
        ids.add(example.example_id)
        if (example.corpus_manifest_sha256, example.license_id) not in known_manifests:
            raise ValueError("weak example manifest/license is absent from legacy model provenance")
        vector, _projected, _slots, _coverage, _tokens = weak_model._forward_features(
            graph, example.relation_ids, example.context,
        )
        features.append(vector)
        labels.append(example.label)
        weights.append(float(example.confidence))
        manifests.add(example.corpus_manifest_sha256)
    if len(set(labels)) < 2:
        raise ValueError("weak bridge training requires at least two target classes")
    provenance = {
        "model_type": WEAK_BRIDGE_MODEL_TYPE,
        "annotation_status": "weak_only",
        "gold_status": "not_gold",
        "license_id": next(iter(licenses)),
        "corpus_manifest_sha256s": sorted(manifests),
        "example_ids": sorted(ids),
        "source_repositories": sorted({row.source_repository for row in examples}),
        "source_revisions": sorted({row.source_revision for row in examples}),
        "training_permitted": all(row.training_permitted is True for row in examples),
        "attribution_required": any(row.attribution_required for row in examples),
        "share_alike_required": any(row.share_alike_required for row in examples),
    }
    return features, labels, weights, provenance


def fit_native_classiang_weak_bridge(
    adapter: NativeClassiangWeakBridge,
    graph: SymbolGraph,
    weak_model: ParallelSparseHyperedgeModel,
    examples: Sequence[WeakCompositionExample],
    *,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    seed: int = 17,
) -> list[float]:
    """Fit only the bridge projection/head with confidence-weighted weak labels."""
    if not isinstance(adapter, NativeClassiangWeakBridge):
        raise TypeError("adapter must be NativeClassiangWeakBridge")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive")
    features, labels, weights, provenance = _validated_weak_batch(
        graph, weak_model, examples,
    )
    if len(features[0]) != adapter.feature_count:
        raise ValueError("legacy weak feature width does not match bridge projection")
    device = next(adapter.feature_projection.parameters()).device
    feature_tensor = torch.tensor(features, dtype=torch.float32, device=device)
    label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        [*adapter.feature_projection.parameters(), *adapter.weak_classifier.parameters()],
        lr=float(learning_rate),
    )
    rng = random.Random(seed)
    losses: list[float] = []
    was_training = adapter.training
    adapter.train(True)
    try:
        for _epoch in range(epochs):
            indices = list(range(len(examples)))
            rng.shuffle(indices)
            total = 0.0
            for index in indices:
                optimizer.zero_grad(set_to_none=True)
                output = adapter(feature_tensor[index:index + 1])
                per_example = F.cross_entropy(
                    output["logits"], label_tensor[index:index + 1], reduction="none",
                )
                loss = (per_example * weight_tensor[index:index + 1]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("weak bridge loss became non-finite")
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu())
            losses.append(total / len(examples))
        adapter.weak_trained_examples += len(examples)
        adapter.training_provenance = provenance
    finally:
        adapter.train(was_training)
    return losses


@torch.no_grad()
def predict_native_classiang_weak_query(
    adapter: NativeClassiangWeakBridge,
    graph: SymbolGraph,
    weak_model: ParallelSparseHyperedgeModel,
    query: NativeCompositionQuery,
) -> dict:
    """Score an unlabelled query while preserving explicit non-Gold semantics."""
    if not isinstance(adapter, NativeClassiangWeakBridge):
        raise TypeError("adapter must be NativeClassiangWeakBridge")
    if not isinstance(weak_model, ParallelSparseHyperedgeModel):
        raise TypeError("weak_model must be ParallelSparseHyperedgeModel")
    query.validate(graph)
    if adapter.weak_trained_examples < 1 or adapter.training_provenance is None:
        raise ValueError("weak bridge must be trained before inference")
    if adapter.training_provenance.get("gold_status") != "not_gold":
        raise ValueError("weak bridge provenance has an invalid Gold status")
    features, _projected, _slots, coverage, _tokens = weak_model._forward_features(
        graph, query.ordered_relation_ids, query.context,
    )
    device = next(adapter.feature_projection.parameters()).device
    was_training = adapter.training
    adapter.eval()
    try:
        output = adapter(torch.tensor([features], dtype=torch.float32, device=device))
        probabilities = torch.softmax(output["logits"], dim=-1)[0]
        predicted = int(torch.argmax(probabilities).item())
        return {
            "decision": predicted,
            "probabilities": {str(i): float(probabilities[i].cpu()) for i in range(3)},
            "confidence": float(probabilities[predicted].cpu()),
            "legacy_vocabulary_coverage": coverage,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "gold_status": "not_gold",
            "annotation_status": "weak_only",
            "model_type": WEAK_BRIDGE_MODEL_TYPE,
            "training_provenance": dict(adapter.training_provenance),
        }
    finally:
        adapter.train(was_training)
