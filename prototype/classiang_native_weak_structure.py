"""Train the native differentiable Classiang structure encoder from weak evidence.

This lane is intentionally separate from VerifiedJointTextBatch and Gold
admission. By default it updates the native Torch structure encoder and a
weak-only readout while the byte-language workspace remains frozen. Updating
the language workspace is a separate mode requiring its own explicit purpose
in the exact same source snapshot.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import random
from pathlib import Path
from typing import Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_foundation import NativeStructureEncoder
from prototype.classiang_native_joint import TorchNativeStructureEncoder
from prototype.classiang_native_language import (
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
    native_language_model_sha256,
)
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_source_rights import NATIVE_GRAPH_TRAINING
from prototype.classiang_native_parallel import WeakCompositionExample

STRUCTURE_TRAINING_USE = NATIVE_GRAPH_TRAINING
LANGUAGE_TRAINING_USE = "native_language_model_training"
WEAK_STRUCTURE_MODEL_TYPE = "zhouyi-classiang-native-weak-structure-pretrainer-v1"


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _module_state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class NativeWeakStructureBatch:
    """Immutable source-scoped train or validation batch.

    A batch binds all examples to one exact corpus manifest, license cohort,
    repository revision, and source-use decision. Locked-test is not a valid
    split for this weak lane.
    """

    examples: tuple[WeakCompositionExample, ...]
    split: str
    corpus_manifest_sha256: str
    source_repository: str
    source_revision: str
    license_id: str
    allowed_uses: tuple[str, ...]
    structure_authorization_ref: str
    language_authorization_ref: str | None
    attribution_required: bool
    share_alike_required: bool

    def validate(self, graph: SymbolGraph) -> None:
        graph.validate(require_reviewed=False)
        if self.split not in ("train", "validation"):
            raise ValueError("weak structure batches accept train or validation split only")
        if not isinstance(self.examples, tuple) or not self.examples:
            raise ValueError("weak structure batch examples must be a non-empty tuple")
        if not _is_sha256(self.corpus_manifest_sha256):
            raise ValueError("weak structure batch requires a lowercase manifest SHA-256")
        for name in ("source_repository", "source_revision", "license_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"weak structure batch {name} must be non-empty")
        if not isinstance(self.allowed_uses, tuple) or len(set(self.allowed_uses)) != len(self.allowed_uses):
            raise ValueError("allowed_uses must be a unique tuple")
        if any(not isinstance(value, str) or not value.strip() for value in self.allowed_uses):
            raise ValueError("allowed_uses must contain non-empty strings")
        if STRUCTURE_TRAINING_USE not in self.allowed_uses:
            raise ValueError("weak structural fitting requires classiang_native_graph_training permission")
        if not isinstance(self.structure_authorization_ref, str) or not self.structure_authorization_ref.strip():
            raise ValueError("weak structural fitting requires a distinct source-use authorization reference")
        if LANGUAGE_TRAINING_USE in self.allowed_uses:
            if (not isinstance(self.language_authorization_ref, str)
                    or not self.language_authorization_ref.strip()
                    or self.language_authorization_ref == self.structure_authorization_ref):
                raise ValueError("native language-model updates require a separate authorization reference")
        elif self.language_authorization_ref is not None:
            raise ValueError("language authorization reference supplied without native language-model use")
        if type(self.attribution_required) is not bool or type(self.share_alike_required) is not bool:
            raise ValueError("license obligations must be explicit booleans")
        if self.license_id in {"CC BY-SA 4.0", "CC-BY-SA-4.0"} and not (
            self.attribution_required and self.share_alike_required
        ):
            raise ValueError("CC BY-SA weak batches must preserve attribution and share-alike obligations")

        example_ids: set[str] = set()
        group_ids: set[str] = set()
        for example in self.examples:
            if not isinstance(example, WeakCompositionExample):
                raise TypeError("native weak structure batches require WeakCompositionExample values")
            example.validate(graph, max_order=max(2, len(example.relation_ids)))
            if example.training_permitted is not True:
                raise ValueError("every weak example must have explicit training permission")
            if example.example_id in example_ids:
                raise ValueError("weak example IDs must be unique within a batch")
            if example.group_id in group_ids:
                raise ValueError("weak group IDs must be unique within a batch")
            example_ids.add(example.example_id)
            group_ids.add(example.group_id)
            selected_evidence = set(example.evidence_ids)
            relation_map = {row.relation_id: row for row in graph.relations}
            symbol_map = {row.symbol_id: row for row in graph.symbols}
            bound_evidence: set[str] = set()
            for relation_id in example.relation_ids:
                relation = relation_map[relation_id]
                bound_evidence.update(relation.evidence_ids)
                for _role, symbol_id in relation.roles:
                    bound_evidence.update(symbol_map[symbol_id].evidence_ids)
            if bound_evidence != selected_evidence:
                raise ValueError("weak example evidence must exactly bind its queried relation and symbol provenance")
            bindings = (
                ("corpus_manifest_sha256", self.corpus_manifest_sha256),
                ("source_repository", self.source_repository),
                ("source_revision", self.source_revision),
                ("license_id", self.license_id),
                ("attribution_required", self.attribution_required),
                ("share_alike_required", self.share_alike_required),
            )
            for field, expected in bindings:
                if getattr(example, field) != expected:
                    raise ValueError(f"weak example {field} does not match the batch source snapshot")


class NativeClassiangWeakStructurePretrainer(nn.Module):
    """Update the native structure encoder through the shared Classiang workspace.

    Default mode freezes every byte-language-model parameter but still routes
    structural vectors through its existing Classiang slots. Gradients therefore
    update the native relation/role embeddings, positional factors, all-pairs
    and n-way feature path, plus the weak readout. Optional language-workspace
    updates require the separate native_language_model_training purpose.
    """

    model_type = WEAK_STRUCTURE_MODEL_TYPE

    def __init__(
        self,
        language_model: NativeClassiangLanguageModel,
        structure_model: TorchNativeStructureEncoder,
    ) -> None:
        super().__init__()
        if not isinstance(language_model, NativeClassiangLanguageModel):
            raise TypeError("language_model must be NativeClassiangLanguageModel")
        if not isinstance(structure_model, TorchNativeStructureEncoder):
            raise TypeError("structure_model must be TorchNativeStructureEncoder")
        if language_model.config.d_model != structure_model.alignment_projection.out_features:
            raise ValueError("language and native structure dimensions must match")
        self.language_model = language_model
        self.structure_model = structure_model
        self.weak_classifier = nn.Linear(language_model.config.d_model, 3)
        self._initial_structure_state = {
            name: value.detach().cpu().clone()
            for name, value in self.structure_model.state_dict().items()
        }
        self.language_workspace_trainable = False
        self.weak_trained_examples = 0
        self.training_provenance: dict | None = None
        self.language_model_sha256_before: str | None = None
        self.language_model_sha256_after: str | None = None
        self.set_language_workspace_trainable(False)

    def save_checkpoint(self, path: str | Path) -> str:
        """Persist a weak-only checkpoint with the exact source and rights lineage."""
        if self.weak_trained_examples < 1 or self.training_provenance is None:
            raise ValueError("cannot save an untrained native weak structure model")
        if (self.training_provenance.get("gold_status") != "not_gold"
                or self.training_provenance.get("annotation_status") != "weak_only"):
            raise ValueError("weak checkpoint refuses a non-weak Gold/annotation status")
        if self.training_provenance.get("structure_training_use") != STRUCTURE_TRAINING_USE:
            raise ValueError("weak checkpoint lacks its structural source-use scope")
        structure_ref = self.training_provenance.get("structure_authorization_ref")
        language_ref = self.training_provenance.get("language_authorization_ref")
        if not isinstance(structure_ref, str) or not structure_ref:
            raise ValueError("weak checkpoint lacks its structural authorization reference")
        current_language_digest = native_language_model_sha256(self.language_model)
        if (self.training_provenance.get("language_model_sha256_after") != current_language_digest
                or self.language_model_sha256_after != current_language_digest):
            raise ValueError("weak checkpoint language weights changed after the recorded training run")
        if self.language_workspace_trainable and (
            self.training_provenance.get("language_training_use") != LANGUAGE_TRAINING_USE
            or not isinstance(language_ref, str) or not language_ref or language_ref == structure_ref
        ):
            raise ValueError("weak checkpoint language updates lack a separate purpose-bound authorization")
        payload = {
            "format": "zhouyi-ai.native-classiang-weak-structure-checkpoint",
            "schema_version": 1,
            "model_type": self.model_type,
            "gold_status": "not_gold",
            "annotation_status": "weak_only",
            "language_config": asdict(self.language_model.config),
            "structure_base_encoder": self.structure_model.base_encoder.to_dict(),
            "state_dict": {
                name: value.detach().cpu().contiguous().clone()
                for name, value in self.state_dict().items()
            },
            "weak_trained_examples": self.weak_trained_examples,
            "training_provenance": dict(self.training_provenance),
            "language_workspace_trainable": self.language_workspace_trainable,
            "language_model_sha256_before": self.language_model_sha256_before,
            "language_model_sha256_after": current_language_digest,
            "structure_model_sha256": _module_state_sha256(self.structure_model),
            "weak_model_sha256": _module_state_sha256(self),
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return digest

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, map_location: str = "cpu"):
        """Restore only a checkpoint carrying the weak-only provenance contract."""
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:  # pragma: no cover - compatibility with older PyTorch
            payload = torch.load(path, map_location=map_location)
        if not isinstance(payload, dict) or (
            payload.get("format"),
            payload.get("schema_version"),
            payload.get("model_type"),
            payload.get("gold_status"),
            payload.get("annotation_status"),
        ) != (
            "zhouyi-ai.native-classiang-weak-structure-checkpoint",
            1,
            WEAK_STRUCTURE_MODEL_TYPE,
            "not_gold",
            "weak_only",
        ):
            raise ValueError("unsupported or non-weak native structure checkpoint")
        provenance = payload.get("training_provenance")
        if not isinstance(provenance, dict) or provenance.get("gold_status") != "not_gold" or provenance.get("annotation_status") != "weak_only":
            raise ValueError("weak checkpoint training provenance is missing or invalid")
        if provenance.get("training_split") != "train" or provenance.get("validation_split") != "validation":
            raise ValueError("weak checkpoint split provenance is invalid")
        if provenance.get("structure_training_use") != STRUCTURE_TRAINING_USE:
            raise ValueError("weak checkpoint structural source-use provenance is invalid")
        structure_ref = provenance.get("structure_authorization_ref")
        language_ref = provenance.get("language_authorization_ref")
        if not isinstance(structure_ref, str) or not structure_ref:
            raise ValueError("weak checkpoint structural authorization reference is missing")
        trainable = payload.get("language_workspace_trainable")
        if type(trainable) is not bool or provenance.get("language_workspace_updated") is not trainable:
            raise ValueError("weak checkpoint language update/provenance mismatch")
        if trainable and (
            provenance.get("language_training_use") != LANGUAGE_TRAINING_USE
            or LANGUAGE_TRAINING_USE not in provenance.get("allowed_uses", [])
            or not isinstance(language_ref, str) or not language_ref or language_ref == structure_ref
        ):
            raise ValueError("weak checkpoint language workspace update lacks separate authorization")
        if provenance.get("language_workspace_updated") is not trainable:
            raise ValueError("weak checkpoint language workspace update flag is inconsistent")
        if not trainable and provenance.get("language_training_use") is not None:
            raise ValueError("frozen language checkpoint declares a language training use")
        language_config = payload.get("language_config")
        base_data = payload.get("structure_base_encoder")
        if not isinstance(language_config, dict) or not isinstance(base_data, dict):
            raise ValueError("weak checkpoint model configuration is incomplete")
        language_model = NativeClassiangLanguageModel(NativeLanguageConfig(**language_config))
        base_encoder = NativeStructureEncoder(
            dimension=base_data["dimension"],
            max_order=base_data["max_order"],
            vocabulary=tuple(base_data["vocabulary"]),
            embeddings=base_data["embeddings"],
            relation_embeddings=base_data["relation_embeddings"],
            role_embeddings=base_data["role_embeddings"],
            position_embeddings=base_data["position_embeddings"],
            slot_projection=base_data["slot_projection"],
            output_weights=base_data["output_weights"],
            output_bias=base_data["output_bias"],
            minimum_vocabulary_coverage=base_data.get("minimum_vocabulary_coverage", 0.35),
            trained_examples=base_data.get("trained_examples", 0),
            epochs=base_data.get("epochs", 0),
        )
        structure_model = TorchNativeStructureEncoder(
            base_encoder, output_dimension=language_model.config.d_model,
        )
        model = cls(language_model, structure_model)
        trainable = payload.get("language_workspace_trainable")
        model.set_language_workspace_trainable(trainable)
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("weak checkpoint state_dict is missing")
        model.load_state_dict(state_dict, strict=True)
        count = payload.get("weak_trained_examples")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("weak checkpoint trained-example count is invalid")
        if count != provenance.get("weak_trained_examples") or count != len(provenance.get("example_ids", [])):
            raise ValueError("weak checkpoint example count does not match its provenance")
        model.weak_trained_examples = count
        model.training_provenance = dict(provenance)
        model.language_model_sha256_before = payload.get("language_model_sha256_before")
        model.language_model_sha256_after = payload.get("language_model_sha256_after")
        if not _is_sha256(model.language_model_sha256_before) or not _is_sha256(model.language_model_sha256_after):
            raise ValueError("weak checkpoint language weight provenance digests are invalid")
        if payload.get("language_model_sha256_before") != provenance.get("language_model_sha256_before") or payload.get("language_model_sha256_after") != provenance.get("language_model_sha256_after"):
            raise ValueError("weak checkpoint root/source provenance digest mismatch")
        actual_language_digest = native_language_model_sha256(model.language_model)
        if actual_language_digest != model.language_model_sha256_after:
            raise ValueError("weak checkpoint language weights do not match their provenance digest")
        if not trainable and model.language_model_sha256_before != model.language_model_sha256_after:
            raise ValueError("frozen language workspace changed despite a non-trainable weak checkpoint")
        if payload.get("structure_model_sha256") != _module_state_sha256(model.structure_model):
            raise ValueError("weak checkpoint native structure weights do not match their digest")
        if payload.get("weak_model_sha256") != _module_state_sha256(model):
            raise ValueError("weak checkpoint complete model weights do not match their digest")
        return model

    def set_language_workspace_trainable(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("language workspace trainable flag must be boolean")
        self.language_workspace_trainable = enabled
        self.language_model.requires_grad_(enabled)
        if not enabled:
            self.language_model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.structure_model.train(mode)
        if self.language_workspace_trainable:
            self.language_model.train(mode)
        else:
            self.language_model.eval()
        return self

    def forward(
        self, graph: SymbolGraph, examples: Sequence[WeakCompositionExample],
    ) -> dict[str, Tensor]:
        if not examples:
            raise ValueError("native weak structure forward requires examples")
        vectors = []
        native_logits = []
        coverages = []
        for example in examples:
            if not isinstance(example, WeakCompositionExample):
                raise TypeError("native weak structure forward accepts weak examples only")
            query = NativeCompositionQuery(example.relation_ids, example.context)
            encoded = self.structure_model.encode_query(graph, query)
            vectors.append(encoded["structure_vectors"][0])
            native_logits.append(encoded["logits"][0])
            coverages.append(encoded["vocabulary_coverage"][0])
        structure_vectors = torch.stack(vectors, dim=0)
        shared = self.language_model.encode_structure_vectors(structure_vectors)
        logits = self.weak_classifier(shared["shared_vectors"])
        return {
            "logits": logits,
            "native_structure_logits": torch.stack(native_logits, dim=0),
            "shared_vectors": shared["shared_vectors"],
            "structure_vectors": structure_vectors,
            "vocabulary_coverage": torch.stack(coverages, dim=0),
        }


def _assert_fresh_native_structure_encoder(structure_model: TorchNativeStructureEncoder) -> None:
    base = structure_model.base_encoder
    if base.trained_examples or base.epochs:
        raise ValueError("weak pretraining requires a fresh native structure encoder, separate from Gold training")
    checks = (
        (structure_model.token_embedding.weight, [base.embeddings[key] for key in structure_model.token_keys]),
        (structure_model.relation_embedding.weight, [base.relation_embeddings[key] for key in structure_model.relation_keys]),
        (structure_model.role_embedding.weight, [base.role_embeddings[key] for key in structure_model.role_keys]),
        (structure_model.position_embeddings, base.position_embeddings),
        (structure_model.slot_projection, base.slot_projection),
        (structure_model.output_weights, base.output_weights),
        (structure_model.output_bias, base.output_bias),
    )
    for parameter, values in checks:
        expected = torch.tensor(values, dtype=parameter.dtype, device=parameter.device)
        if not torch.equal(parameter.detach(), expected):
            raise ValueError("weak pretraining refuses a previously modified native structure encoder state")


def _validate_weak_split_pair(
    train_graph: SymbolGraph,
    validation_graph: SymbolGraph,
    train_batch: NativeWeakStructureBatch,
    validation_batch: NativeWeakStructureBatch,
) -> None:
    if not isinstance(train_batch, NativeWeakStructureBatch):
        raise TypeError("train_batch must be NativeWeakStructureBatch")
    if not isinstance(validation_batch, NativeWeakStructureBatch):
        raise TypeError("validation_batch must be NativeWeakStructureBatch")
    train_batch.validate(train_graph)
    validation_batch.validate(validation_graph)
    if train_batch.split != "train" or validation_batch.split != "validation":
        raise ValueError("weak fitting requires train and validation batches in their matching splits")
    identity_fields = (
        "corpus_manifest_sha256", "source_repository", "source_revision", "license_id",
        "attribution_required", "share_alike_required", "structure_authorization_ref",
        "language_authorization_ref",
    )
    if any(getattr(train_batch, field) != getattr(validation_batch, field) for field in identity_fields):
        raise ValueError("weak train/validation batches must bind the same exact source snapshot")
    if train_batch.allowed_uses != validation_batch.allowed_uses:
        raise ValueError("weak train/validation batches must bind identical allowed-use scope")
    train_families = {row.source_family_id for row in train_batch.examples}
    validation_families = {row.source_family_id for row in validation_batch.examples}
    if train_families & validation_families:
        raise ValueError("weak train/validation source families must be disjoint")
    train_groups = {row.group_id for row in train_batch.examples}
    validation_groups = {row.group_id for row in validation_batch.examples}
    if train_groups & validation_groups:
        raise ValueError("weak train/validation groups must be disjoint")
    train_ids = {row.example_id for row in train_batch.examples}
    validation_ids = {row.example_id for row in validation_batch.examples}
    if train_ids & validation_ids:
        raise ValueError("weak train/validation example IDs must be disjoint")


def _evaluate_weak_batch(
    model: NativeClassiangWeakStructurePretrainer,
    graph: SymbolGraph,
    batch: NativeWeakStructureBatch,
) -> dict:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model(graph, batch.examples)
            labels = torch.tensor(
                [row.label for row in batch.examples],
                dtype=torch.long,
                device=output["logits"].device,
            )
            weights = torch.tensor(
                [row.confidence for row in batch.examples],
                dtype=torch.float32,
                device=output["logits"].device,
            )
            losses = F.cross_entropy(output["logits"], labels, reduction="none")
            weighted_loss = float((losses * weights).sum().cpu() / weights.sum().cpu().clamp_min(1e-12))
            predicted = output["logits"].argmax(dim=-1)
            accuracy = float((predicted == labels).float().mean().cpu())
            native_losses = F.cross_entropy(output["native_structure_logits"], labels, reduction="none")
            native_loss = float((native_losses * weights).sum().cpu() / weights.sum().cpu().clamp_min(1e-12))
            native_accuracy = float((output["native_structure_logits"].argmax(dim=-1) == labels).float().mean().cpu())
            coverage = float(output["vocabulary_coverage"].mean().cpu())
            return {
                "weighted_cross_entropy": weighted_loss,
                "accuracy": accuracy,
                "native_structure_readout_cross_entropy": native_loss,
                "native_structure_readout_accuracy": native_accuracy,
                "mean_vocabulary_coverage": coverage,
                "example_count": len(batch.examples),
            }
    finally:
        model.train(was_training)


def fit_native_classiang_weak_structure(
    model: NativeClassiangWeakStructurePretrainer,
    train_graph: SymbolGraph,
    validation_graph: SymbolGraph,
    train_batch: NativeWeakStructureBatch,
    validation_batch: NativeWeakStructureBatch,
    *,
    epochs: int = 10,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 17,
    train_language_workspace: bool = False,
    native_structure_readout_weight: float = 0.25,
    max_grad_norm: float = 1.0,
) -> dict:
    """Train weak structural parameters without admitting or updating Gold.

    The byte-language workspace remains frozen unless the exact same source
    snapshot explicitly permits native language-model training as a separate
    use. The caller must run the existing classiang_native_graph_rights
    preflight against exact source objects and graph/label files before creating
    these batches; this model API records the resulting receipt references but
    does not validate receipt-file bytes itself. Validation labels are used only
    for metrics, never for gradient steps.
    """
    if not isinstance(model, NativeClassiangWeakStructurePretrainer):
        raise TypeError("model must be NativeClassiangWeakStructurePretrainer")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    for name, value, allow_zero in (
        ("learning_rate", learning_rate, False),
        ("weight_decay", weight_decay, True),
        ("max_grad_norm", max_grad_norm, False),
        ("native_structure_readout_weight", native_structure_readout_weight, False),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if value < 0 or (not allow_zero and value <= 0):
            raise ValueError(f"{name} is outside the allowed range")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if type(train_language_workspace) is not bool:
        raise ValueError("train_language_workspace must be boolean")

    _validate_weak_split_pair(train_graph, validation_graph, train_batch, validation_batch)
    if not train_batch.examples:
        raise ValueError("weak train batch must not be empty")
    if len({row.label for row in train_batch.examples}) < 2:
        raise ValueError("weak training requires at least two target classes")
    if len({row.label for row in validation_batch.examples}) < 2:
        raise ValueError("weak validation requires at least two target classes")
    _assert_fresh_native_structure_encoder(model.structure_model)
    if set(model._initial_structure_state) != set(model.structure_model.state_dict()):
        raise ValueError("native weak structure initial-state fingerprint is incomplete")
    for name, value in model.structure_model.state_dict().items():
        expected = model._initial_structure_state[name]
        if not torch.equal(value.detach().cpu(), expected):
            raise ValueError("weak pretraining refuses a modified native structure encoder state")
    if model.weak_trained_examples or model.training_provenance is not None:
        raise ValueError("weak pretraining requires a fresh weak-only model instance")

    if train_language_workspace and (
        LANGUAGE_TRAINING_USE not in train_batch.allowed_uses
        or not train_batch.language_authorization_ref
        or train_batch.language_authorization_ref == train_batch.structure_authorization_ref
    ):
        raise ValueError("joint weak language/structure updates require a separate native_language_model_training authorization")
    torch.manual_seed(seed)
    model.language_model_sha256_before = native_language_model_sha256(model.language_model)
    model.set_language_workspace_trainable(train_language_workspace)

    trainable = list(model.structure_model.parameters()) + list(model.weak_classifier.parameters())
    if train_language_workspace:
        trainable += list(model.language_model.parameters())
    optimizer = torch.optim.AdamW(
        trainable, lr=float(learning_rate), weight_decay=float(weight_decay),
    )
    rng = random.Random(seed)
    losses = []
    best_validation = None
    validation_metrics = []
    was_training = model.training
    try:
        for epoch in range(epochs):
            model.train(True)
            indices = list(range(len(train_batch.examples)))
            rng.shuffle(indices)
            total_loss = 0.0
            total_weight = 0.0
            for index in indices:
                example = train_batch.examples[index]
                optimizer.zero_grad(set_to_none=True)
                output = model(train_graph, (example,))
                label = torch.tensor([example.label], dtype=torch.long, device=output["logits"].device)
                weight = torch.tensor([example.confidence], dtype=torch.float32, device=output["logits"].device)
                per_example = F.cross_entropy(output["logits"], label, reduction="none")
                native_per_example = F.cross_entropy(
                    output["native_structure_logits"], label, reduction="none",
                )
                loss = (
                    per_example + float(native_structure_readout_weight) * native_per_example
                ).mul(weight).sum() / weight.sum().clamp_min(1e-12)
                if not torch.isfinite(loss):
                    raise FloatingPointError("native weak structure loss became non-finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, float(max_grad_norm))
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * float(weight.item())
                total_weight += float(weight.item())
            losses.append(total_loss / max(total_weight, 1e-12))
            validation = _evaluate_weak_batch(model, validation_graph, validation_batch)
            validation_metrics.append(validation)
            if best_validation is None or validation["weighted_cross_entropy"] < best_validation:
                best_validation = validation["weighted_cross_entropy"]
        model.weak_trained_examples = len(train_batch.examples)
        model.language_model_sha256_after = native_language_model_sha256(model.language_model)
        train_families = sorted({row.source_family_id for row in train_batch.examples})
        model.training_provenance = {
            "model_type": model.model_type,
            "annotation_status": "weak_only",
            "gold_status": "not_gold",
            "training_split": "train",
            "validation_split": "validation",
            "license_id": train_batch.license_id,
            "corpus_manifest_sha256": train_batch.corpus_manifest_sha256,
            "source_repository": train_batch.source_repository,
            "source_revision": train_batch.source_revision,
            "source_family_ids": train_families,
            "group_ids": sorted({row.group_id for row in train_batch.examples}),
            "example_ids": sorted({row.example_id for row in train_batch.examples}),
            "allowed_uses": list(train_batch.allowed_uses),
            "structure_authorization_ref": train_batch.structure_authorization_ref,
            "language_authorization_ref": train_batch.language_authorization_ref,
            "structure_training_use": STRUCTURE_TRAINING_USE,
            "language_training_use": (
                LANGUAGE_TRAINING_USE if train_language_workspace else None
            ),
            "training_permitted": True,
            "attribution_required": train_batch.attribution_required,
            "share_alike_required": train_batch.share_alike_required,
            "language_workspace_updated": train_language_workspace,
            "language_model_sha256_before": model.language_model_sha256_before,
            "language_model_sha256_after": model.language_model_sha256_after,
            "structure_base_gold_trained_examples_before": 0,
            "epochs": epochs,
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "native_structure_readout_weight": float(native_structure_readout_weight),
            "seed": seed,
            "weak_trained_examples": model.weak_trained_examples,
            "validation_metrics": validation_metrics,
        }
    finally:
        model.train(was_training)
    return {
        "model_type": model.model_type,
        "training_provenance": dict(model.training_provenance or {}),
        "train_loss": losses,
        "validation": validation_metrics,
        "gold_status": "not_gold",
        "annotation_status": "weak_only",
    }


@torch.no_grad()
def predict_native_classiang_weak_structure_query(
    model: NativeClassiangWeakStructurePretrainer,
    graph: SymbolGraph,
    query: NativeCompositionQuery,
) -> dict:
    """Run the weak-only native structure path without promoting a candidate."""
    if not isinstance(model, NativeClassiangWeakStructurePretrainer):
        raise TypeError("model must be NativeClassiangWeakStructurePretrainer")
    if model.weak_trained_examples < 1 or model.training_provenance is None:
        raise ValueError("native weak structure model must be trained before inference")
    query.validate(graph)
    was_training = model.training
    model.eval()
    try:
        encoded = model.structure_model.encode_query(graph, query)
        shared = model.language_model.encode_structure_vectors(encoded["structure_vectors"])
        logits = model.weak_classifier(shared["shared_vectors"])
        probabilities = torch.softmax(logits, dim=-1)[0]
        native_probabilities = torch.softmax(encoded["logits"], dim=-1)[0]
        predicted = int(torch.argmax(probabilities).item())
        return {
            "decision": None,
            "decision_status": "hypothesis_only",
            "predicted_class": predicted,
            "probabilities": {str(i): float(probabilities[i].cpu()) for i in range(3)},
            "confidence": float(probabilities[predicted].cpu()),
            "native_structure_probabilities": {str(i): float(native_probabilities[i].cpu()) for i in range(3)},
            "coverage": float(encoded["vocabulary_coverage"][0].cpu()),
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "gold_status": "not_gold",
            "annotation_status": "weak_only",
            "model_type": model.model_type,
            "training_provenance": dict(model.training_provenance),
        }
    finally:
        model.train(was_training)
