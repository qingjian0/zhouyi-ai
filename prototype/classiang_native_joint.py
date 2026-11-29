"""Jointly train the native byte-language and native structural Classiang branches.

The loader requires M19/M1/M2-admitted examples, dual-purpose rights receipts,
a full native Gold preflight report, and exact M1-resolved M2 text spans.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import random
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_foundation import NativeStructureEncoder
from prototype.classiang_native_language import (
    EOS_ID,
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
    causal_language_loss,
    encode_utf8_bytes,
)
from prototype.classiang_native_operator_model import AdmittedCompositionExample, _tokens
from prototype.classiang_native_language_train import collate_token_windows
from prototype.classiang_native_admission import _m2_record_from_json
from prototype.m2_gold_evidence_verifier import verify_gold_evidence_spans
from prototype.training_rights_receipts import run_training_rights_preflight


LANGUAGE_USE = "native_language_model_training"
STRUCTURE_USE = "native_structural_model_training"
JOINT_MODEL_TYPE = "zhouyi-classiang-native-joint-v1"


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _canonical_sha256(value: object) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class JointLossWeights:
    language: float = 1.0
    structure: float = 1.0
    alignment: float = 0.25

    def validate(self) -> None:
        for name, value in (
            ("language", self.language),
            ("structure", self.structure),
            ("alignment", self.alignment),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} loss weight must be numeric")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} loss weight must be finite and non-negative")
        if not any((self.language, self.structure, self.alignment)):
            raise ValueError("at least one joint loss weight must be positive")


class TorchNativeStructureEncoder(nn.Module):
    """Differentiable PyTorch mirror of the existing NativeStructureEncoder.

    It imports the existing encoder's exact vocabulary and parameter values,
    retains its role-bound/all-pairs/n-way feature contract, and synchronizes
    updated shared parameters back to that existing encoder after each step.
    """

    def __init__(self, encoder: NativeStructureEncoder, *, output_dimension: int) -> None:
        super().__init__()
        if not isinstance(encoder, NativeStructureEncoder):
            raise TypeError("encoder must be NativeStructureEncoder")
        if isinstance(output_dimension, bool) or not isinstance(output_dimension, int) or output_dimension < 2:
            raise ValueError("output_dimension must be an integer >= 2")
        self.base_encoder = encoder
        self.dimension = encoder.dimension
        self.max_order = encoder.max_order
        self.minimum_vocabulary_coverage = encoder.minimum_vocabulary_coverage

        self.token_keys = tuple(sorted(encoder.embeddings))
        self.relation_keys = tuple(sorted(encoder.relation_embeddings))
        self.role_keys = tuple(sorted(encoder.role_embeddings))
        self.token_index = {key: index for index, key in enumerate(self.token_keys)}
        self.relation_index = {key: index for index, key in enumerate(self.relation_keys)}
        self.role_index = {key: index for index, key in enumerate(self.role_keys)}

        self.token_embedding = nn.Embedding.from_pretrained(
            torch.tensor([encoder.embeddings[key] for key in self.token_keys], dtype=torch.float32),
            freeze=False,
        )
        self.relation_embedding = nn.Embedding.from_pretrained(
            torch.tensor([encoder.relation_embeddings[key] for key in self.relation_keys], dtype=torch.float32),
            freeze=False,
        )
        self.role_embedding = nn.Embedding.from_pretrained(
            torch.tensor([encoder.role_embeddings[key] for key in self.role_keys], dtype=torch.float32),
            freeze=False,
        )
        self.position_embeddings = nn.Parameter(
            torch.tensor(encoder.position_embeddings, dtype=torch.float32)
        )
        self.slot_projection = nn.Parameter(
            torch.tensor(encoder.slot_projection, dtype=torch.float32)
        )
        self.output_weights = nn.Parameter(
            torch.tensor(encoder.output_weights, dtype=torch.float32)
        )
        self.output_bias = nn.Parameter(torch.tensor(encoder.output_bias, dtype=torch.float32))
        self.alignment_projection = nn.Linear(encoder.feature_count, output_dimension)
        nn.init.xavier_uniform_(self.alignment_projection.weight)
        nn.init.zeros_(self.alignment_projection.bias)

    def _encode_one(self, graph: SymbolGraph, example: AdmittedCompositionExample) -> tuple[Tensor, Tensor, float]:
        example.validate(graph)
        relation_ids = example.order.relation_ids
        if len(relation_ids) < 2 or len(relation_ids) > self.max_order:
            raise ValueError("admitted composition order is outside the structure encoder range")
        relation_map = {row.relation_id: row for row in graph.relations}
        token_map = _tokens(graph)
        projected: list[Tensor] = []
        known = total = 0

        for position, relation_id in enumerate(relation_ids):
            relation = relation_map.get(relation_id)
            if relation is None:
                raise ValueError(f"unknown relation ID: {relation_id}")
            components: list[Tensor] = []
            raw_components = (
                [("token", token) for token in token_map[relation_id]]
                + [("relation", relation.relation_type)]
                + [("role", role) for role, _ in relation.roles]
                + [("token", f"context:{value}") for value in example.context]
            )
            total += len(raw_components)
            for kind, key in raw_components:
                if kind == "token" and key in self.token_index:
                    components.append(self.token_embedding.weight[self.token_index[key]])
                    known += 1
                elif kind == "relation" and key in self.relation_index:
                    components.append(self.relation_embedding.weight[self.relation_index[key]])
                    known += 1
                elif kind == "role" and key in self.role_index:
                    components.append(self.role_embedding.weight[self.role_index[key]])
                    known += 1
            if not components:
                raise ValueError("relation has no known native vocabulary components")
            base = torch.stack(components, dim=0).mean(dim=0)
            pre = self.slot_projection @ base + self.position_embeddings[position]
            projected.append(torch.tanh(torch.clamp(pre, min=-30.0, max=30.0)))

        slots = len(projected)
        zero = projected[0].new_zeros(self.dimension)
        features: list[Tensor] = []
        for index in range(self.max_order):
            features.append(projected[index] if index < slots else zero)
        for left in range(self.max_order):
            for right in range(left + 1, self.max_order):
                features.append(
                    projected[left] * projected[right]
                    if left < slots and right < slots else zero
                )
        features.append(torch.stack(projected, dim=0).prod(dim=0))
        feature_vector = torch.cat(features, dim=0)
        coverage = known / max(1, total)
        if coverage < self.minimum_vocabulary_coverage:
            raise ValueError(
                f"native structure vocabulary coverage {coverage:.4f} is below "
                f"{self.minimum_vocabulary_coverage:.4f}"
            )
        logits = self.output_weights @ feature_vector + self.output_bias
        structure_vector = self.alignment_projection(feature_vector)
        return logits, structure_vector, coverage

    def forward(
        self, graph: SymbolGraph, examples: Sequence[AdmittedCompositionExample],
    ) -> dict[str, Tensor]:
        if not examples:
            raise ValueError("joint structure batch must not be empty")
        rows = [self._encode_one(graph, example) for example in examples]
        return {
            "logits": torch.stack([row[0] for row in rows]),
            "structure_vectors": torch.stack([row[1] for row in rows]),
            "vocabulary_coverage": torch.tensor([row[2] for row in rows], dtype=torch.float32,
                                                device=rows[0][0].device),
        }

    @torch.no_grad()
    def sync_to_encoder(self) -> None:
        self.base_encoder.embeddings = {
            key: self.token_embedding.weight[index].detach().cpu().tolist()
            for index, key in enumerate(self.token_keys)
        }
        self.base_encoder.relation_embeddings = {
            key: self.relation_embedding.weight[index].detach().cpu().tolist()
            for index, key in enumerate(self.relation_keys)
        }
        self.base_encoder.role_embeddings = {
            key: self.role_embedding.weight[index].detach().cpu().tolist()
            for index, key in enumerate(self.role_keys)
        }
        self.base_encoder.position_embeddings = self.position_embeddings.detach().cpu().tolist()
        self.base_encoder.slot_projection = self.slot_projection.detach().cpu().tolist()
        self.base_encoder.output_weights = self.output_weights.detach().cpu().tolist()
        self.base_encoder.output_bias = self.output_bias.detach().cpu().tolist()


@dataclass(frozen=True)
class VerifiedJointTextBatch:
    input_ids: Tensor
    example_ids: tuple[str, ...]
    m1_chunk_ids: tuple[str, ...]
    span_sha256s: tuple[str, ...]
    split: str
    admission_sha256: str
    rights_sha256: str
    required_uses: tuple[str, ...]
    native_preflight_sha256: str
    rights_preflight_sha256: str

    def validate(self, examples: Sequence[AdmittedCompositionExample]) -> None:
        count = len(examples)
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("joint text batch split must be train, validation, or test")
        if self.input_ids.ndim != 2 or self.input_ids.shape[0] != count:
            raise ValueError("joint text tensor batch must align one-to-one with admitted examples")
        if not (len(self.example_ids) == len(self.m1_chunk_ids) == len(self.span_sha256s) == count):
            raise ValueError("joint text provenance rows must align one-to-one with examples")
        if self.example_ids != tuple(row.label.example_id for row in examples):
            raise ValueError("joint text/example identity order mismatch")
        if len(set(self.example_ids)) != count:
            raise ValueError("joint batch example IDs must be unique")
        if len(set(self.span_sha256s)) != count:
            raise ValueError("joint contrastive batch must not reuse identical M2 text spans")
        if self.required_uses != (LANGUAGE_USE, STRUCTURE_USE):
            raise ValueError("joint training requires separate language and structural rights purposes")
        if not all(_is_sha256(value) for value in (
            self.admission_sha256, self.rights_sha256, self.native_preflight_sha256,
            self.rights_preflight_sha256,
            *self.span_sha256s,
        )):
            raise ValueError("joint batch provenance digests must be lowercase SHA-256")
        if any(not isinstance(value, str) or not value.strip() for value in self.m1_chunk_ids):
            raise ValueError("joint batch M1 chunk IDs must be non-empty")


def load_verified_joint_text_batch(
    *,
    graph: SymbolGraph,
    examples: Sequence[AdmittedCompositionExample],
    train_admission_path: str | Path,
    validation_admission_path: str | Path,
    test_admission_path: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    m1_resolver,
    native_preflight_report: Mapping,
    max_seq_len: int,
    split: str = "train",
) -> VerifiedJointTextBatch:
    """Load one split-aligned text/structure batch after both rights gates.

    Examples must come from build_examples_from_verified_admission(), and the
    native preflight report must come from _run_native_gold_preflight().
    M2 span bytes are resolved through the existing M1 EvidenceRef resolver.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    if not examples:
        raise ValueError("joint training requires admitted examples")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2:
        raise ValueError("max_seq_len must be an integer >= 2")
    for example in examples:
        example.validate(graph)
        if example.receipt.split != split:
            raise ValueError(f"joint {split} loader received an example from another split")

    rights_paths = {
        "train": train_rights_receipts_path,
        "validation": validation_rights_receipts_path,
        "test": test_rights_receipts_path,
    }
    admission_paths = {
        "train": train_admission_path,
        "validation": validation_admission_path,
        "test": test_admission_path,
    }
    common_paths = dict(
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
    )
    language_rights = run_training_rights_preflight(
        **common_paths, required_use=LANGUAGE_USE,
    )
    structure_rights = run_training_rights_preflight(
        **common_paths, required_use=STRUCTURE_USE,
    )
    if (
        language_rights["admission_file_sha256"] != structure_rights["admission_file_sha256"]
        or language_rights["rights_file_sha256"] != structure_rights["rights_file_sha256"]
    ):
        raise ValueError("joint language and structure rights preflights did not bind the same split snapshots")
    if (
        native_preflight_report.get("schema_version") != 1
        or native_preflight_report.get("source_family_splits_disjoint") is not True
        or native_preflight_report.get("group_splits_disjoint") is not True
        or native_preflight_report.get("train_validation_test_graphs_disjoint") is not True
        or native_preflight_report.get("rights_required_use") != STRUCTURE_USE
    ):
        raise ValueError("joint training requires the full structural M19/M1/M2 preflight report")
    if (
        native_preflight_report.get("rights_admission_sha256")
        != structure_rights["admission_file_sha256"]
        or native_preflight_report.get("rights_receipt_sha256")
        != structure_rights["rights_file_sha256"]
    ):
        raise ValueError("joint rights receipts differ from the native Gold preflight split snapshots")

    admission_sha = language_rights["admission_file_sha256"][split]
    rights_sha = language_rights["rights_file_sha256"][split]
    for split_name in ("train", "validation", "test"):
        if (
            _sha256_file(admission_paths[split_name]) != language_rights["admission_file_sha256"][split_name]
            or _sha256_file(rights_paths[split_name]) != language_rights["rights_file_sha256"][split_name]
        ):
            raise ValueError(f"joint {split_name} admission or rights receipt file changed after preflight")

    bundles: dict[str, dict] = {}
    for number, line in enumerate(Path(admission_paths[split]).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        bundle = json.loads(line)
        example_id = bundle.get("example_id") if isinstance(bundle, dict) else None
        if not isinstance(example_id, str) or example_id in bundles:
            raise ValueError(f"invalid or duplicate {split} admission bundle at line {number}")
        bundles[example_id] = bundle
    expected_ids = {row.label.example_id for row in examples}
    if set(bundles) != expected_ids:
        raise ValueError(f"{split} admission bundles do not exactly match admitted examples")

    token_rows = []
    selected_chunks = []
    selected_digests = []
    for example in examples:
        bundle = bundles[example.label.example_id]
        if not isinstance(bundle.get("m2"), dict):
            raise ValueError(f"missing M2 record for {example.label.example_id}")
        record = _m2_record_from_json(bundle["m2"])
        if record.split.value != split or not record.gold_evidence_spans:
            raise ValueError(f"M2 {split} record lacks exact Gold spans: {example.label.example_id}")
        verification = verify_gold_evidence_spans(record, m1_resolver)
        if (
            verification.record_sha256 != example.receipt.m2_record_sha256
            or verification.verification_sha256 != example.receipt.m2_verification_sha256
            or verification.verified_span_count != example.receipt.verified_span_count
        ):
            raise ValueError("M2/M1 verification differs from the native admission receipt")
        candidates = []
        for span in record.gold_evidence_spans:
            reference = span.evidence_ref
            if reference not in record.evidence_refs:
                raise ValueError("M2 span EvidenceRef is absent from its own M2 record")
            if span.byte_end <= span.byte_start or not _is_sha256(span.span_sha256):
                raise ValueError("M2 span has invalid byte bounds or digest")
            candidates.append((
                span.byte_end - span.byte_start,
                reference.chunk_id,
                span.byte_start,
                span,
            ))
        if not candidates:
            raise ValueError(f"no usable M2 span for {example.label.example_id}")
        candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
        _, chunk_id, _, selected_span = candidates[0]
        reference = selected_span.evidence_ref
        resolved = m1_resolver.resolve(reference)
        if resolved.reference != reference:
            raise ValueError("M1 resolver returned a different EvidenceRef")
        raw = resolved.text.encode("utf-8")
        start = selected_span.byte_start - reference.byte_start
        end = selected_span.byte_end - reference.byte_start
        if start < 0 or end <= start or end > len(raw):
            raise ValueError("M2 byte span is outside its resolved M1 chunk")
        payload = raw[start:end]
        digest = hashlib.sha256(payload).hexdigest()
        if digest != selected_span.span_sha256:
            raise ValueError("M2 span digest does not match immutable M1 bytes")
        text = payload.decode("utf-8", errors="strict")
        ids = encode_utf8_bytes(text)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len - 1] + [EOS_ID]
        if len(ids) < 2:
            raise ValueError(f"selected M2 span is too short for language training: {example.label.example_id}")
        token_rows.append(ids)
        selected_chunks.append(chunk_id)
        selected_digests.append(digest)

    for split_name in ("train", "validation", "test"):
        if (
            _sha256_file(admission_paths[split_name]) != language_rights["admission_file_sha256"][split_name]
            or _sha256_file(rights_paths[split_name]) != language_rights["rights_file_sha256"][split_name]
        ):
            raise ValueError(f"joint {split_name} admission or rights receipt file changed while loading M2 spans")
    batch = VerifiedJointTextBatch(
        input_ids=collate_token_windows(token_rows),
        example_ids=tuple(row.label.example_id for row in examples),
        m1_chunk_ids=tuple(selected_chunks),
        span_sha256s=tuple(selected_digests),
        split=split,
        admission_sha256=admission_sha,
        rights_sha256=rights_sha,
        required_uses=(LANGUAGE_USE, STRUCTURE_USE),
        native_preflight_sha256=_canonical_sha256(native_preflight_report),
        rights_preflight_sha256=_canonical_sha256({"language": language_rights, "structure": structure_rights}),
    )
    batch.validate(examples)
    return batch


def _module_grad_norm(module: nn.Module) -> float:
    squares = [
        float(torch.sum(parameter.grad.detach() ** 2).cpu())
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    return math.sqrt(sum(squares))


def joint_train_step(
    *,
    language_model: NativeClassiangLanguageModel,
    structure_model: TorchNativeStructureEncoder,
    graph: SymbolGraph,
    examples: Sequence[AdmittedCompositionExample],
    batch: VerifiedJointTextBatch,
    optimizer: torch.optim.Optimizer,
    admission_path: str | Path,
    rights_receipts_path: str | Path,
    weights: JointLossWeights = JointLossWeights(),
    max_grad_norm: float = 1.0,
) -> dict:
    """One optimizer step with gradients flowing through both native branches."""
    if len(examples) < 2:
        raise ValueError("joint contrastive training requires at least two admitted examples")
    if not isinstance(language_model, NativeClassiangLanguageModel):
        raise TypeError("language_model must be NativeClassiangLanguageModel")
    if not isinstance(structure_model, TorchNativeStructureEncoder):
        raise TypeError("structure_model must be TorchNativeStructureEncoder")
    weights.validate()
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be finite and positive")
    batch.validate(examples)
    if batch.split != "train":
        raise ValueError("optimizer steps accept train split only")
    if _sha256_file(admission_path) != batch.admission_sha256:
        raise ValueError("admission file changed after joint M19/M1/M2 preflight")
    if _sha256_file(rights_receipts_path) != batch.rights_sha256:
        raise ValueError("rights receipt file changed after joint dual-purpose preflight")

    group_ids = [row.label.group_id for row in examples]
    if len(set(group_ids)) != len(group_ids):
        raise ValueError("joint contrastive batch must not contain duplicate adjudicated groups")
    optimizer_parameters = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    required_parameters = list(language_model.parameters()) + list(structure_model.parameters())
    if any(id(parameter) not in optimizer_parameters for parameter in required_parameters):
        raise ValueError("joint optimizer must include every language and structure parameter")

    input_ids = batch.input_ids.to(next(language_model.parameters()).device)
    if input_ids.shape[1] > language_model.config.max_seq_len:
        raise ValueError("joint text batch exceeds the language model maximum sequence length")
    if input_ids.device != next(structure_model.parameters()).device:
        raise ValueError("language and structure modules must be on the same device")
    language_model.train()
    structure_model.train()
    optimizer.zero_grad(set_to_none=True)
    language_output = language_model(input_ids)
    structure_output = structure_model(graph, examples)
    language_loss = causal_language_loss(language_output["logits"], input_ids)
    structure_labels = torch.tensor(
        [row.label.label for row in examples], dtype=torch.long,
        device=structure_output["logits"].device,
    )
    structure_loss = F.cross_entropy(structure_output["logits"], structure_labels)
    alignment_loss = language_model.structure_alignment_loss(
        language_output["pooled_text"], structure_output["structure_vectors"],
    )
    total_loss = (
        weights.language * language_loss
        + weights.structure * structure_loss
        + weights.alignment * alignment_loss
    )
    if not bool(torch.isfinite(total_loss)):
        raise ValueError("joint objective produced a non-finite loss")
    total_loss.backward()
    language_grad_norm = _module_grad_norm(language_model)
    structure_grad_norm = _module_grad_norm(structure_model)
    if language_grad_norm <= 0 or structure_grad_norm <= 0:
        raise ValueError("joint objective must propagate non-zero gradients into both native branches")
    if any(
        not bool(torch.isfinite(parameter.grad).all())
        for parameter in required_parameters if parameter.grad is not None
    ):
        raise ValueError("joint objective produced non-finite gradients")
    torch.nn.utils.clip_grad_norm_(required_parameters, float(max_grad_norm))
    optimizer.step()

    if _sha256_file(admission_path) != batch.admission_sha256:
        raise ValueError("admission file changed during joint optimizer step; discard the step")
    if _sha256_file(rights_receipts_path) != batch.rights_sha256:
        raise ValueError("rights receipt file changed during joint optimizer step; discard the step")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in required_parameters):
        raise ValueError("joint optimizer produced non-finite model parameters; discard the step")
    structure_model.sync_to_encoder()
    structure_model.base_encoder.trained_examples += len(examples)
    return {
        "schema_version": 1,
        "model_type": JOINT_MODEL_TYPE,
        "batch_size": len(examples),
        "split": batch.split,
        "language_loss": float(language_loss.detach().cpu()),
        "structure_loss": float(structure_loss.detach().cpu()),
        "alignment_loss": float(alignment_loss.detach().cpu()),
        "total_loss": float(total_loss.detach().cpu()),
        "language_gradient_norm": language_grad_norm,
        "structure_gradient_norm": structure_grad_norm,
        "joint_gradient_path_verified": True,
        "required_rights_uses": list(batch.required_uses),
        "admission_sha256": batch.admission_sha256,
        "rights_receipt_sha256": batch.rights_sha256,
        "native_preflight_sha256": batch.native_preflight_sha256,
        "rights_preflight_sha256": batch.rights_preflight_sha256,
        "m1_chunk_ids": list(batch.m1_chunk_ids),
        "m2_span_sha256s": list(batch.span_sha256s),
        "gold_generation": False,
        "locked_test_used": False,
    }


def save_joint_checkpoint(
    *,
    language_model: NativeClassiangLanguageModel,
    structure_model: TorchNativeStructureEncoder,
    path: str | Path,
    last_batch_report: Mapping,
) -> None:
    """Atomically save both branches and the exact preflight/provenance report."""
    if last_batch_report.get("model_type") != JOINT_MODEL_TYPE:
        raise ValueError("checkpoint requires a joint-step report")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    payload = {
        "model_type": JOINT_MODEL_TYPE,
        "language_architecture": language_model.architecture,
        "language_config": asdict(language_model.config),
        "language_state_dict": language_model.state_dict(),
        "structure_encoder": {
            "dimension": structure_model.base_encoder.dimension,
            "max_order": structure_model.base_encoder.max_order,
            "minimum_vocabulary_coverage": structure_model.base_encoder.minimum_vocabulary_coverage,
            "embeddings": structure_model.base_encoder.embeddings,
            "relation_embeddings": structure_model.base_encoder.relation_embeddings,
            "role_embeddings": structure_model.base_encoder.role_embeddings,
            "position_embeddings": structure_model.base_encoder.position_embeddings,
            "slot_projection": structure_model.base_encoder.slot_projection,
            "output_weights": structure_model.base_encoder.output_weights,
            "output_bias": structure_model.base_encoder.output_bias,
            "trained_examples": getattr(structure_model.base_encoder, "trained_examples", 0),
            "epochs": getattr(structure_model.base_encoder, "epochs", 0),
        },
        "structure_state_dict": structure_model.state_dict(),
        "last_batch_report": dict(last_batch_report),
    }
    torch.save(payload, temporary)
    temporary.replace(target)
