"""Jointly train the native byte-language and native structural Classiang branches.

The loader requires M19/M1/M2-admitted examples, dual-purpose rights receipts,
a full native Gold preflight report, and exact M1-resolved M2 text spans.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import random
import subprocess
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
    load_native_language_checkpoint,
)
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample, NativeCompositionQuery, _tokens,
    build_examples_from_verified_admission,
)
from prototype.classiang_native_language import native_language_model_sha256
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

    def _encode_relation_sequence(
        self, graph: SymbolGraph, relation_ids: tuple[str, ...], context: tuple[str, ...],
    ) -> tuple[Tensor, Tensor, float]:
        if len(relation_ids) < 2 or len(relation_ids) > self.max_order:
            raise ValueError("composition order is outside the structure encoder range")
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
                + [("token", f"context:{value}") for value in context]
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

    def _encode_one(
        self, graph: SymbolGraph, example: AdmittedCompositionExample,
    ) -> tuple[Tensor, Tensor, float]:
        example.validate(graph)
        return self._encode_relation_sequence(
            graph, example.order.relation_ids, example.context,
        )

    def encode_query(
        self, graph: SymbolGraph, query: NativeCompositionQuery,
    ) -> dict[str, Tensor]:
        """Encode an inference hypothesis without fabricating Gold admission."""
        query.validate(graph)
        logits, structure_vector, coverage = self._encode_relation_sequence(
            graph, query.ordered_relation_ids, query.context,
        )
        return {
            "logits": logits.unsqueeze(0),
            "structure_vectors": structure_vector.unsqueeze(0),
            "vocabulary_coverage": torch.tensor(
                [coverage], dtype=torch.float32, device=structure_vector.device,
            ),
        }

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


class NativeClassiangJointInferenceAdapter:
    """Expose the trained shared language/structure core to CPG-EI inference.

    This adapter accepts unlabelled NativeCompositionQuery hypotheses. It does
    not manufacture Gold receipts, update model parameters, or reveal evidence.
    The returned prediction remains a candidate classification under the
    caller-supplied relation order.
    """

    model_type = "zhouyi-classiang-native-joint-inference-v1"

    def __init__(
        self,
        language_model: NativeClassiangLanguageModel,
        structure_model: TorchNativeStructureEncoder,
        *,
        confidence_threshold: float = 0.55,
        minimum_vocabulary_coverage: float | None = None,
    ) -> None:
        if not isinstance(language_model, NativeClassiangLanguageModel):
            raise TypeError("language_model must be NativeClassiangLanguageModel")
        if not isinstance(structure_model, TorchNativeStructureEncoder):
            raise TypeError("structure_model must be TorchNativeStructureEncoder")
        if language_model.config.d_model != structure_model.alignment_projection.out_features:
            raise ValueError("language and structure dimensions must match")
        if (
            isinstance(confidence_threshold, bool)
            or not isinstance(confidence_threshold, (int, float))
            or not math.isfinite(confidence_threshold)
            or not 0.0 <= confidence_threshold <= 1.0
        ):
            raise ValueError("confidence_threshold must be finite and in [0, 1]")
        coverage = (
            structure_model.minimum_vocabulary_coverage
            if minimum_vocabulary_coverage is None else minimum_vocabulary_coverage
        )
        if (
            isinstance(coverage, bool) or not isinstance(coverage, (int, float))
            or not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0
        ):
            raise ValueError("minimum_vocabulary_coverage must be finite and in [0, 1]")
        self.language_model = language_model
        self.structure_model = structure_model
        self.confidence_threshold = float(confidence_threshold)
        self.minimum_vocabulary_coverage = float(coverage)

    def to_dict(self) -> dict:
        """Return a JSON-safe immutable identity for the exact parameter snapshot."""
        structure_digest = hashlib.sha256()
        structure_digest.update(
            _canonical_sha256(asdict(self.structure_model.base_encoder)).encode("ascii")
        )
        for name, value in sorted(self.structure_model.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            structure_digest.update(name.encode("utf-8"))
            structure_digest.update(str(tensor.dtype).encode("ascii"))
            structure_digest.update(
                json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii")
            )
            structure_digest.update(tensor.view(torch.uint8).numpy().tobytes())
        return {
            "model_type": self.model_type,
            "architecture": "native-byte-language+shared-classiang-workspace+native-sparse-hyperedge",
            "language_config": asdict(self.language_model.config),
            "language_state_sha256": native_language_model_sha256(self.language_model),
            "structure_state_sha256": structure_digest.hexdigest(),
            "confidence_threshold": self.confidence_threshold,
            "minimum_vocabulary_coverage": self.minimum_vocabulary_coverage,
        }

    @torch.no_grad()
    def predict_query(self, graph: SymbolGraph, query: NativeCompositionQuery) -> dict:
        query.validate(graph)
        language_was_training = self.language_model.training
        structure_was_training = self.structure_model.training
        self.language_model.eval()
        self.structure_model.eval()
        try:
            encoded = self.structure_model.encode_query(graph, query)
            shared = self.language_model.encode_structure_vectors(
                encoded["structure_vectors"],
            )
            logits = shared["logits"]
            probabilities = torch.softmax(logits, dim=-1)[0]
            predicted_class = int(torch.argmax(probabilities).item())
            confidence = float(probabilities[predicted_class].cpu())
            coverage = float(encoded["vocabulary_coverage"][0].cpu())
            abstention_reason = (
                "LOW_TYPED_VOCABULARY_COVERAGE"
                if coverage < self.minimum_vocabulary_coverage
                else "LOW_PREDICTIVE_CONFIDENCE"
                if confidence < self.confidence_threshold
                else None
            )
            relation_map = {row.relation_id: row for row in graph.relations}
            symbol_map = {row.symbol_id: row for row in graph.symbols}
            evidence_ids: set[str] = set()
            for relation_id in query.ordered_relation_ids:
                relation = relation_map[relation_id]
                evidence_ids.update(relation.evidence_ids)
                for _role, symbol_id in relation.roles:
                    evidence_ids.update(symbol_map[symbol_id].evidence_ids)
            ordered_evidence = sorted(evidence_ids)
            evidence_map = {row.evidence_id: row for row in graph.evidence}
            return {
                "decision": None if abstention_reason else predicted_class,
                "decision_status": "abstained" if abstention_reason else "classified",
                "predicted_class": predicted_class,
                "probabilities": {
                    str(index): float(probabilities[index].cpu())
                    for index in range(3)
                },
                "confidence": confidence,
                "coverage": coverage,
                "abstention_reason": abstention_reason,
                "ordered_relation_ids": list(query.ordered_relation_ids),
                "order_basis": "explicit_inference_hypothesis",
                "evidence_ids": ordered_evidence,
                "evidence_reviewed": all(
                    evidence_map[item].reviewed for item in ordered_evidence
                ),
                "unreviewed_evidence_ids": [
                    item for item in ordered_evidence if not evidence_map[item].reviewed
                ],
                "gold_status": "not_gold",
                "model_type": self.model_type,
                "shared_core_used_for_structure_prediction": True,
                "interpretation_ceiling": "candidate_compatibility_under_explicit_order_hypothesis",
            }
        finally:
            self.language_model.train(language_was_training)
            self.structure_model.train(structure_was_training)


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


def load_joint_split_from_verified_admission(
    *,
    graph: SymbolGraph,
    labels: Sequence[CompositionLabel],
    admission_path: str | Path,
    m1_database: str | Path,
    train_admission_path: str | Path,
    validation_admission_path: str | Path,
    test_admission_path: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    m1_resolver,
    native_preflight_report: Mapping,
    max_seq_len: int,
    split: str,
) -> tuple[tuple[AdmittedCompositionExample, ...], VerifiedJointTextBatch]:
    """Use the canonical M19/M1/M2 admission builder, then bind exact text spans."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    admission_paths = {
        "train": train_admission_path,
        "validation": validation_admission_path,
        "test": test_admission_path,
    }
    if Path(admission_path).resolve() != Path(admission_paths[split]).resolve():
        raise ValueError("selected admission path does not match the requested split snapshot")
    examples = build_examples_from_verified_admission(
        graph=graph,
        labels=labels,
        admission_path=admission_path,
        m1_database=m1_database,
        split=split,
    )
    batch = load_verified_joint_text_batch(
        graph=graph,
        examples=examples,
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        m1_resolver=m1_resolver,
        native_preflight_report=native_preflight_report,
        max_seq_len=max_seq_len,
        split=split,
    )
    return examples, batch



def project_graph_for_joint_split(
    graph: SymbolGraph,
    examples: Sequence[AdmittedCompositionExample],
    *,
    split: str,
) -> SymbolGraph:
    """Project a split-only graph from the shared train/validation or locked-test graph."""
    from prototype.classiang_native import Symbol

    if split not in {"train", "validation", "test"}:
        raise ValueError("joint graph projection split must be train, validation, or test")
    graph.validate()
    if not examples:
        raise ValueError("joint graph projection requires admitted examples")

    relation_map = {item.relation_id: item for item in graph.relations}
    symbol_map = {item.symbol_id: item for item in graph.symbols}
    evidence_map = {item.evidence_id: item for item in graph.evidence}
    selected_relations: set[str] = set()
    selected_symbols: set[str] = set()
    selected_evidence: set[str] = set()

    for example in examples:
        example.validate(graph)
        if example.receipt.split != split:
            raise ValueError(f"joint {split} graph projection received another split")
        selected_relations.update(example.order.relation_ids)
        selected_evidence.update(example.label.evidence_ids)

    for relation_id in selected_relations:
        relation = relation_map.get(relation_id)
        if relation is None:
            raise ValueError(f"joint graph projection references unknown relation: {relation_id}")
        selected_evidence.update(relation.evidence_ids)
        selected_symbols.update(symbol_id for _, symbol_id in relation.roles)

    for symbol_id in selected_symbols:
        symbol = symbol_map.get(symbol_id)
        if symbol is None:
            raise ValueError(f"joint graph projection references unknown symbol: {symbol_id}")
        selected_evidence.update(symbol.evidence_ids)

    missing = selected_evidence - set(evidence_map)
    if missing:
        raise ValueError(f"joint graph projection references missing evidence: {sorted(missing)}")

    projected = SymbolGraph(
        evidence=tuple(evidence_map[key] for key in sorted(selected_evidence)),
        symbols=tuple(symbol_map[key] for key in sorted(selected_symbols)),
        relations=tuple(relation_map[key] for key in sorted(selected_relations)),
        schema_version=graph.schema_version,
    )
    projected.validate()
    return projected


def _module_grad_norm(module: nn.Module) -> float:
    squares = [
        float(torch.sum(parameter.grad.detach() ** 2).cpu())
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    return math.sqrt(sum(squares))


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
    shared_structure_output = language_model.encode_structure_vectors(
        structure_output["structure_vectors"],
    )
    structure_loss = F.cross_entropy(shared_structure_output["logits"], structure_labels)
    alignment_loss = language_model.structure_alignment_loss(
        language_output["pooled_text"], shared_structure_output["shared_vectors"],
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




def slice_verified_joint_text_batch(
    batch: VerifiedJointTextBatch,
    examples: Sequence[AdmittedCompositionExample],
    indices: Sequence[int],
) -> tuple[tuple[AdmittedCompositionExample, ...], VerifiedJointTextBatch]:
    """Select a deterministic row subset while preserving all provenance bindings."""
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("joint batch slice indices must be non-empty and unique")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(examples)
           for index in indices):
        raise ValueError("joint batch slice index is outside the admitted example range")
    selected_examples = tuple(examples[index] for index in indices)
    tensor_indices = torch.tensor(indices, dtype=torch.long, device=batch.input_ids.device)
    selected = VerifiedJointTextBatch(
        input_ids=batch.input_ids.index_select(0, tensor_indices),
        example_ids=tuple(batch.example_ids[index] for index in indices),
        m1_chunk_ids=tuple(batch.m1_chunk_ids[index] for index in indices),
        span_sha256s=tuple(batch.span_sha256s[index] for index in indices),
        split=batch.split,
        admission_sha256=batch.admission_sha256,
        rights_sha256=batch.rights_sha256,
        required_uses=batch.required_uses,
        native_preflight_sha256=batch.native_preflight_sha256,
        rights_preflight_sha256=batch.rights_preflight_sha256,
    )
    selected.validate(selected_examples)
    return selected_examples, selected


def evaluate_joint_model(
    *,
    language_model: NativeClassiangLanguageModel,
    structure_model: TorchNativeStructureEncoder,
    graph: SymbolGraph,
    examples: Sequence[AdmittedCompositionExample],
    batch: VerifiedJointTextBatch,
    split: str,
    admission_path: str | Path,
    rights_receipts_path: str | Path,
    weights: JointLossWeights = JointLossWeights(),
) -> dict:
    """Evaluate validation or locked-test data without gradients or optimizer updates."""
    if split not in {"validation", "test"}:
        raise ValueError("joint evaluation accepts validation or test split only")
    if batch.split != split:
        raise ValueError("joint evaluation split does not match its verified text batch")
    if len(examples) < 2:
        raise ValueError("joint contrastive evaluation requires at least two admitted examples")
    weights.validate()
    batch.validate(examples)
    if any(example.receipt.split != split for example in examples):
        raise ValueError("joint evaluation received an example from another split")
    if len({row.label.group_id for row in examples}) != len(examples):
        raise ValueError("joint contrastive evaluation must not contain duplicate adjudicated groups")
    if _sha256_file(admission_path) != batch.admission_sha256:
        raise ValueError("evaluation admission file changed after preflight")
    if _sha256_file(rights_receipts_path) != batch.rights_sha256:
        raise ValueError("evaluation rights receipt file changed after preflight")

    input_ids = batch.input_ids.to(next(language_model.parameters()).device)
    if input_ids.shape[1] > language_model.config.max_seq_len:
        raise ValueError("evaluation text batch exceeds the language model maximum sequence length")
    if input_ids.device != next(structure_model.parameters()).device:
        raise ValueError("language and structure modules must be on the same device")

    was_language_training = language_model.training
    was_structure_training = structure_model.training
    language_model.eval()
    structure_model.eval()
    try:
        with torch.no_grad():
            language_output = language_model(input_ids)
            structure_output = structure_model(graph, examples)
            language_loss = causal_language_loss(language_output["logits"], input_ids)
            labels = torch.tensor(
                [row.label.label for row in examples],
                dtype=torch.long,
                device=structure_output["logits"].device,
            )
            shared_structure_output = language_model.encode_structure_vectors(
                structure_output["structure_vectors"],
            )
            structure_loss = F.cross_entropy(shared_structure_output["logits"], labels)
            alignment_loss = language_model.structure_alignment_loss(
                language_output["pooled_text"], shared_structure_output["shared_vectors"],
            )
            total_loss = (
                weights.language * language_loss
                + weights.structure * structure_loss
                + weights.alignment * alignment_loss
            )
            predictions = shared_structure_output["logits"].argmax(dim=-1)
            accuracy = float((predictions == labels).float().mean().cpu())
            macro_f1_values = []
            for class_id in range(3):
                true_positive = int(((predictions == class_id) & (labels == class_id)).sum().cpu())
                false_positive = int(((predictions == class_id) & (labels != class_id)).sum().cpu())
                false_negative = int(((predictions != class_id) & (labels == class_id)).sum().cpu())
                denominator = 2 * true_positive + false_positive + false_negative
                macro_f1_values.append(
                    (2 * true_positive / denominator) if denominator else 0.0
                )
            if not bool(torch.isfinite(total_loss)):
                raise ValueError("joint evaluation produced a non-finite objective")
            report = {
                "schema_version": 1,
                "model_type": JOINT_MODEL_TYPE,
                "split": split,
                "examples": len(examples),
                "language_loss": float(language_loss.cpu()),
                "structure_loss": float(structure_loss.cpu()),
                "alignment_loss": float(alignment_loss.cpu()),
                "total_loss": float(total_loss.cpu()),
                "structure_accuracy": accuracy,
                "shared_core_used_for_structure_prediction": True,
                "structure_macro_f1": sum(macro_f1_values) / 3.0,
                "predictions": predictions.cpu().tolist(),
                "labels": labels.cpu().tolist(),
                "admission_sha256": batch.admission_sha256,
                "rights_receipt_sha256": batch.rights_sha256,
                "native_preflight_sha256": batch.native_preflight_sha256,
                "rights_preflight_sha256": batch.rights_preflight_sha256,
                "locked_test_used": split == "test",
                "tuning_allowed": split == "validation",
                "gold_generation": False,
            }
    finally:
        language_model.train(was_language_training)
        structure_model.train(was_structure_training)

    if _sha256_file(admission_path) != batch.admission_sha256:
        raise ValueError("evaluation admission file changed during evaluation")
    if _sha256_file(rights_receipts_path) != batch.rights_sha256:
        raise ValueError("evaluation rights receipt file changed during evaluation")
    return report


def _balanced_batch_indices(indices: list[int], batch_size: int) -> list[list[int]]:
    chunks = [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        if len(chunks[-2]) > 2:
            chunks[-1].insert(0, chunks[-2].pop())
        else:
            chunks[-2].extend(chunks.pop())
    if any(len(chunk) < 2 for chunk in chunks):
        raise ValueError("joint contrastive batching cannot create a singleton batch")
    return chunks



def train_joint_epochs(
    *,
    language_model: NativeClassiangLanguageModel,
    structure_model: TorchNativeStructureEncoder,
    train_graph: SymbolGraph,
    validation_graph: SymbolGraph,
    train_examples: Sequence[AdmittedCompositionExample],
    validation_examples: Sequence[AdmittedCompositionExample],
    train_batch: VerifiedJointTextBatch,
    validation_batch: VerifiedJointTextBatch,
    optimizer: torch.optim.Optimizer,
    train_admission_path: str | Path,
    train_rights_receipts_path: str | Path,
    validation_admission_path: str | Path,
    validation_rights_receipts_path: str | Path,
    checkpoint_path: str | Path,
    epochs: int,
    batch_size: int,
    seed: int = 0,
    patience: int | None = None,
    weights: JointLossWeights = JointLossWeights(),
    max_grad_norm: float = 1.0,
    test_graph: SymbolGraph | None = None,
    test_examples: Sequence[AdmittedCompositionExample] | None = None,
    test_batch: VerifiedJointTextBatch | None = None,
    test_admission_path: str | Path | None = None,
    test_rights_receipts_path: str | Path | None = None,
) -> dict:
    """Train on train only and select on validation.

    Locked-test inputs are optional for backwards compatibility. Production CLI
    runs omit them and invoke the sealed evaluator in a separate subprocess only
    after the checkpoint has been written and hashed.
    """
    for name, value, minimum in (
        ("epochs", epochs, 1),
        ("batch_size", batch_size, 2),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if patience is not None and (
        isinstance(patience, bool) or not isinstance(patience, int) or patience < 1
    ):
        raise ValueError("patience must be None or a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    weights.validate()

    test_values = (
        test_graph, test_examples, test_batch,
        test_admission_path, test_rights_receipts_path,
    )
    has_test = all(value is not None for value in test_values)
    if any(value is not None for value in test_values) and not has_test:
        raise ValueError("locked-test arguments must be supplied together or omitted together")

    split_rows = [
        ("train", train_examples, train_batch, train_graph),
        ("validation", validation_examples, validation_batch, validation_graph),
    ]
    if has_test:
        split_rows.append(("test", test_examples, test_batch, test_graph))

    for split, examples, batch, _graph in split_rows:
        if len(examples) < 2 or batch.split != split:
            raise ValueError(f"{split} requires at least two examples and a matching verified batch")
        batch.validate(examples)
        if any(row.receipt.split != split for row in examples):
            raise ValueError(f"{split} examples contain a mismatched admission split")
        if len({row.label.group_id for row in examples}) != len(examples):
            raise ValueError(f"{split} examples contain duplicate adjudicated groups")

    preflight_hashes = {
        (batch.native_preflight_sha256, batch.rights_preflight_sha256)
        for _, _, batch, _ in split_rows
    }
    if len(preflight_hashes) != 1:
        raise ValueError("all supplied split batches must bind the same full preflight snapshots")

    identity_sets = {}
    for attr in ("example_id", "group_id", "source_family"):
        identity_sets[attr] = {
            split: {getattr(row.label, attr) for row in examples}
            for split, examples, _batch, _graph in split_rows
        }
        names = tuple(identity_sets[attr])
        for left_index, left in enumerate(names):
            for right in names[left_index + 1:]:
                if identity_sets[attr][left] & identity_sets[attr][right]:
                    raise ValueError(f"{attr} leakage across {left} and {right} splits")

    graph_families = {
        split: {row.source_family for row in graph.evidence}
        for split, _examples, _batch, graph in split_rows
    }
    graph_split_names = tuple(graph_families)
    for left_index, left in enumerate(graph_split_names):
        for right in graph_split_names[left_index + 1:]:
            if graph_families[left] & graph_families[right]:
                raise ValueError(f"graph source-family leakage across {left} and {right} splits")

    validation_history = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_language_state = None
    best_structure_state = None
    best_optimizer_state = None
    best_trained_examples = 0
    best_step_report = None
    epochs_without_improvement = 0
    total_steps = 0

    for epoch_index in range(epochs):
        indices = list(range(len(train_examples)))
        random.Random(seed + epoch_index).shuffle(indices)
        epoch_steps = []
        for chunk in _balanced_batch_indices(indices, batch_size):
            selected_examples, selected_batch = slice_verified_joint_text_batch(
                train_batch, train_examples, chunk,
            )
            step_report = joint_train_step(
                language_model=language_model,
                structure_model=structure_model,
                graph=train_graph,
                examples=selected_examples,
                batch=selected_batch,
                optimizer=optimizer,
                admission_path=train_admission_path,
                rights_receipts_path=train_rights_receipts_path,
                weights=weights,
                max_grad_norm=max_grad_norm,
            )
            epoch_steps.append(step_report)
            total_steps += 1

        validation_report = evaluate_joint_model(
            language_model=language_model,
            structure_model=structure_model,
            graph=validation_graph,
            examples=validation_examples,
            batch=validation_batch,
            split="validation",
            admission_path=validation_admission_path,
            rights_receipts_path=validation_rights_receipts_path,
            weights=weights,
        )
        validation_history.append({
            "epoch": epoch_index + 1,
            "steps": len(epoch_steps),
            "mean_train_loss": sum(row["total_loss"] for row in epoch_steps) / len(epoch_steps),
            "validation": validation_report,
        })
        if validation_report["total_loss"] < best_validation_loss:
            best_validation_loss = validation_report["total_loss"]
            best_epoch = epoch_index + 1
            best_language_state = copy.deepcopy(language_model.state_dict())
            best_structure_state = copy.deepcopy(structure_model.state_dict())
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())
            best_trained_examples = structure_model.base_encoder.trained_examples
            best_step_report = copy.deepcopy(epoch_steps[-1])
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if patience is not None and epochs_without_improvement >= patience:
            break

    if best_language_state is None or best_structure_state is None or best_optimizer_state is None:
        raise RuntimeError("joint training completed without a finite validation checkpoint")
    language_model.load_state_dict(best_language_state)
    structure_model.load_state_dict(best_structure_state)
    structure_model.sync_to_encoder()
    structure_model.base_encoder.trained_examples = best_trained_examples
    structure_model.base_encoder.epochs = best_epoch
    optimizer.load_state_dict(best_optimizer_state)

    test_report = None
    if has_test:
        test_report = evaluate_joint_model(
            language_model=language_model,
            structure_model=structure_model,
            graph=test_graph,
            examples=test_examples,
            batch=test_batch,
            split="test",
            admission_path=test_admission_path,
            rights_receipts_path=test_rights_receipts_path,
            weights=weights,
        )

    training_report = {
        "schema_version": 1,
        "model_type": JOINT_MODEL_TYPE,
        "seed": seed,
        "epochs_requested": epochs,
        "epochs_completed": len(validation_history),
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "optimizer_steps": total_steps,
        "best_validation_loss": best_validation_loss,
        "validation_history": validation_history,
        "test_evaluation_count": 1 if has_test else 0,
        "test_report": test_report,
        "test_deferred_to_isolated_evaluator": not has_test,
        "locked_test_used_for_model_selection": False,
        "optimizer_state_saved": True,
        "gold_generation": False,
    }
    if best_step_report is None:
        raise RuntimeError("joint training produced no optimizer step")
    save_joint_checkpoint(
        language_model=language_model,
        structure_model=structure_model,
        path=checkpoint_path,
        last_batch_report=best_step_report,
        optimizer=optimizer,
        training_report=training_report,
    )
    return training_report




def load_joint_checkpoint(
    *,
    path: str | Path,
    graph: SymbolGraph | None = None,
    device: str | torch.device = "cpu",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[
    NativeClassiangLanguageModel,
    TorchNativeStructureEncoder,
    torch.optim.Optimizer,
    dict,
]:
    """Restore both native branches and optimizer state.

    The structure encoder is rebuilt from the checkpoint's sealed training
    vocabulary, not from the locked-test graph. An optional graph is validated
    for compatibility with callers that already hold the training graph.
    """
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("model_type") != JOINT_MODEL_TYPE:
        raise ValueError("unsupported joint Classiang checkpoint")
    language_config = NativeLanguageConfig(**payload["language_config"])
    language_model = NativeClassiangLanguageModel(language_config).to(device)
    missing, unexpected = language_model.load_state_dict(payload["language_state_dict"], strict=False)
    legacy_shared_parameters = {
        "shared_structure_classifier.weight", "shared_structure_classifier.bias",
        *(f"blocks.{index}.workspace.hyperedge_projection.weight" for index in range(len(language_model.blocks))),
        *(f"parallel_token_heads.{index}.{suffix}" for index in range(language_model.config.parallel_prediction_horizon) for suffix in ("weight", "bias")),
    }
    if unexpected or not set(missing).issubset(legacy_shared_parameters):
        raise ValueError("joint checkpoint language parameters do not match the native architecture")
    if missing:
        payload.setdefault("checkpoint_migrations", []).append("initialized_shared_structure_classifier")

    from prototype.classiang_native_foundation import NativeStructureEncoder

    encoder_state = payload["structure_encoder"]
    embeddings = encoder_state["embeddings"]
    relation_embeddings = encoder_state["relation_embeddings"]
    role_embeddings = encoder_state["role_embeddings"]
    if (
        not isinstance(embeddings, dict)
        or not isinstance(relation_embeddings, dict)
        or not isinstance(role_embeddings, dict)
        or not embeddings
        or not relation_embeddings
        or not role_embeddings
    ):
        raise ValueError("checkpoint native structure vocabularies are missing or invalid")
    if graph is not None:
        graph.validate(require_reviewed=False)

    encoder = NativeStructureEncoder(
        dimension=encoder_state["dimension"],
        max_order=encoder_state["max_order"],
        vocabulary=tuple(sorted(embeddings)),
        embeddings=embeddings,
        relation_embeddings=relation_embeddings,
        role_embeddings=role_embeddings,
        position_embeddings=encoder_state["position_embeddings"],
        slot_projection=encoder_state["slot_projection"],
        output_weights=encoder_state["output_weights"],
        output_bias=encoder_state["output_bias"],
        minimum_vocabulary_coverage=encoder_state["minimum_vocabulary_coverage"],
        trained_examples=encoder_state.get("trained_examples", 0),
        epochs=encoder_state.get("epochs", 0),
    )
    structure_model = TorchNativeStructureEncoder(
        encoder, output_dimension=language_config.d_model,
    ).to(device)
    structure_model.load_state_dict(payload["structure_state_dict"])
    structure_model.sync_to_encoder()
    optimizer = torch.optim.AdamW(
        list(language_model.parameters()) + list(structure_model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    if payload.get("optimizer_state_dict") is not None and not missing:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    elif payload.get("optimizer_state_dict") is not None and missing:
        payload.setdefault("checkpoint_migrations", []).append("reset_optimizer_for_new_shared_structure_head")
    return language_model, structure_model, optimizer, payload



def save_joint_checkpoint(
    *,
    language_model: NativeClassiangLanguageModel,
    structure_model: TorchNativeStructureEncoder,
    path: str | Path,
    last_batch_report: Mapping,
    optimizer: torch.optim.Optimizer | None = None,
    training_report: Mapping | None = None,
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
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "training_report": dict(training_report or {}),
    }
    torch.save(payload, temporary)
    temporary.replace(target)


def _write_json_atomic(path: str | Path, value: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def _preflight_fingerprint(report: Mapping) -> str:
    """Stable digest of the exact Gold/rights/split snapshot used for this run."""
    keys = (
        "schema_version", "manifest_sha256", "artifact_sha256",
        "rights_receipt_sha256", "rights_admission_sha256",
        "example_count_by_split", "source_family_count_by_split",
        "group_count_by_split", "graph_artifact_roles",
    )
    return _canonical_sha256({key: report.get(key) for key in keys})


def _joint_input_arguments(args) -> dict:
    return {
        "graph_path": args.graph,
        "test_graph_path": args.test_graph,
        "train_labels_path": args.train_labels,
        "validation_labels_path": args.validation_labels,
        "test_labels_path": args.test_labels,
        "train_admission_path": args.train_admission,
        "validation_admission_path": args.validation_admission,
        "test_admission_path": args.test_admission,
        "m1_database": args.m1_database,
        "train_rights_receipts_path": args.train_rights_receipts,
        "validation_rights_receipts_path": args.validation_rights_receipts,
        "test_rights_receipts_path": args.test_rights_receipts,
    }


def _locked_test_receipt_path(checkpoint_path: str | Path, checkpoint_sha256: str) -> Path:
    checkpoint = Path(checkpoint_path)
    return checkpoint.with_name(
        checkpoint.name + ".locked-test-" + checkpoint_sha256[:16] + ".json"
    )


def evaluate_locked_test_from_files(
    *,
    graph_path: str | Path,
    test_graph_path: str | Path,
    train_labels_path: str | Path,
    validation_labels_path: str | Path,
    test_labels_path: str | Path,
    train_admission_path: str | Path,
    validation_admission_path: str | Path,
    test_admission_path: str | Path,
    m1_database: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    expected_preflight_sha256: str,
    evaluation_receipt_path: str | Path,
    device: str = "cpu",
) -> dict:
    """Evaluate the locked test in a separate process after checkpoint sealing."""
    import subprocess

    from prototype.classiang_native_learning import graph_from_json, labels_from_jsonl
    from prototype.classiang_native_operator_model import _run_native_gold_preflight
    from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver

    checkpoint_sha = _sha256_file(checkpoint_path)
    if checkpoint_sha != expected_checkpoint_sha256:
        raise ValueError("joint checkpoint digest differs from the sealed training output")
    expected_receipt = _locked_test_receipt_path(checkpoint_path, checkpoint_sha)
    if Path(evaluation_receipt_path).resolve() != expected_receipt.resolve():
        raise ValueError("locked-test receipt path must be the deterministic checkpoint-bound path")

    # Claim this checkpoint/test pairing before invoking preflight, because
    # native preflight itself resolves locked-test M1 spans. A repeat attempt
    # must fail before it can reopen any locked-test content.
    receipt = Path(evaluation_receipt_path)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    started = {
        "schema_version": 1,
        "status": "started",
        "checkpoint_sha256": checkpoint_sha,
        "preflight_sha256": expected_preflight_sha256,
        "test_evaluation_count": 1,
        "claim_boundary": "A started receipt blocks repeat evaluation even if this process fails.",
    }
    try:
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(started, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
    except FileExistsError as exc:
        raise ValueError("this sealed checkpoint/test pairing already has an evaluation receipt") from exc

    preflight = _run_native_gold_preflight(
        graph_path=graph_path,
        test_graph_path=test_graph_path,
        train_labels_path=train_labels_path,
        validation_labels_path=validation_labels_path,
        test_labels_path=test_labels_path,
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        m1_database=m1_database,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use=STRUCTURE_USE,
    )
    if _preflight_fingerprint(preflight) != expected_preflight_sha256:
        raise ValueError("Gold/rights/split inputs changed after the training preflight")

    test_graph = graph_from_json(test_graph_path)
    test_labels = labels_from_jsonl(test_labels_path)
    # Reconstruct the sealed config before loading M2 text; test bytes are not
    # tokenized using a guessed/default sequence limit.
    language_model, structure_model, _optimizer, payload = load_joint_checkpoint(
        path=checkpoint_path,
        device=device,
    )
    resolver = SQLiteEvidenceRefResolver(m1_database)
    test_examples, test_batch = load_joint_split_from_verified_admission(
        graph=test_graph,
        labels=test_labels,
        admission_path=test_admission_path,
        m1_database=m1_database,
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        m1_resolver=resolver,
        native_preflight_report=preflight,
        max_seq_len=language_model.config.max_seq_len,
        split="test",
    )
    projected_test_graph = project_graph_for_joint_split(
        test_graph, test_examples, split="test",
    )
    test_report = evaluate_joint_model(
        language_model=language_model,
        structure_model=structure_model,
        graph=projected_test_graph,
        examples=test_examples,
        batch=test_batch,
        split="test",
        admission_path=test_admission_path,
        rights_receipts_path=test_rights_receipts_path,
    )
    if _sha256_file(checkpoint_path) != checkpoint_sha:
        raise ValueError("sealed joint checkpoint changed during locked-test evaluation")
    if (
        test_report.get("split") != "test"
        or test_report.get("locked_test_used") is not True
        or test_report.get("gold_generation") is not False
        or payload.get("training_report", {}).get("test_evaluation_count") != 0
    ):
        raise ValueError("locked-test evaluator did not receive a sealed, unevaluated checkpoint")
    result = {
        "schema_version": 1,
        "status": "completed",
        "checkpoint_sha256": checkpoint_sha,
        "preflight_sha256": expected_preflight_sha256,
        "test_evaluation_count": 1,
        "test_report": test_report,
        "test_artifact_sha256": preflight["artifact_sha256"],
        "checkpoint_sealed_before_test_load": True,
        "model_parameters_updated": False,
        "claim_boundary": "This is one isolated evaluation of the checkpoint-bound locked test split.",
    }
    _write_json_atomic(receipt, result)
    return result



def _load_cc0_source_text_initialization(
    *, checkpoint_path: str | Path, report_path: str | Path,
    config: NativeLanguageConfig, device: str,
) -> tuple[NativeClassiangLanguageModel, dict]:
    """Load only a hash-bound CC0 source-text checkpoint for joint fine-tuning.

    The sidecar is provenance metadata, not a cryptographic signature. This
    path rejects CC BY-SA checkpoints so differently licensed cohorts are
    never silently combined in a joint model.
    """
    checkpoint, report_file = Path(checkpoint_path), Path(report_path)
    if not checkpoint.is_file() or not report_file.is_file():
        raise ValueError("source-text checkpoint and its report must both exist")
    report_bytes = report_file.read_bytes()
    try:
        source_report = json.loads(report_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("source-text initialization report must be valid UTF-8 JSON") from exc
    if (
        not isinstance(source_report, dict)
        or source_report.get("format") != "zhouyi-ai.native-classiang-source-text-pretraining-report"
        or source_report.get("schema_version") != 1
        or source_report.get("model_type") != NativeClassiangLanguageModel.model_type
    ):
        raise ValueError("unsupported source-text initialization report")
    if source_report.get("license_cohort") != "CC0-1.0":
        raise ValueError("joint warm-start accepts only an isolated CC0-1.0 source-text checkpoint")
    if source_report.get("semantic_gold_used") is not False or source_report.get("locked_test_loaded") is not False:
        raise ValueError("source-text warm-start report violates non-Gold or locked-test boundaries")
    if (
        not _is_sha256(source_report.get("corpus_manifest_sha256"))
        or not isinstance(source_report.get("source_repository"), str)
        or not source_report.get("source_repository", "").strip()
        or not isinstance(source_report.get("source_commit"), str)
        or not source_report.get("source_commit", "").strip()
    ):
        raise ValueError("source-text warm-start report lacks pinned corpus provenance")
    if (
        source_report.get("attribution_required") is not False
        or source_report.get("share_alike_required") is not False
        or source_report.get("cc_by_sa_cohort_loaded") is not False
    ):
        raise ValueError("CC0 source-text warm-start report contains conflicting license obligations")
    checkpoint_sha = _sha256_file(checkpoint)
    if source_report.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError("source-text checkpoint SHA-256 does not match its report")
    expected_config = {
        "dimension": config.d_model,
        "layers": config.n_layers,
        "slots": config.num_classiang_slots,
        "max_seq_len_bytes": config.max_seq_len,
    }
    source_config = source_report.get("config")
    if not isinstance(source_config, dict) or any(
        source_config.get(key) != value for key, value in expected_config.items()
    ):
        raise ValueError("source-text checkpoint dimensions must exactly match joint training configuration")
    if (
        source_config.get("parallel_prediction_horizon") != config.parallel_prediction_horizon
        or source_config.get("stateful_stream_training") is not True
        or source_config.get("training_objective") != "next_byte_ce+0.25*parallel_span_ce"
    ):
        raise ValueError("source-text checkpoint was not trained with the expected stateful parallel objective")
    model = load_native_language_checkpoint(checkpoint, map_location=device)
    if model.config != config:
        raise ValueError("source-text checkpoint model config differs from joint training configuration")
    return model, {
        "enabled": True,
        "checkpoint_sha256": checkpoint_sha,
        "source_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "license_cohort": source_report["license_cohort"],
        "corpus_manifest_sha256": source_report.get("corpus_manifest_sha256"),
        "source_repository": source_report.get("source_repository"),
        "source_commit": source_report.get("source_commit"),
        "attribution_required": source_report.get("attribution_required") is True,
        "share_alike_required": source_report.get("share_alike_required") is True,
        "semantic_gold_used": False,
        "locked_test_loaded": False,
        "claim_boundary": "CC0 byte-LM initialization only; joint M19/M1/M2 training still requires its independent dual-purpose rights preflight.",
    }



def run_joint_training_from_files(
    *,
    graph_path: str | Path,
    test_graph_path: str | Path,
    train_labels_path: str | Path,
    validation_labels_path: str | Path,
    test_labels_path: str | Path,
    train_admission_path: str | Path,
    validation_admission_path: str | Path,
    test_admission_path: str | Path,
    m1_database: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    epochs: int = 50,
    batch_size: int = 8,
    seed: int = 17,
    patience: int = 8,
    d_model: int = 128,
    n_layers: int = 2,
    num_classiang_slots: int = 16,
    max_seq_len: int = 512,
    structure_dimension: int = 32,
    max_order: int = 8,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    language_loss_weight: float = 1.0,
    structure_loss_weight: float = 1.0,
    alignment_loss_weight: float = 0.25,
    max_grad_norm: float = 1.0,
    device: str = "cpu",
    initial_language_checkpoint_path: str | Path | None = None,
    initial_language_report_path: str | Path | None = None,
) -> dict:
    """Run verified train/validation learning, then spawn the locked-test evaluator."""
    import subprocess
    import sys

    from prototype.classiang_native_learning import graph_from_json, labels_from_jsonl
    from prototype.classiang_native_operator_model import _run_native_gold_preflight
    from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver

    if device not in {"cpu", "cuda", "auto"}:
        raise ValueError("device must be cpu, cuda, or auto")
    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto"
        else device
    )
    if selected_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if (
        isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1
        or isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2
        or isinstance(max_order, bool) or not isinstance(max_order, int) or max_order < 2
        or isinstance(structure_dimension, bool) or not isinstance(structure_dimension, int) or structure_dimension < 2
    ):
        raise ValueError("epochs, batch size, max order, and structure dimension are invalid")
    config = NativeLanguageConfig(
        d_model=d_model,
        n_layers=n_layers,
        num_classiang_slots=num_classiang_slots,
        max_seq_len=max_seq_len,
    )
    weights = JointLossWeights(
        language=language_loss_weight,
        structure=structure_loss_weight,
        alignment=alignment_loss_weight,
    )
    weights.validate()
    if (
        not math.isfinite(learning_rate) or learning_rate <= 0
        or not math.isfinite(weight_decay) or weight_decay < 0
        or not math.isfinite(max_grad_norm) or max_grad_norm <= 0
    ):
        raise ValueError("optimizer and gradient parameters must be finite and in range")

    input_paths = (
        graph_path, test_graph_path, train_labels_path, validation_labels_path,
        test_labels_path, train_admission_path, validation_admission_path,
        test_admission_path, m1_database, train_rights_receipts_path,
        validation_rights_receipts_path, test_rights_receipts_path,
    )
    resolved_inputs = {Path(path).resolve() for path in input_paths}
    if len(resolved_inputs) != len(input_paths):
        raise ValueError("joint training input artifacts must use distinct paths")
    if (
        Path(checkpoint_path).resolve() in resolved_inputs
        or Path(report_path).resolve() in resolved_inputs
        or Path(checkpoint_path).resolve() == Path(report_path).resolve()
    ):
        raise ValueError("checkpoint/report outputs must not overwrite inputs or each other")

    preflight = _run_native_gold_preflight(
        graph_path=graph_path,
        test_graph_path=test_graph_path,
        train_labels_path=train_labels_path,
        validation_labels_path=validation_labels_path,
        test_labels_path=test_labels_path,
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        m1_database=m1_database,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use=STRUCTURE_USE,
    )

    # The training process deliberately opens only train/validation labels,
    # admissions, M1 spans and graph data. Locked-test content stays in the
    # isolated evaluator process after the best checkpoint is sealed.
    graph = graph_from_json(graph_path)
    train_labels = labels_from_jsonl(train_labels_path)
    validation_labels = labels_from_jsonl(validation_labels_path)
    resolver = SQLiteEvidenceRefResolver(m1_database)
    shared_loader_args = {
        "m1_database": m1_database,
        "train_admission_path": train_admission_path,
        "validation_admission_path": validation_admission_path,
        "test_admission_path": test_admission_path,
        "train_rights_receipts_path": train_rights_receipts_path,
        "validation_rights_receipts_path": validation_rights_receipts_path,
        "test_rights_receipts_path": test_rights_receipts_path,
        "m1_resolver": resolver,
        "native_preflight_report": preflight,
        "max_seq_len": max_seq_len,
    }
    train_examples, train_batch = load_joint_split_from_verified_admission(
        graph=graph, labels=train_labels, admission_path=train_admission_path,
        split="train", **shared_loader_args,
    )
    validation_examples, validation_batch = load_joint_split_from_verified_admission(
        graph=graph, labels=validation_labels, admission_path=validation_admission_path,
        split="validation", **shared_loader_args,
    )
    train_graph = project_graph_for_joint_split(graph, train_examples, split="train")
    validation_graph = project_graph_for_joint_split(
        graph, validation_examples, split="validation",
    )
    train_context_values = sorted({
        value for example in train_examples for value in example.context
    })

    torch.manual_seed(seed)
    encoder = NativeStructureEncoder.initialize(
        train_graph,
        dimension=structure_dimension,
        max_order=max_order,
        seed=seed,
        context_values=train_context_values,
    )
    if (initial_language_checkpoint_path is None) != (initial_language_report_path is None):
        raise ValueError("initial language checkpoint and report must be supplied together")
    if initial_language_checkpoint_path is None:
        language_model = NativeClassiangLanguageModel(config).to(selected_device)
        language_initialization = {"enabled": False}
    else:
        if Path(initial_language_checkpoint_path).resolve() == Path(checkpoint_path).resolve():
            raise ValueError("initial language checkpoint cannot be overwritten by the joint output")
        language_model, language_initialization = _load_cc0_source_text_initialization(
            checkpoint_path=initial_language_checkpoint_path,
            report_path=initial_language_report_path,
            config=config,
            device=selected_device,
        )
        language_model = language_model.to(selected_device)
    structure_model = TorchNativeStructureEncoder(
        encoder, output_dimension=config.d_model,
    ).to(selected_device)
    optimizer = torch.optim.AdamW(
        list(language_model.parameters()) + list(structure_model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    training_report = train_joint_epochs(
        language_model=language_model,
        structure_model=structure_model,
        train_graph=train_graph,
        validation_graph=validation_graph,
        train_examples=train_examples,
        validation_examples=validation_examples,
        train_batch=train_batch,
        validation_batch=validation_batch,
        optimizer=optimizer,
        train_admission_path=train_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_admission_path=validation_admission_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        checkpoint_path=checkpoint_path,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        patience=patience,
        weights=weights,
        max_grad_norm=max_grad_norm,
    )
    checkpoint_sha = _sha256_file(checkpoint_path)
    preflight_sha = _preflight_fingerprint(preflight)
    evaluation_receipt = _locked_test_receipt_path(checkpoint_path, checkpoint_sha)
    report = {
        "schema_version": 1,
        "status": "training_completed_locked_test_pending",
        "model_type": JOINT_MODEL_TYPE,
        "device": selected_device,
        "architecture": {
            "language": asdict(config),
            "structure_dimension": structure_dimension,
            "max_order": max_order,
        },
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "patience": patience,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "loss_weights": asdict(weights),
            "max_grad_norm": max_grad_norm,
        },
        "language_initialization": language_initialization,
        "training": training_report,
        "preflight_sha256": preflight_sha,
        "preflight": {
            "example_count_by_split": preflight["example_count_by_split"],
            "source_family_count_by_split": preflight["source_family_count_by_split"],
            "group_count_by_split": preflight["group_count_by_split"],
            "rights_receipt_ids": preflight["rights_receipt_ids"],
            "graph_artifact_roles": preflight["graph_artifact_roles"],
        },
        "input_artifact_sha256": preflight["artifact_sha256"],
        "checkpoint_path": str(Path(checkpoint_path)),
        "checkpoint_sha256": checkpoint_sha,
        "locked_test_evaluation": {
            "status": "pending",
            "evaluation_count": 0,
            "receipt_path": str(evaluation_receipt),
            "evaluator_process": "prototype.classiang_native_joint evaluate",
        },
        "scientific_claim_boundary": (
            "The command accepts only M19-adjudicated Gold with M1/M2 byte verification "
            "and separate training-purpose rights receipts; metrics still require multi-seed "
            "and independent source-family scientific evaluation."
        ),
    }
    _write_json_atomic(report_path, report)

    command = [
        sys.executable, "-m", "prototype.classiang_native_joint", "evaluate",
        "--graph", str(graph_path),
        "--test-graph", str(test_graph_path),
        "--train-labels", str(train_labels_path),
        "--validation-labels", str(validation_labels_path),
        "--test-labels", str(test_labels_path),
        "--train-admission", str(train_admission_path),
        "--validation-admission", str(validation_admission_path),
        "--test-admission", str(test_admission_path),
        "--m1-database", str(m1_database),
        "--train-rights-receipts", str(train_rights_receipts_path),
        "--validation-rights-receipts", str(validation_rights_receipts_path),
        "--test-rights-receipts", str(test_rights_receipts_path),
        "--checkpoint", str(checkpoint_path),
        "--expected-checkpoint-sha256", checkpoint_sha,
        "--expected-preflight-sha256", preflight_sha,
        "--evaluation-receipt", str(evaluation_receipt),
        "--device", selected_device,
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        report["status"] = "training_completed_locked_test_failed"
        report["locked_test_evaluation"]["status"] = "failed"
        report["locked_test_evaluation"]["error"] = (
            completed.stderr.strip() or completed.stdout.strip()
        )
        _write_json_atomic(report_path, report)
        raise RuntimeError(
            "joint training completed and checkpoint is sealed, but isolated locked-test "
            f"evaluation failed: {report['locked_test_evaluation']['error']}"
        )
    try:
        locked_test_result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        report["status"] = "training_completed_locked_test_failed"
        report["locked_test_evaluation"]["status"] = "invalid_evaluator_output"
        _write_json_atomic(report_path, report)
        raise RuntimeError("isolated locked-test evaluator returned invalid JSON") from exc
    if (
        locked_test_result.get("status") != "completed"
        or locked_test_result.get("test_evaluation_count") != 1
        or locked_test_result.get("checkpoint_sha256") != checkpoint_sha
        or locked_test_result.get("preflight_sha256") != preflight_sha
    ):
        raise RuntimeError("isolated locked-test evaluator returned an invalid sealed report")
    report["status"] = "completed"
    if not Path(evaluation_receipt).is_file():
        raise RuntimeError("isolated evaluator did not persist its checkpoint-bound receipt")
    persisted_receipt = json.loads(Path(evaluation_receipt).read_text(encoding="utf-8"))
    if (
        persisted_receipt.get("status") != "completed"
        or persisted_receipt.get("checkpoint_sha256") != checkpoint_sha
        or persisted_receipt.get("test_evaluation_count") != 1
    ):
        raise RuntimeError("isolated evaluator receipt is missing or does not match the sealed checkpoint")
    report["locked_test_evaluation"] = {
        "status": "completed",
        "evaluation_count": 1,
        "receipt_path": str(evaluation_receipt),
        "result": locked_test_result,
    }
    report["checkpoint_sha256_after_locked_test"] = _sha256_file(checkpoint_path)
    if report["checkpoint_sha256_after_locked_test"] != checkpoint_sha:
        raise RuntimeError("checkpoint changed after the locked-test evaluation")
    _write_json_atomic(report_path, report)
    return report


def _add_common_input_arguments(parser) -> None:
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--test-graph", required=True, type=Path)
    parser.add_argument("--train-labels", required=True, type=Path)
    parser.add_argument("--validation-labels", required=True, type=Path)
    parser.add_argument("--test-labels", required=True, type=Path)
    parser.add_argument("--train-admission", required=True, type=Path)
    parser.add_argument("--validation-admission", required=True, type=Path)
    parser.add_argument("--test-admission", required=True, type=Path)
    parser.add_argument("--m1-database", required=True, type=Path)
    parser.add_argument("--train-rights-receipts", required=True, type=Path)
    parser.add_argument("--validation-rights-receipts", required=True, type=Path)
    parser.add_argument("--test-rights-receipts", required=True, type=Path)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Train the native Zhouyi-AI/Classiang model from verified M19/M1/M2 Gold."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train, select on validation, then evaluate locked test once")
    _add_common_input_arguments(train)
    train.add_argument("--checkpoint", type=Path, default=Path("artifacts/classiang-native-joint.pt"))
    train.add_argument("--report", type=Path, default=Path("artifacts/classiang-native-joint-report.json"))
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--initial-language-checkpoint", type=Path, default=None,
                       help="optional hash-verified CC0 source-text pretraining checkpoint")
    train.add_argument("--initial-language-report", type=Path, default=None,
                       help="matching source-text pretraining report; required with checkpoint")
    train.add_argument("--d-model", type=int, default=128)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--slots", type=int, default=16)
    train.add_argument("--max-seq-len", type=int, default=512)
    train.add_argument("--structure-dimension", type=int, default=32)
    train.add_argument("--max-order", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--language-loss-weight", type=float, default=1.0)
    train.add_argument("--structure-loss-weight", type=float, default=1.0)
    train.add_argument("--alignment-loss-weight", type=float, default=0.25)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")

    evaluate = commands.add_parser("evaluate", help=argparse.SUPPRESS)
    _add_common_input_arguments(evaluate)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--expected-checkpoint-sha256", required=True)
    evaluate.add_argument("--expected-preflight-sha256", required=True)
    evaluate.add_argument("--evaluation-receipt", required=True, type=Path)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        result = evaluate_locked_test_from_files(
            **_joint_input_arguments(args),
            checkpoint_path=args.checkpoint,
            expected_checkpoint_sha256=args.expected_checkpoint_sha256,
            expected_preflight_sha256=args.expected_preflight_sha256,
            evaluation_receipt_path=args.evaluation_receipt,
            device=args.device,
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0

    result = run_joint_training_from_files(
        **_joint_input_arguments(args),
        checkpoint_path=args.checkpoint,
        report_path=args.report,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        patience=args.patience,
        d_model=args.d_model,
        n_layers=args.layers,
        num_classiang_slots=args.slots,
        max_seq_len=args.max_seq_len,
        structure_dimension=args.structure_dimension,
        max_order=args.max_order,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        language_loss_weight=args.language_loss_weight,
        structure_loss_weight=args.structure_loss_weight,
        alignment_loss_weight=args.alignment_loss_weight,
        max_grad_norm=args.max_grad_norm,
        device=args.device,
        initial_language_checkpoint_path=args.initial_language_checkpoint,
        initial_language_report_path=args.initial_language_report,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
