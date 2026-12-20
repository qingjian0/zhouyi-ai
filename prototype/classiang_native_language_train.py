"""M19/M1/M2-gated trainer for the native UTF-8 byte language model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Iterable, Sequence

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

from prototype.classiang_native_language import (
    PAD_ID, NativeClassiangLanguageModel, NativeLanguageConfig,
    causal_language_loss, encode_utf8_bytes, load_native_language_checkpoint,
    save_native_language_checkpoint,
)
from prototype.anc_omega_classiang import (
    ANCClassiangConfig, ANCClassiangLanguageModel,
    load_anc_classiang_checkpoint, save_anc_classiang_checkpoint,
)
from prototype.classiang_native_learning import graph_from_json, labels_from_jsonl
from prototype.classiang_native_admission import _m2_record_from_json
from prototype.classiang_native_operator_model import (
    _run_native_gold_preflight, build_examples_from_verified_admission,
)
from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.observation_contract import EvidenceRef
from prototype.training_rights_receipts import (
    verify_training_rights_for_admission_file,
    run_training_rights_preflight,
)


@dataclass(frozen=True)
class AdmittedTextSpan:
    reference: EvidenceRef
    byte_start: int
    byte_end: int
    span_sha256: str


def iter_token_windows(text: str, *, max_seq_len: int) -> Iterable[list[int]]:
    """Overlapping windows preserve every adjacent next-byte prediction target."""
    if not isinstance(text, str) or not text:
        raise ValueError("admitted source text must be non-empty UTF-8 text")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2:
        raise ValueError("max_seq_len must be an integer >= 2")
    ids = encode_utf8_bytes(text)
    start = 0
    while start < len(ids) - 1:
        window = ids[start:start + max_seq_len]
        if len(window) < 2:
            break
        yield window
        if start + max_seq_len >= len(ids):
            break
        start += max_seq_len - 1


def collate_token_windows(windows: Sequence[Sequence[int]]) -> torch.Tensor:
    if not windows or any(len(row) < 2 for row in windows):
        raise ValueError("a batch requires non-empty windows with at least two IDs")
    width = max(map(len, windows))
    batch = torch.full((len(windows), width), PAD_ID, dtype=torch.long)
    for index, row in enumerate(windows):
        batch[index, :len(row)] = torch.tensor(row, dtype=torch.long)
    return batch


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_rights_for_admission_file(
    *, admission_path: str | Path, rights_receipts_path: str | Path, split: str,
    required_use: str = "native_language_model_training",
) -> dict:
    """Compatibility wrapper over the shared native Gold rights verifier."""
    return verify_training_rights_for_admission_file(
        admission_path=admission_path,
        rights_receipts_path=rights_receipts_path,
        split=split,
        required_use=required_use,
    )


def _run_rights_preflight(
    *, train_admission_path, validation_admission_path, test_admission_path,
    train_rights_receipts_path, validation_rights_receipts_path, test_rights_receipts_path,
    required_use: str = "native_language_model_training",
) -> dict:
    """Use the shared isolated rights gate before M1/M2 text preflight."""
    return run_training_rights_preflight(
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use=required_use,
    )

def _load_admitted_text_spans(
    *, graph_path: str | Path, labels_path: str | Path,
    admission_path: str | Path, rights_receipts_path: str | Path,
    m1_database: str | Path, split: str,
    expected_admission_sha256: str | None = None,
    expected_rights_sha256: str | None = None,
) -> tuple[tuple[AdmittedTextSpan, ...], tuple[str, ...], int, tuple[str, ...]]:
    """Return exact M2 Gold spans only after live M19/M2/M1 admission succeeds."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    rights_result = _verify_rights_for_admission_file(
        admission_path=admission_path, rights_receipts_path=rights_receipts_path,
        split=split,
        required_use="native_language_model_training",
    )
    if (expected_admission_sha256 is not None
            and rights_result["admission_file_sha256"] != expected_admission_sha256):
        raise ValueError(f"{split} admission differs from the sealed rights-checked snapshot")
    if (expected_rights_sha256 is not None
            and rights_result["rights_file_sha256"] != expected_rights_sha256):
        raise ValueError(f"{split} rights receipts differ from the sealed verified snapshot")
    if _sha256_file(admission_path) != rights_result["admission_file_sha256"]:
        raise ValueError(f"{split} admission changed after source-rights verification")
    graph = graph_from_json(graph_path)
    labels = labels_from_jsonl(labels_path)
    examples = build_examples_from_verified_admission(
        graph=graph, labels=labels, admission_path=admission_path,
        m1_database=m1_database, split=split,
    )
    if not examples:
        raise ValueError(f"{split} admitted language corpus is empty")
    bundles = {}
    for number, line in enumerate(Path(admission_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        bundle = json.loads(line)
        example_id = bundle.get("example_id") if isinstance(bundle, dict) else None
        if not isinstance(example_id, str) or example_id in bundles:
            raise ValueError(f"invalid or duplicate {split} admission bundle at line {number}")
        bundles[example_id] = bundle
    spans: dict[tuple[str, str, int, int], AdmittedTextSpan] = {}
    families = set()
    for example in examples:
        bundle = bundles.get(example.label.example_id)
        if bundle is None or not isinstance(bundle.get("m2"), dict):
            raise ValueError(f"missing M2 record for {example.label.example_id}")
        record = _m2_record_from_json(bundle["m2"])
        if record.split.value != split:
            raise ValueError(f"M2 split mismatch for {example.label.example_id}")
        if not record.evidence_refs or not record.gold_evidence_spans:
            raise ValueError(f"M2 record lacks byte-exact evidence spans: {example.label.example_id}")
        families.add(example.label.source_family)
        for span in record.gold_evidence_spans:
            reference = span.evidence_ref
            key = (reference.document_id, reference.chunk_id, span.byte_start, span.byte_end)
            row = AdmittedTextSpan(reference, span.byte_start, span.byte_end, span.span_sha256)
            previous = spans.setdefault(key, row)
            if previous != row:
                raise ValueError(f"conflicting M2 span identity for {key}")
    ordered = tuple(spans[key] for key in sorted(spans))
    if not ordered:
        raise ValueError(f"{split} contains no byte-exact M2 text spans")
    if _sha256_file(admission_path) != rights_result["admission_file_sha256"]:
        raise ValueError(f"{split} admission changed while M2 text spans were loaded")
    if _sha256_file(rights_receipts_path) != rights_result["rights_file_sha256"]:
        raise ValueError(f"{split} rights receipts changed while M2 text spans were loaded")
    return ordered, tuple(sorted(families)), len(examples), tuple(
        rights_result["receipt_ids"]
    )


def _batches(spans, resolver, *, max_seq_len, batch_size, seed, epoch):
    grouped: dict[EvidenceRef, list[AdmittedTextSpan]] = {}
    for span in spans:
        grouped.setdefault(span.reference, []).append(span)
    references = list(grouped)
    random.Random(seed + epoch).shuffle(references)
    pending = []
    for reference in references:
        resolved = resolver.resolve(reference)
        if resolved.reference != reference:
            raise ValueError("M1 resolver returned a different EvidenceRef")
        raw = resolved.text.encode("utf-8")
        ordered_spans = sorted(grouped[reference], key=lambda row: (row.byte_start, row.byte_end))
        for span in ordered_spans:
            start = span.byte_start - reference.byte_start
            end = span.byte_end - reference.byte_start
            if start < 0 or end <= start or end > len(raw):
                raise ValueError("M2 byte span is outside its resolved M1 chunk")
            payload = raw[start:end]
            if hashlib.sha256(payload).hexdigest() != span.span_sha256:
                raise ValueError("M2 byte-span digest changed after admission")
            text = payload.decode("utf-8", errors="strict")
            for window in iter_token_windows(text, max_seq_len=max_seq_len):
                pending.append(window)
                if len(pending) == batch_size:
                    yield collate_token_windows(pending)
                    pending = []
    if pending:
        yield collate_token_windows(pending)


def _evaluate(model, spans, resolver, *, max_seq_len, batch_size):
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    targets = 0
    windows = 0
    try:
        with torch.no_grad():
            for batch in _batches(spans, resolver, max_seq_len=max_seq_len,
                                  batch_size=batch_size, seed=0, epoch=0):
                loss = causal_language_loss(model(batch)["logits"], batch)
                count = int((batch[:, 1:] != PAD_ID).sum().item())
                loss_sum += float(loss.item()) * count
                targets += count
                windows += batch.shape[0]
    finally:
        model.train(was_training)
    if not targets:
        raise ValueError("evaluation produced no next-byte targets")
    mean = loss_sum / targets
    return {"mean_next_byte_cross_entropy": mean,
            "perplexity": math.exp(min(mean, 30.0)),
            "target_byte_count": targets, "window_count": windows,
            "m2_span_count": len(spans)}


def evaluate_locked_test(
    *, test_graph, test_labels, test_admission, test_rights_receipts,
    m1_database, checkpoint, expected_checkpoint_sha256,
    expected_test_graph_sha256, expected_test_labels_sha256,
    expected_test_admission_sha256, expected_test_rights_sha256,
    max_seq_len=512, batch_size=8, architecture="gru",
    anc_alpha=0.5, anc_max_iterations=96, anc_tolerance=1e-5,
):
    expected = {
        "checkpoint": (checkpoint, expected_checkpoint_sha256),
        "test_graph": (test_graph, expected_test_graph_sha256),
        "test_labels": (test_labels, expected_test_labels_sha256),
        "test_admission": (test_admission, expected_test_admission_sha256),
        "test_rights_receipts": (test_rights_receipts, expected_test_rights_sha256),
    }
    for name, (path, digest) in expected.items():
        if _sha256_file(path) != digest:
            raise ValueError(f"{name} digest mismatch before locked evaluation")
    spans, families, examples, rights_ids = _load_admitted_text_spans(
        graph_path=test_graph, labels_path=test_labels,
        admission_path=test_admission, rights_receipts_path=test_rights_receipts,
        m1_database=m1_database, split="test",
        expected_admission_sha256=expected_test_admission_sha256,
        expected_rights_sha256=expected_test_rights_sha256,
    )
    if architecture == "gru":
        model = load_native_language_checkpoint(checkpoint)
    elif architecture == "anc_omega":
        model = load_anc_classiang_checkpoint(checkpoint)
        if (model.anc_config.alpha != anc_alpha
                or model.anc_config.max_iterations != anc_max_iterations
                or model.anc_config.tolerance != anc_tolerance):
            raise ValueError("ANC evaluator configuration differs from the sealed training run")
    else:
        raise ValueError("unknown native language architecture")
    if model.config.max_seq_len != max_seq_len:
        raise ValueError("locked evaluator sequence length differs from checkpoint")
    metrics = _evaluate(model, spans, SQLiteEvidenceRefResolver(m1_database),
                        max_seq_len=max_seq_len, batch_size=batch_size)
    for name, (path, digest) in expected.items():
        if _sha256_file(path) != digest:
            raise ValueError(f"{name} changed during locked evaluation")
    return {
        "evaluation_split": "M2_test", "test_examples": examples,
        "test_source_families": list(families), "test_m2_spans": len(spans),
        "checkpoint_sha256": expected_checkpoint_sha256,
        "test_graph_sha256": expected_test_graph_sha256,
        "test_labels_sha256": expected_test_labels_sha256,
        "test_admission_sha256": expected_test_admission_sha256,
        "test_rights_required_use": "native_language_model_training",
        "test_rights_receipts_sha256": expected_test_rights_sha256,
        "test_rights_admission_sha256": expected_test_admission_sha256,
        "test_rights_receipt_ids": list(rights_ids),
        "checkpoint_sealed_before_test_load": True,
        "model_parameters_updated": False, "metrics": metrics,
    }


def train_native_language_from_verified_gold(
    *, graph_path, test_graph_path, train_labels_path, validation_labels_path,
    test_labels_path, train_admission_path, validation_admission_path,
    test_admission_path, train_rights_receipts_path,
    validation_rights_receipts_path, test_rights_receipts_path,
    m1_database, checkpoint_path, report_path,
    dimension=128, layers=2, slots=16, max_seq_len=512, batch_size=8,
    epochs=3, learning_rate=2e-4, weight_decay=0.01, seed=17,
    architecture="gru", anc_alpha=0.5, anc_max_iterations=96, anc_tolerance=1e-5,
):
    if min(dimension, layers, slots, batch_size, epochs) < 1 or max_seq_len < 2:
        raise ValueError("invalid model dimensions, sequence length, batch size or epochs")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("invalid learning rate or weight decay")
    if Path(checkpoint_path).resolve() == Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")
    rights_preflight = _run_rights_preflight(
        train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use="native_language_model_training",
    )
    rights_hashes = rights_preflight["rights_file_sha256"]
    preflight = _run_native_gold_preflight(
        graph_path=graph_path, test_graph_path=test_graph_path,
        train_labels_path=train_labels_path, validation_labels_path=validation_labels_path,
        test_labels_path=test_labels_path, train_admission_path=train_admission_path,
        validation_admission_path=validation_admission_path,
        test_admission_path=test_admission_path,
        train_rights_receipts_path=train_rights_receipts_path,
        validation_rights_receipts_path=validation_rights_receipts_path,
        test_rights_receipts_path=test_rights_receipts_path,
        required_use="native_language_model_training",
        m1_database=m1_database,
    )
    hashes = preflight["artifact_sha256"]
    if rights_hashes != preflight["rights_receipt_sha256"]:
        raise ValueError("rights receipt files changed between language and M1/M2 preflights")
    if rights_preflight["admission_file_sha256"] != preflight["rights_admission_sha256"]:
        raise ValueError("M2 admission files changed between language rights and M1/M2 preflights")
    if rights_hashes != {
        "train": _sha256_file(train_rights_receipts_path),
        "validation": _sha256_file(validation_rights_receipts_path),
        "test": _sha256_file(test_rights_receipts_path),
    }:
        raise ValueError("rights receipt files changed after isolated rights preflight")
    if rights_preflight["admission_file_sha256"] != {
        "train": _sha256_file(train_admission_path),
        "validation": _sha256_file(validation_admission_path),
        "test": _sha256_file(test_admission_path),
    }:
        raise ValueError("M2 admission files changed after isolated rights preflight")
    rights_hashes = {
        "train_rights_receipts": rights_hashes["train"],
        "validation_rights_receipts": rights_hashes["validation"],
        "test_rights_receipts": rights_hashes["test"],
    }
    rights_admission_hashes = {
        "train_admission": preflight["rights_admission_sha256"]["train"],
        "validation_admission": preflight["rights_admission_sha256"]["validation"],
        "test_admission": preflight["rights_admission_sha256"]["test"],
    }
    for name, path in (
        ("graph", graph_path), ("train_labels", train_labels_path),
        ("validation_labels", validation_labels_path),
        ("train_admission", train_admission_path),
        ("validation_admission", validation_admission_path),
    ):
        if _sha256_file(path) != hashes[name]:
            raise ValueError(f"{name} changed after Gold preflight")
    train_spans, train_families, train_count, train_rights_ids = _load_admitted_text_spans(
        graph_path=graph_path, labels_path=train_labels_path,
        admission_path=train_admission_path, rights_receipts_path=train_rights_receipts_path,
        m1_database=m1_database, split="train",
        expected_admission_sha256=hashes["train_admission"],
        expected_rights_sha256=rights_hashes["train_rights_receipts"],
    )
    dev_spans, dev_families, dev_count, validation_rights_ids = _load_admitted_text_spans(
        graph_path=graph_path, labels_path=validation_labels_path,
        admission_path=validation_admission_path,
        rights_receipts_path=validation_rights_receipts_path,
        m1_database=m1_database, split="validation",
        expected_admission_sha256=hashes["validation_admission"],
        expected_rights_sha256=rights_hashes["validation_rights_receipts"],
    )
    if set(train_families) & set(dev_families):
        raise ValueError("source-family leakage across language train/dev")
    for name, path in (
        ("graph", graph_path), ("train_labels", train_labels_path),
        ("validation_labels", validation_labels_path),
        ("train_admission", train_admission_path),
        ("validation_admission", validation_admission_path),
    ):
        if _sha256_file(path) != hashes[name]:
            raise ValueError(f"{name} changed while language data were admitted")
    for name, path in (
        ("train_rights_receipts", train_rights_receipts_path),
        ("validation_rights_receipts", validation_rights_receipts_path),
    ):
        if _sha256_file(path) != rights_hashes[name]:
            raise ValueError(f"{name} changed while language data were admitted")
    for name, path in (
        ("train_admission", train_admission_path),
        ("validation_admission", validation_admission_path),
    ):
        if _sha256_file(path) != hashes[name] or hashes[name] != rights_admission_hashes[name]:
            raise ValueError(f"{name} changed between rights verification and language data admission")

    torch.manual_seed(seed)
    random.seed(seed)
    native_config = NativeLanguageConfig(
        d_model=dimension, n_layers=layers, num_classiang_slots=slots,
        max_seq_len=max_seq_len,
    )
    if architecture == "gru":
        model = NativeClassiangLanguageModel(native_config)
    elif architecture == "anc_omega":
        model = ANCClassiangLanguageModel(ANCClassiangConfig(
            native=native_config, alpha=anc_alpha,
            max_iterations=anc_max_iterations, tolerance=anc_tolerance,
        ))
    else:
        raise ValueError("architecture must be gru or anc_omega")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    resolver = SQLiteEvidenceRefResolver(m1_database)
    epoch_metrics = []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        target_count = 0
        window_count = 0
        for batch in _batches(train_spans, resolver, max_seq_len=max_seq_len,
                              batch_size=batch_size, seed=seed, epoch=epoch):
            optimizer.zero_grad(set_to_none=True)
            loss = causal_language_loss(model(batch)["logits"], batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite native language loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count = int((batch[:, 1:] != PAD_ID).sum().item())
            loss_sum += float(loss.detach().item()) * count
            target_count += count
            window_count += batch.shape[0]
        if not target_count:
            raise ValueError("native language training produced no next-byte targets")
        epoch_metrics.append({"epoch": epoch + 1,
                              "train_cross_entropy": loss_sum / target_count,
                              "train_target_bytes": target_count,
                              "train_windows": window_count})
    dev_metrics = _evaluate(model, dev_spans, resolver,
                            max_seq_len=max_seq_len, batch_size=batch_size)
    if architecture == "gru":
        save_native_language_checkpoint(model, checkpoint_path)
    else:
        save_anc_classiang_checkpoint(model, checkpoint_path)
    checkpoint_digest = _sha256_file(checkpoint_path)
    command = [
        sys.executable, "-m", "prototype.classiang_native_language_train", "evaluate",
        "--test-graph", str(test_graph_path), "--test-labels", str(test_labels_path),
        "--test-admission", str(test_admission_path),
        "--test-rights-receipts", str(test_rights_receipts_path),
        "--expected-test-rights-sha256", rights_hashes["test_rights_receipts"],
        "--m1-database", str(m1_database),
        "--checkpoint", str(checkpoint_path),
        "--expected-checkpoint-sha256", checkpoint_digest,
        "--expected-test-graph-sha256", hashes["test_graph"],
        "--expected-test-labels-sha256", hashes["test_labels"],
        "--expected-test-admission-sha256", hashes["test_admission"],
        "--max-seq-len", str(max_seq_len), "--batch-size", str(batch_size),
        "--architecture", architecture, "--anc-alpha", str(anc_alpha),
        "--anc-max-iterations", str(anc_max_iterations),
        "--anc-tolerance", str(anc_tolerance),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("isolated locked-test evaluator failed: " +
                           (result.stderr.strip() or result.stdout.strip()))
    test_report = json.loads(result.stdout)
    if (test_report.get("test_rights_required_use") != "native_language_model_training"
            or test_report.get("test_rights_receipts_sha256") != rights_hashes["test_rights_receipts"]
            or test_report.get("test_rights_admission_sha256") != rights_admission_hashes["test_admission"]):
        raise RuntimeError("locked-test evaluator did not attest the sealed language rights snapshots")
    report = {
        "format": "zhouyi-ai.native-classiang-language-training-report",
        "schema_version": 1, "model_type": model.model_type,
        "architecture": model.architecture, "seed": seed,
        "config": {"architecture": architecture, "dimension": dimension, "layers": layers, "slots": slots,
                   "anc_alpha": anc_alpha, "anc_max_iterations": anc_max_iterations,
                   "anc_tolerance": anc_tolerance,
                   "anc_scale_strides": list(model.anc_config.scale_strides) if architecture == "anc_omega" else [],
                   "max_seq_len_bytes": max_seq_len, "batch_size": batch_size,
                   "epochs": epochs, "learning_rate": learning_rate,
                   "weight_decay": weight_decay},
        "manifest_sha256": preflight["manifest_sha256"],
        "rights_required_use": "native_language_model_training",
        "rights_admission_sha256": rights_admission_hashes,
        "artifact_sha256": hashes, "rights_receipt_sha256": rights_hashes,
        "rights_receipt_ids": {
            "train": list(train_rights_ids),
            "validation": list(validation_rights_ids),
            "test": test_report["test_rights_receipt_ids"],
        },
        "train_examples": train_count,
        "parameter_count": model.parameter_count(),
        "validation_examples": dev_count, "train_source_families": list(train_families),
        "validation_source_families": list(dev_families),
        "train_m2_spans": len(train_spans), "validation_m2_spans": len(dev_spans),
        "train_m1_chunks": len({row.reference for row in train_spans}),
        "validation_m1_chunks": len({row.reference for row in dev_spans}),
        "epoch_metrics": epoch_metrics, "validation_metrics": dev_metrics,
        "checkpoint_sha256": checkpoint_digest, "locked_test_evaluator": test_report,
        "trainer_loaded_splits": ["train", "validation"],
        "locked_test_loaded_by_training_process": False,
        "admission": "M19 adjudication + M2 byte-exact spans + live M1 SQLite resolution",
        "claim_boundary": "A verified-source byte-LM training run is not proof of historical truth, semantic understanding, cross-modal grounding or scientific generalization.",
    }
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                      encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    for name in ("graph", "test-graph", "train-labels", "validation-labels", "test-labels",
                 "train-admission", "validation-admission", "test-admission",
                 "train-rights-receipts", "validation-rights-receipts",
                 "test-rights-receipts", "m1-database"):
        train.add_argument("--" + name, required=True)
    train.add_argument("--checkpoint", default="artifacts/classiang-native-language.pt")
    train.add_argument("--report", default="artifacts/classiang-native-language-report.json")
    train.add_argument("--dimension", type=int, default=128)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--slots", type=int, default=16)
    train.add_argument("--max-seq-len", type=int, default=512)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--architecture", choices=("gru", "anc_omega"), default="gru")
    train.add_argument("--anc-alpha", type=float, default=0.5)
    train.add_argument("--anc-max-iterations", type=int, default=96)
    train.add_argument("--anc-tolerance", type=float, default=1e-5)
    rights_preflight_parser = sub.add_parser("preflight-rights")
    for name in ("train-admission", "validation-admission", "test-admission",
                 "train-rights-receipts", "validation-rights-receipts",
                 "test-rights-receipts"):
        rights_preflight_parser.add_argument("--" + name, required=True)
    rights_preflight_parser.add_argument(
        "--required-use", choices=("native_language_model_training",),
        default="native_language_model_training",
    )
    evaluate = sub.add_parser("evaluate")
    for name in ("test-graph", "test-labels", "test-admission", "test-rights-receipts",
                 "expected-test-rights-sha256", "m1-database", "checkpoint",
                 "expected-checkpoint-sha256", "expected-test-graph-sha256",
                 "expected-test-labels-sha256", "expected-test-admission-sha256"):
        evaluate.add_argument("--" + name, required=True)
    evaluate.add_argument("--max-seq-len", type=int, default=512)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--architecture", choices=("gru", "anc_omega"), default="gru")
    evaluate.add_argument("--anc-alpha", type=float, default=0.5)
    evaluate.add_argument("--anc-max-iterations", type=int, default=96)
    evaluate.add_argument("--anc-tolerance", type=float, default=1e-5)
    args = parser.parse_args(argv)
    if args.command == "preflight-rights":
        report = {
            "format": "zhouyi-ai.native-classiang-language-rights-preflight",
            "schema_version": 1,
            "required_use": args.required_use,
            "splits": {
                "train": _verify_rights_for_admission_file(
                    admission_path=args.train_admission,
                    rights_receipts_path=args.train_rights_receipts, split="train",
                    required_use=args.required_use),
                "validation": _verify_rights_for_admission_file(
                    admission_path=args.validation_admission,
                    rights_receipts_path=args.validation_rights_receipts, split="validation",
                    required_use=args.required_use),
                "test": _verify_rights_for_admission_file(
                    admission_path=args.test_admission,
                    rights_receipts_path=args.test_rights_receipts, split="test",
                    required_use=args.required_use),
            },
            "claim_boundary": "Rights receipts are checked against M2 source lineage before any M1 text is resolved; this is an auditable human attestation, not cryptographic identity proof.",
        }
        report["rights_file_sha256"] = {
            "train": report["splits"]["train"]["rights_file_sha256"],
            "validation": report["splits"]["validation"]["rights_file_sha256"],
            "test": report["splits"]["test"]["rights_file_sha256"],
        }
        report["admission_file_sha256"] = {
            "train": report["splits"]["train"]["admission_file_sha256"],
            "validation": report["splits"]["validation"]["admission_file_sha256"],
            "test": report["splits"]["test"]["admission_file_sha256"],
        }
    elif args.command == "evaluate":
        report = evaluate_locked_test(
            test_graph=args.test_graph, test_labels=args.test_labels,
            test_admission=args.test_admission,
            test_rights_receipts=args.test_rights_receipts,
            expected_test_rights_sha256=args.expected_test_rights_sha256,
            m1_database=args.m1_database, checkpoint=args.checkpoint,
            expected_checkpoint_sha256=args.expected_checkpoint_sha256,
            expected_test_graph_sha256=args.expected_test_graph_sha256,
            expected_test_labels_sha256=args.expected_test_labels_sha256,
            expected_test_admission_sha256=args.expected_test_admission_sha256,
            max_seq_len=args.max_seq_len, batch_size=args.batch_size,
            architecture=args.architecture, anc_alpha=args.anc_alpha,
            anc_max_iterations=args.anc_max_iterations, anc_tolerance=args.anc_tolerance)
    else:
        report = train_native_language_from_verified_gold(
            graph_path=args.graph, test_graph_path=args.test_graph,
            train_labels_path=args.train_labels, validation_labels_path=args.validation_labels,
            test_labels_path=args.test_labels, train_admission_path=args.train_admission,
            validation_admission_path=args.validation_admission,
            test_admission_path=args.test_admission,
            train_rights_receipts_path=args.train_rights_receipts,
            validation_rights_receipts_path=args.validation_rights_receipts,
            test_rights_receipts_path=args.test_rights_receipts,
            m1_database=args.m1_database,
            checkpoint_path=args.checkpoint, report_path=args.report,
            dimension=args.dimension, layers=args.layers, slots=args.slots,
            max_seq_len=args.max_seq_len, batch_size=args.batch_size,
            epochs=args.epochs, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay, seed=args.seed,
            architecture=args.architecture, anc_alpha=args.anc_alpha,
            anc_max_iterations=args.anc_max_iterations, anc_tolerance=args.anc_tolerance)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
