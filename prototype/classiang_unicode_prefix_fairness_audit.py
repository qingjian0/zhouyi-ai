"""Evaluation-only audit of prefix-model training exposure versus n-gram baselines.

The full-corpus reference and exact exposure-matched reference are reported separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_prefix_next_token import (
    _baseline_counts, _baseline_metrics, _bounded_examples, _examples,
)
from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import _windows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matched_counts_from_examples(examples):
    """Fit counts on exactly the prefix-target examples consumed by training."""
    unigram, bigram, context = Counter(), Counter(), Counter()
    for prefix, target in examples:
        if target >= 3:
            if not prefix:
                raise ValueError("prefix training examples must not be empty")
            previous = int(prefix[-1])
            target = int(target)
            unigram[target] += 1
            bigram[(previous, target)] += 1
            context[previous] += 1
    return unigram, bigram, context


def _reconstruct_exposures(train_windows, *, seed: int, epochs: int, max_examples: int):
    """Mirror the existing training loop's deterministic per-epoch sampling."""
    exposures, per_epoch_counts = [], []
    for epoch in range(epochs):
        epoch_seed = seed + epoch * 1009
        examples = _examples(train_windows, seed=epoch_seed, all_positions=False)
        examples = _bounded_examples(
            examples, max_examples=max_examples, seed=epoch_seed + 17,
        )
        per_epoch_counts.append(len(examples))
        exposures.extend((tuple(prefix), int(target)) for prefix, target in examples)
    if not exposures:
        raise ValueError("reconstructed training exposure is empty")
    return exposures, per_epoch_counts


def _parse_candidate(value: str):
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must be NAME=DIR")
    name, path = value.split("=", 1)
    if not name.strip() or not path:
        raise argparse.ArgumentTypeError("candidate must be NAME=DIR")
    return name.strip(), Path(path)


def audit(corpus_dir: str | Path, candidates: list[tuple[str, Path]], output: str | Path):
    if not candidates or len({name for name, _ in candidates}) != len(candidates):
        raise ValueError("provide one or more uniquely named candidates")

    snapshot, train_rows, dev_rows = load_source_text_seed(
        corpus_dir, license_cohort="CC0-1.0",
    )
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    source_manifest_sha = snapshot.get("manifest", {}).get(
        "unsupervised_pretraining_admission", {},
    ).get("source_seed_manifest_sha256")
    if not source_manifest_sha:
        raise ValueError("source seed manifest digest is missing")

    shared_signature = None
    shared = None
    candidate_results = []

    for name, directory in candidates:
        report_path = directory / "unicode-prefix-next-token-report.json"
        checkpoint_path = directory / "unicode-prefix-next-token.pt"
        if not report_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(f"{name}: report/checkpoint missing in {directory}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        checkpoint_sha = _sha256(checkpoint_path)
        if report.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError(f"{name}: checkpoint SHA-256 mismatch")

        protocol = report.get("protocol", {})
        if protocol.get("locked_test_opened") is not False:
            raise ValueError(f"{name}: locked-test boundary missing or violated")
        if protocol.get("future_context_visible") is not False:
            raise ValueError(f"{name}: prefix-only boundary missing or violated")
        if report.get("source_seed_manifest_sha256") != source_manifest_sha:
            raise ValueError(f"{name}: source manifest digest mismatch")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != "zhouyi-ai.unicode-prefix-next-token-checkpoint":
            raise ValueError(f"{name}: unsupported checkpoint format")
        train_cfg = checkpoint.get("training_config", {})
        model_cfg = checkpoint.get("model_config", {})
        keys = ("seed", "epochs", "max_train_examples", "max_dev_examples", "max_vocab_chars")
        signature = tuple(train_cfg.get(key) for key in keys) + (model_cfg.get("max_seq_len"),)
        if any(value is None for value in signature):
            raise ValueError(f"{name}: incomplete training/model config")

        if shared is None:
            shared_signature = signature
            seed, epochs, max_train, max_dev, max_vocab, max_seq_len = signature
            random.Random(seed).shuffle(train_rows)
            random.Random(seed + 1).shuffle(dev_rows)

            vocabulary = UnicodeCharacterVocabulary.fit(
                [row["text"] for row in train_rows], max_chars=max_vocab,
            )
            if checkpoint.get("vocabulary") != list(vocabulary.characters):
                raise ValueError("checkpoint vocabulary does not match train-only reconstruction")
            train_windows = _windows(train_rows, vocabulary, max_seq_len)
            dev_windows = _windows(dev_rows, vocabulary, max_seq_len)
            exposures, per_epoch_counts = _reconstruct_exposures(
                train_windows, seed=seed, epochs=epochs, max_examples=max_train,
            )
            dev_examples = _bounded_examples(
                _examples(dev_windows, seed=seed + 1, all_positions=True),
                max_examples=max_dev, seed=seed + 29,
            )
            full_counts = _baseline_counts(train_windows, vocabulary.vocab_size)
            matched_counts = _matched_counts_from_examples(exposures)
            full_baseline = _baseline_metrics(
                dev_examples, *full_counts, vocabulary.vocab_size,
            )
            matched_baseline = _baseline_metrics(
                dev_examples, *matched_counts, vocabulary.vocab_size,
            )

            reported = report.get("baseline", {})
            for key in (
                "unigram_nll_bits", "unigram_top1_accuracy",
                "previous_codepoint_bigram_nll_bits",
                "previous_codepoint_bigram_top1_accuracy",
            ):
                if key not in reported or not math.isclose(
                    float(reported[key]), float(full_baseline[key]),
                    rel_tol=0.0, abs_tol=1e-9,
                ):
                    raise ValueError(f"reconstructed full-data baseline mismatch: {key}")

            full_targets = sum(
                1 for window in train_windows for target in window[1:-1] if target >= 3
            )
            exposure_targets = sum(1 for _, target in exposures if target >= 3)
            unique_exposures = len(set(exposures))
            exposure_sha = hashlib.sha256(json.dumps(
                [[list(prefix), target] for prefix, target in exposures],
                separators=(",", ":"), ensure_ascii=False,
            ).encode("utf-8")).hexdigest()
            shared = {
                "seed": seed,
                "epochs": epochs,
                "per_epoch_counts": per_epoch_counts,
                "full_target_positions": full_targets,
                "total_training_target_exposures": exposure_targets,
                "unique_prefix_target_examples": unique_exposures,
                "full_data_to_exposure_ratio": full_targets / max(1, exposure_targets),
                "training_exposure_sha256": exposure_sha,
                "train_records": len(train_rows),
                "dev_records": len(dev_rows),
                "train_windows": len(train_windows),
                "dev_windows": len(dev_windows),
                "dev_examples": len(dev_examples),
                "dev_known_targets": sum(1 for _, target in dev_examples if target >= 4),
                "dev_unk_targets": sum(1 for _, target in dev_examples if target == 3),
                "source_seed_manifest_sha256": source_manifest_sha,
            }
        elif signature != shared_signature:
            raise ValueError(f"{name}: candidate training configuration differs")

        metric = report.get("final_dev_by_noise", {}).get("1.0", {}).get("3")
        if not isinstance(metric, dict):
            raise ValueError(f"{name}: depth-3 noise=1.0 metrics missing")
        model_nll = float(metric["nll_bits_per_codepoint"])
        model_top1 = float(metric["top1_accuracy"])
        candidate_results.append({
            "name": name,
            "checkpoint_sha256": checkpoint_sha,
            "parameter_count": report.get("parameter_count"),
            "fusion_preactivation_scale": model_cfg.get("fusion_preactivation_scale"),
            "depth_gate_mode": model_cfg.get("depth_gate_mode"),
            "depth3_noise1": {
                "nll_bits_per_codepoint": model_nll,
                "top1_accuracy": model_top1,
            },
            "vs_full_corpus_bigram": {
                "nll_bits": full_baseline["previous_codepoint_bigram_nll_bits"],
                "top1_accuracy": full_baseline["previous_codepoint_bigram_top1_accuracy"],
                "model_minus_bigram_nll_bits": model_nll - full_baseline["previous_codepoint_bigram_nll_bits"],
                "model_minus_bigram_top1": model_top1 - full_baseline["previous_codepoint_bigram_top1_accuracy"],
            },
            "vs_training_exposure_matched_bigram": {
                "nll_bits": matched_baseline["previous_codepoint_bigram_nll_bits"],
                "top1_accuracy": matched_baseline["previous_codepoint_bigram_top1_accuracy"],
                "model_minus_bigram_nll_bits": model_nll - matched_baseline["previous_codepoint_bigram_nll_bits"],
                "model_minus_bigram_top1": model_top1 - matched_baseline["previous_codepoint_bigram_top1_accuracy"],
            },
        })

    result: dict[str, Any] = {
        "benchmark_id": "zhouyi-ai.unicode-prefix-training-exposure-fairness-audit-v1",
        "protocol": {
            "training_performed": False,
            "checkpoint_modified": False,
            "locked_test_opened": False,
            "future_context_visible": False,
            "sampling_reconstruction": (
                "Exact per-epoch _examples(seed + epoch*1009, four positions per window) "
                "and _bounded_examples(seed + epoch*1009 + 17) from the trainer."
            ),
            "matched_baseline": (
                "Bigram counts are fit on the exact sampled prefix-target exposures, "
                "including repeated exposures across epochs."
            ),
        },
        "data_budget": shared,
        "baselines": {
            "full_corpus": full_baseline,
            "training_exposure_matched": matched_baseline,
        },
        "candidates": candidate_results,
        "claim_boundary": (
            "This audits baseline data-budget fairness on the exact development cohort; "
            "it does not establish semantic quality or general language competence."
        ),
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "data_budget": shared,
        "baselines": result["baselines"],
        "candidates": candidate_results,
    }, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--candidate", action="append", type=_parse_candidate, default=[])
    args = parser.parse_args()
    audit(args.corpus_dir, args.candidate, args.output)


if __name__ == "__main__":
    main()
