"""Train and compare PAD-neutral Unicode scan-only vs local n-gram Classiang models."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.utils

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import (
    _batches,
    _evaluate,
    _generation,
    _sample_prefix_lengths,
    _sha256_file,
    _windows,
    mask_unicode_suffix_after_prefix,
)
from prototype.classiang_masked_wavefront import masked_suffix_denoising_loss
from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser


def _train_candidate(
    *,
    train_windows: list[list[int]],
    dev_windows: list[list[int]],
    train_rows: list[dict],
    dev_rows: list[dict],
    vocabulary: UnicodeCharacterVocabulary,
    checkpoint_path: Path,
    report_path: Path,
    snapshot: dict,
    license_cohort: str,
    dimension: int,
    slots: int,
    max_seq_len: int,
    max_depth: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    generation_tokens: int,
    wavefront_steps: int,
    seed: int,
    local_kernel_size: int,
) -> dict:
    torch.manual_seed(seed)
    model = NativeUnicodeLocalContextDenoiser(
        vocabulary,
        dimension=dimension,
        slots=slots,
        max_seq_len=max_seq_len,
        max_depth=max_depth,
        local_kernel_size=local_kernel_size,
    )
    unigram_counts = torch.ones(model.vocab_size, dtype=torch.float64)
    for window in train_windows:
        for token in window:
            if 3 <= token < model.vocab_size:
                unigram_counts[token] += 1.0

    initial_validation = _evaluate(
        model,
        dev_windows,
        batch_size=batch_size,
        seed=seed + 31337,
        unigram_counts=unigram_counts,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    epoch_metrics = []
    validation = None
    for epoch in range(epochs):
        model.train()
        total_targets = 0
        batch_count = 0
        train_sums = [0.0] * max_depth
        for batch_index, targets in enumerate(_batches(
            train_windows,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            seed=seed,
            epoch=epoch,
            shuffle=True,
        )):
            prefix_lengths = _sample_prefix_lengths(
                targets,
                seed=seed + epoch * 100003 + batch_index,
            )
            mask_ratio = 0.25 + 0.65 * ((batch_index % 5) / 4.0)
            corrupted, masked_positions = mask_unicode_suffix_after_prefix(
                targets,
                prefix_lengths=prefix_lengths,
                mask_ratio=mask_ratio,
                mask_token_id=model.mask_token_id,
                generator=torch.Generator().manual_seed(seed + epoch * 1009 + batch_index),
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(
                corrupted,
                mask_ratio=masked_positions.to(dtype=torch.float32) * mask_ratio,
            )
            loss, metrics = masked_suffix_denoising_loss(
                output["logits_by_depth"],
                targets,
                masked_positions,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            count = int(metrics["masked_target_count"])
            total_targets += count
            batch_count += 1
            for depth in range(max_depth):
                train_sums[depth] += metrics[f"depth_{depth + 1}_cross_entropy"] * count

        if total_targets < 1:
            raise ValueError("training produced no masked Unicode targets")
        validation = _evaluate(
            model,
            dev_windows,
            batch_size=batch_size,
            seed=seed + 31337,
            unigram_counts=unigram_counts,
        )
        epoch_metrics.append({
            "epoch": epoch + 1,
            "batch_count": batch_count,
            "masked_target_count": total_targets,
            "train_masked_cross_entropy_nats": {
                str(depth + 1): train_sums[depth] / total_targets
                for depth in range(max_depth)
            },
            "validation_nll_bits_per_codepoint": {
                depth: value["nll_bits_per_codepoint"]
                for depth, value in validation["per_depth"].items()
            },
            "validation_unigram_baseline_nll_bits_per_codepoint":
                validation["unigram_baseline_nll_bits_per_codepoint"],
            "validation_uniform_baseline_nll_bits_per_codepoint":
                validation["uniform_baseline_nll_bits_per_codepoint"],
        })

    if validation is None:
        raise RuntimeError("no validation results produced")

    generation = _generation(
        model,
        vocabulary,
        dev_rows,
        generation_tokens=generation_tokens,
        wavefront_steps=wavefront_steps,
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "zhouyi-ai.native-unicode-local-context-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "vocab_size": vocabulary.vocab_size,
            "dimension": dimension,
            "slots": slots,
            "max_seq_len": max_seq_len,
            "max_depth": max_depth,
            "local_kernel_size": local_kernel_size,
            "pad_scan_policy": "identity_affine_decay_one_drive_zero",
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    admission = snapshot["manifest"].get("unsupervised_pretraining_admission", {})
    report = {
        "format": "zhouyi-ai.native-unicode-local-context-report",
        "schema_version": 1,
        "license_cohort": license_cohort,
        "variant": "local_kernel_0_scan_only" if local_kernel_size == 0 else f"depthwise_local_kernel_{local_kernel_size}",
        "parameter_count": model.parameter_count(),
        "config": {
            "max_chars": len(vocabulary.characters),
            "dimension": dimension,
            "slots": slots,
            "max_seq_len": max_seq_len,
            "max_depth": max_depth,
            "local_kernel_size": local_kernel_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "seed": seed,
            "pad_scan_policy": "identity_affine_decay_one_drive_zero",
            "objective": "multi_depth_masked_suffix_cross_entropy",
        },
        "train_record_count": len(train_rows),
        "dev_record_count": len(dev_rows),
        "train_window_count": len(train_windows),
        "dev_window_count": len(dev_windows),
        "train_codepoint_count": sum(len(row["text"]) for row in train_rows),
        "train_unknown_codepoint_rate": sum(vocabulary.encode(row["text"], add_special_tokens=False)[1] for row in train_rows) / max(1, sum(len(row["text"]) for row in train_rows)),
        "dev_codepoint_count": sum(len(row["text"]) for row in dev_rows),
        "dev_unknown_codepoint_rate": sum(vocabulary.encode(row["text"], add_special_tokens=False)[1] for row in dev_rows) / max(1, sum(len(row["text"]) for row in dev_rows)),
        "source_seed_manifest_sha256": admission.get("source_seed_manifest_sha256"),
        "pretraining_admission_ledger_sha256": admission.get("admission_ledger_sha256"),
        "initial_validation": initial_validation,
        "epoch_metrics": epoch_metrics,
        "validation": validation,
        "generation": generation,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "locked_test_opened": False,
        "semantic_gold_used": False,
        "claim_boundary": (
            "This experiment compares PAD-neutral bidirectional scans with optional "
            "depthwise local codepoint mixing. It does not claim semantic quality or "
            "speedup unless held-out NLL beats the train-unigram baseline and generation "
            "is prompt-conditioned. Both candidates use the same train-only vocabulary, "
            "records, seed and training schedule."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def train_local_context_comparison(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    max_chars: int = 1024,
    dimension: int = 32,
    slots: int = 8,
    max_seq_len: int = 128,
    max_depth: int = 3,
    batch_size: int = 16,
    epochs: int = 5,
    learning_rate: float = 2e-4,
    generation_tokens: int = 16,
    wavefront_steps: int = 4,
    seed: int = 17,
) -> dict:
    for value, name in (
        (max_chars, "max_chars"), (dimension, "dimension"), (slots, "slots"),
        (max_seq_len, "max_seq_len"), (max_depth, "max_depth"),
        (batch_size, "batch_size"), (epochs, "epochs"),
        (generation_tokens, "generation_tokens"), (wavefront_steps, "wavefront_steps"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_seq_len <= generation_tokens or wavefront_steps > generation_tokens:
        raise ValueError("invalid generation/max sequence schedule")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    snapshot, train_all, dev_all = load_source_text_seed(
        corpus_dir,
        license_cohort=license_cohort,
    )
    train_rows = list(train_all)
    dev_rows = list(dev_all)
    import random
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(dev_rows)
    if not train_rows or not dev_rows:
        raise ValueError("local context comparison requires train and dev rows")

    vocabulary = UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows],
        max_chars=max_chars,
    )
    train_windows = _windows(train_rows, vocabulary, max_seq_len)
    dev_windows = _windows(dev_rows, vocabulary, max_seq_len)

    output = Path(output_dir)
    candidates = {}
    for local_kernel_size, name in ((0, "scan-only"), (5, "local5")):
        report = _train_candidate(
            train_windows=train_windows,
            dev_windows=dev_windows,
            train_rows=train_rows,
            dev_rows=dev_rows,
            vocabulary=vocabulary,
            checkpoint_path=output / f"unicode-local-context-{name}.pt",
            report_path=output / f"unicode-local-context-{name}-report.json",
            snapshot=snapshot,
            license_cohort=license_cohort,
            dimension=dimension,
            slots=slots,
            max_seq_len=max_seq_len,
            max_depth=max_depth,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=float(learning_rate),
            generation_tokens=generation_tokens,
            wavefront_steps=wavefront_steps,
            seed=seed,
            local_kernel_size=local_kernel_size,
        )
        candidates[name] = report
    output.mkdir(parents=True, exist_ok=True)
    comparison = {
        "format": "zhouyi-ai.native-unicode-local-context-comparison",
        "schema_version": 1,
        "fixed_protocol": {
            "license_cohort": license_cohort,
            "train_records": len(train_rows),
            "dev_records": len(dev_rows),
            "max_chars": max_chars,
            "dimension": dimension,
            "slots": slots,
            "max_seq_len": max_seq_len,
            "max_depth": max_depth,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "seed": seed,
        },
        "candidates": {
            name: {
                "parameter_count": report["parameter_count"],
                "train_oov_rate": report["train_unknown_codepoint_rate"],
                "dev_oov_rate": report["dev_unknown_codepoint_rate"],
                "initial_validation": report["initial_validation"],
                "epoch_metrics": report["epoch_metrics"],
                "final_validation": report["validation"],
                "generation": report["generation"],
                "checkpoint_sha256": report["checkpoint_sha256"],
            }
            for name, report in candidates.items()
        },
    }
    (output / "unicode-local-context-comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--license-cohort", choices=("CC0-1.0", "CC-BY-SA-4.0"), default="CC0-1.0")
    parser.add_argument("--max-chars", type=int, default=1024)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--wavefront-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    comparison = train_local_context_comparison(
        args.corpus_dir,
        args.output_dir,
        license_cohort=args.license_cohort,
        max_chars=args.max_chars,
        dimension=args.dimension,
        slots=args.slots,
        max_seq_len=args.max_seq_len,
        max_depth=args.max_depth,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        generation_tokens=args.generation_tokens,
        wavefront_steps=args.wavefront_steps,
        seed=args.seed,
    )
    print(json.dumps(comparison, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
