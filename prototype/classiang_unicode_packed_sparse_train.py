"""Reproducible one-pass packed sparse GRU training experiment.

Each selected source window is forwarded once per epoch. Loss is applied only
at the selected next-codepoint positions. Optimizer-update geometry is
intentionally explicit and is not claimed to match the historical chunked arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_full_sequence_gru import (
    _sha256,
    estimate_gru_compute,
    evaluate_causal,
    prompt_conditioning_causal,
    select_full_sequence_windows,
)
from prototype.classiang_unicode_packed_sparse_supervision import (
    collate_packed_sparse_windows,
    packed_sparse_loss,
)
from prototype.classiang_unicode_prefix_gru_baseline import (
    CLASSIANG_REFERENCE_PARAMETERS,
    ParameterMatchedGRUPrefixModel,
    _baseline_counts,
    _baseline_metrics,
    _exposure_matched_counts,
)
from prototype.classiang_unicode_prefix_next_token import _bounded_examples, _examples
from prototype.classiang_unicode_wavefront import (
    BOS_ID, EOS_ID, PAD_ID, UNICODE_UNK_ID, UnicodeCharacterVocabulary,
)
from prototype.classiang_unicode_wavefront_pretrain import _windows
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts


def group_exposures_by_row(rows, exposures, *, vocab_size: int):
    """Validate and partition the sampler's ordered exposure stream by row."""
    cursor = 0
    grouped = []
    for inputs, targets in rows:
        row_exposures = []
        if len(inputs) != len(targets):
            raise ValueError("causal input and target row lengths must match")
        for position, target in enumerate(targets):
            eligible = (
                UNICODE_UNK_ID <= target < vocab_size
                and target not in (PAD_ID, BOS_ID, EOS_ID)
            )
            if not eligible:
                continue
            expected = (tuple(inputs[:position + 1]), int(target))
            if cursor >= len(exposures) or exposures[cursor] != expected:
                raise ValueError("sampler exposure order does not match source rows")
            row_exposures.append(expected)
            cursor += 1
        if not row_exposures:
            raise ValueError("selected source row contains no eligible target")
        grouped.append(row_exposures)
    if cursor != len(exposures):
        raise ValueError(f"{len(exposures) - cursor} sampler exposures were not assigned to rows")
    return grouped


def _batches(rows_with_exposures, *, batch_size: int, max_seq_len: int):
    for start in range(0, len(rows_with_exposures), batch_size):
        group = rows_with_exposures[start:start + batch_size]
        rows = [item[0] for item in group]
        exposures = [exposure for item in group for exposure in item[1]]
        yield collate_packed_sparse_windows(rows, exposures, max_seq_len=max_seq_len)


def _profile_diagnostic_step(model, optimizer, batch, *, unk_target_weight: float):
    """Run a separately accounted diagnostic pass after timed training."""
    inputs, targets, selected = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True, profile_memory=True,
    ) as profiler:
        output = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
        loss = packed_sparse_loss(
            output["logits_by_depth"], targets, selected,
            unk_target_weight=unk_target_weight,
        )
        loss.backward()
    rows = sorted(
        profiler.key_averages(),
        key=lambda item: item.self_cpu_time_total,
        reverse=True,
    )[:12]
    report = {
        "scope": "separate post-training diagnostic forward+backward; no optimizer step",
        "included_in_fit_wall_seconds": False,
        "activities": ["CPU"],
        "self_cpu_time_total_us": sum(item.self_cpu_time_total for item in profiler.key_averages()),
        "top_operators": [
            {
                "name": item.key,
                "self_cpu_time_us": item.self_cpu_time_total,
                "self_cpu_memory_bytes": item.self_cpu_memory_usage,
                "calls": item.count,
            }
            for item in rows
        ],
        "profiled_loss_nats": float(loss.detach().item()),
    }
    optimizer.zero_grad(set_to_none=True)
    return report


def train_experiment(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 10,
    batch_size: int = 8,
    seed: int = 17,
    max_train_targets_per_epoch: int = 8062,
    max_dev_examples: int = 4096,
    max_vocab_chars: int = 1024,
    dimension: int = 32,
    hidden_size: int = 36,
    max_seq_len: int = 128,
    generation_tokens: int = 16,
    unk_target_weight: float = 0.25,
    learning_rate: float = 2e-4,
) -> dict:
    if min(epochs, batch_size, max_train_targets_per_epoch, max_seq_len) < 1:
        raise ValueError("epochs, batch_size, target budget and max_seq_len must be positive")
    if not 0.0 <= unk_target_weight <= 1.0:
        raise ValueError("unk_target_weight must be in [0, 1]")

    snapshot, train_rows, dev_rows = load_source_text_seed(
        corpus_dir, license_cohort="CC0-1.0",
    )
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(dev_rows)
    vocabulary = UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows], max_chars=max_vocab_chars,
    )
    train_windows = _windows(train_rows, vocabulary, max_seq_len)
    dev_windows = _windows(dev_rows, vocabulary, max_seq_len)
    dev_examples = _bounded_examples(
        _examples(dev_windows, seed=seed + 1, all_positions=True),
        max_examples=max_dev_examples, seed=seed + 29,
    )

    torch.manual_seed(seed)
    device = torch.device("cpu")  # fixed device keeps this research control reproducible
    model = ParameterMatchedGRUPrefixModel(
        vocabulary, dimension=dimension, hidden_size=hidden_size,
        max_seq_len=max_seq_len, max_depth=3,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    fit_started = time.perf_counter()
    epoch_reports = []
    all_exposures = []
    optimizer_steps = 0
    padded_positions_processed = 0
    nonpadding_positions_processed = 0
    update_target_counts = []
    profiler_report = None
    profile_batch = None

    for epoch in range(epochs):
        model.train()
        rows, exposures = select_full_sequence_windows(
            train_windows, target_budget=max_train_targets_per_epoch,
            vocab_size=vocabulary.vocab_size, seed=seed + epoch * 1009,
        )
        grouped = group_exposures_by_row(rows, exposures, vocab_size=vocabulary.vocab_size)
        row_pairs = list(zip(rows, grouped))
        random.Random(seed + epoch * 17).shuffle(row_pairs)
        all_exposures.extend(exposures)
        loss_sum = 0.0
        seen = 0
        batches = _batches(row_pairs, batch_size=batch_size, max_seq_len=max_seq_len)
        for batch in batches:
            inputs, targets, selected = (tensor.to(device) for tensor in batch)
            if profile_batch is None:
                profile_batch = (
                    inputs.detach().clone(), targets.detach().clone(),
                    selected.detach().clone(),
                )
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
            loss = packed_sparse_loss(
                output["logits_by_depth"], targets, selected,
                unk_target_weight=unk_target_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            count = int(selected.sum().item())
            update_target_counts.append(count)
            loss_sum += float(loss.item()) * count
            seen += count
            padded_positions_processed += inputs.numel()
            nonpadding_positions_processed += int(inputs.ne(PAD_ID).sum().item())

        epoch_reports.append({
            "epoch": epoch + 1,
            "source_windows_forwarded_once": len(rows),
            "training_targets": seen,
            "optimizer_steps": optimizer_steps,
            "train_loss_nats_per_target": loss_sum / max(1, seen),
            "dev_causal": evaluate_causal(model, dev_examples, batch_size=batch_size),
        })

    fit_wall_seconds = time.perf_counter() - fit_started
    if profile_batch is not None:
        model.train()
        profiler_report = _profile_diagnostic_step(
            model, optimizer, profile_batch, unk_target_weight=unk_target_weight,
        )
        model.eval()
    full_baseline = _baseline_metrics(
        dev_examples, *_baseline_counts(train_windows, vocabulary.vocab_size),
        vocabulary.vocab_size,
    )
    matched_baseline = _baseline_metrics(
        dev_examples, *_exposure_matched_counts(all_exposures), vocabulary.vocab_size,
    )
    final_eval = evaluate_causal(model, dev_examples, batch_size=batch_size)
    prompts = sample_known_prompts(
        dev_rows, vocabulary, per_record=2,
        max_chars=min(8, generation_tokens), seed=seed + 101,
    )
    prompt_report = prompt_conditioning_causal(
        model, vocabulary, prompts, generation_tokens=generation_tokens,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"packed-sparse-gru-seed-{seed}.pt"
    torch.save({
        "format": "zhouyi-ai.packed-sparse-causal-gru-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension, "hidden_size": hidden_size,
            "max_seq_len": max_seq_len, "max_depth": 3,
        },
        "training_config": {
            "epochs": epochs, "batch_size_source_windows": batch_size, "seed": seed,
            "max_train_targets_per_epoch": max_train_targets_per_epoch,
            "max_vocab_chars": max_vocab_chars,
            "unk_target_weight": unk_target_weight, "learning_rate": learning_rate,
            "objective": "selected-position CE on one full causal forward per source window",
            "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip_norm": 1.0,
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    report = {
        "benchmark_id": "zhouyi-ai.packed-sparse-causal-gru-v1",
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "dev_examples": len(dev_examples), "epochs": epochs, "seed": seed,
            "max_train_targets_per_epoch": max_train_targets_per_epoch,
            "total_training_target_exposures": len(all_exposures),
            "training_exposure_sha256": exposure_sha,
            "vocabulary_size": vocabulary.vocab_size,
            "batch_size_source_windows": batch_size,
            "optimizer_steps": optimizer_steps,
            "update_target_count_min": min(update_target_counts, default=0),
            "update_target_count_max": max(update_target_counts, default=0),
            "update_target_count_mean": sum(update_target_counts) / max(1, len(update_target_counts)),
            "future_context_visible": False, "locked_test_opened": False,
            "device": str(device),
        },
        "source_seed_manifest_sha256": (
            snapshot.get("manifest", {}).get("unsupervised_pretraining_admission", {})
            .get("source_seed_manifest_sha256")
        ),
        "parameter_count": model.parameter_count(),
        "classiang_reference_parameter_count": CLASSIANG_REFERENCE_PARAMETERS,
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds_including_epoch_dev_evaluation_excluding_profiler": fit_wall_seconds,
        "input_position_accounting": {
            "padded_positions_processed": padded_positions_processed,
            "nonpadding_positions_processed": nonpadding_positions_processed,
            "padding_fraction": (padded_positions_processed - nonpadding_positions_processed) / max(1, padded_positions_processed),
            "compute_estimate": estimate_gru_compute(
                padded_positions=padded_positions_processed,
                nonpadding_positions=nonpadding_positions_processed,
                dimension=dimension, hidden_size=hidden_size,
                vocab_size=vocabulary.vocab_size,
            ),
        },
        "profiler_one_step": profiler_report,
        "cuda_peak_memory_bytes": None,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "final_dev": final_eval,
        "known_prompt_conditioning": prompt_report,
        "epochs_report": epoch_reports,
        "claim_boundary": (
            "Packed sparse causal GRU: each selected source window is forwarded once; "
            "only selected target positions contribute loss. Update geometry differs "
            "from the historical chunked arm. No efficiency or generalization gain "
            "is claimed without matched five-seed measurements."
        ),
    }
    report_path = output_dir / f"packed-sparse-gru-seed-{seed}-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": seed, "parameter_count": report["parameter_count"],
        "final_dev": final_eval, "optimizer_steps": optimizer_steps,
        "fit_wall_seconds": fit_wall_seconds,
        "training_exposure_sha256": exposure_sha,
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-train-targets-per-epoch", type=int, default=8062)
    parser.add_argument("--max-dev-examples", type=int, default=4096)
    parser.add_argument("--max-vocab-chars", type=int, default=1024)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=36)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--unk-target-weight", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    train_experiment(
        args.corpus_dir, args.output_dir, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed,
        max_train_targets_per_epoch=args.max_train_targets_per_epoch,
        max_dev_examples=args.max_dev_examples, max_vocab_chars=args.max_vocab_chars,
        dimension=args.dimension, hidden_size=args.hidden_size,
        max_seq_len=args.max_seq_len, generation_tokens=args.generation_tokens,
        unk_target_weight=args.unk_target_weight, learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
