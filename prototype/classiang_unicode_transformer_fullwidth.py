"""Full-width 4,096-codepoint causal Transformer paired against the 30E GRU.

The run intentionally reuses the v1 admitted CC0 package and the exact
per-seed prefix/target exposure schedule from the full-width 30E GRU.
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
from prototype.classiang_unicode_transformer_baseline import (
    ParameterMatchedCausalTransformer,
    estimate_transformer_compute,
)
from prototype.classiang_unicode_full_sequence_gru import (
    evaluate_causal,
    prompt_conditioning_causal,
    select_full_sequence_windows,
)
from prototype.classiang_unicode_sparse_causal_prefix_gru import _collate_sparse_prefixes
from prototype.classiang_unicode_prefix_gru_baseline import (
    _baseline_counts,
    _baseline_metrics,
    _exposure_matched_counts,
    _mask_non_target_logits,
    _weighted_target_cross_entropy,
)
from prototype.classiang_unicode_prefix_next_token import _bounded_examples, _examples
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts
from prototype.classiang_unicode_wavefront import PAD_ID, UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import _windows

GRU_REFERENCE_PARAMETERS = 164404
CORPUS_SOURCE_RUN_ID = 47710920998
GRU_REFERENCE_RUN_ID = 49967927821


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def allocate_family_target_budget(capacities: dict[str, int], total_budget: int, policy: str) -> dict[str, int]:
    """Allocate an exact target budget across source families with capacity caps."""
    if policy not in {"natural", "equal", "sqrt"}:
        raise ValueError("sampling policy must be natural, equal, or sqrt")
    if total_budget < 1 or not capacities or any(v < 0 for v in capacities.values()):
        raise ValueError("invalid family capacities or target budget")
    if sum(capacities.values()) < total_budget:
        raise ValueError("source-family pools cannot satisfy the exact target budget")
    weights = {
        key: (float(value) if policy == "natural" else
              1.0 if policy == "equal" else math.sqrt(float(value)))
        for key, value in capacities.items()
    }
    quotas = {key: 0 for key in capacities}
    remaining = total_budget
    active = {key for key, cap in capacities.items() if cap > 0}
    while remaining:
        weight_sum = sum(weights[key] for key in active)
        if not active or weight_sum <= 0:
            raise ValueError("unable to allocate remaining family target budget")
        proposals = {key: remaining * weights[key] / weight_sum for key in active}
        saturated = [key for key in active
                     if proposals[key] >= capacities[key] - quotas[key]]
        if saturated:
            for key in saturated:
                amount = capacities[key] - quotas[key]
                quotas[key] += amount
                remaining -= amount
                active.remove(key)
            continue
        floors = {key: int(proposals[key]) for key in active}
        for key, amount in floors.items():
            quotas[key] += amount
            remaining -= amount
        if remaining:
            order = sorted(active, key=lambda key: (-(proposals[key] - floors[key]), key))
            for key in order:
                if remaining == 0:
                    break
                if quotas[key] < capacities[key]:
                    quotas[key] += 1
                    remaining -= 1
    return quotas


def select_source_family_exposures(
    family_windows: dict[str, list[list[int]]], *, target_budget: int,
    vocab_size: int, seed: int, policy: str,
) -> tuple[list[tuple[tuple[int, ...], int]], dict[str, int]]:
    capacities = {
        family: sum(
            1 for window in windows for token in window[1:]
            if 3 <= token < vocab_size
        )
        for family, windows in family_windows.items()
    }
    quotas = allocate_family_target_budget(capacities, target_budget, policy)
    exposures = []
    for index, family in enumerate(sorted(family_windows)):
        quota = quotas[family]
        if not quota:
            continue
        _, family_exposures = select_full_sequence_windows(
            family_windows[family], target_budget=quota,
            vocab_size=vocab_size, seed=seed + index * 7919,
        )
        exposures.extend(family_exposures)
    random.Random(seed + 104729).shuffle(exposures)
    if len(exposures) != target_budget:
        raise RuntimeError("source-family sampler violated exact target budget")
    return exposures, quotas


def train_experiment(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 17,
    max_train_examples: int = 8062,
    max_dev_examples: int = 4096,
    max_vocab_chars: int = 4096,
    dimension: int = 32,
    heads: int = 4,
    feedforward: int = 64,
    max_seq_len: int = 128,
    generation_tokens: int = 16,
    unk_target_weight: float = 0.25,
    learning_rate: float = 2e-4,
    sampling_policy: str = "natural",
) -> dict:
    if epochs < 1 or batch_size < 1 or generation_tokens < 1:
        raise ValueError("epochs, batch_size, and generation_tokens must be positive")
    if max_train_examples < 1 or max_dev_examples < 1 or max_vocab_chars < 1:
        raise ValueError("training and vocabulary budgets must be positive")
    if not 0.0 <= unk_target_weight <= 1.0 or learning_rate <= 0:
        raise ValueError("invalid UNK weight or learning rate")

    snapshot, train_rows, dev_rows = load_source_text_seed(
        corpus_dir, license_cohort="CC0-1.0",
    )
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(dev_rows)
    vocabulary = UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows], max_chars=max_vocab_chars,
    )
    family_rows = {}
    for row in train_rows:
        family = row["source_family_id"]
        family_rows.setdefault(family, []).append(row)
    family_windows = {
        family: _windows(rows, vocabulary, max_seq_len)
        for family, rows in sorted(family_rows.items())
    }
    train_windows = [window for windows in family_windows.values() for window in windows]
    dev_windows = _windows(dev_rows, vocabulary, max_seq_len)
    dev_examples = _bounded_examples(
        _examples(dev_windows, seed=seed + 1, all_positions=True),
        max_examples=max_dev_examples,
        seed=seed + 29,
    )

    torch.manual_seed(seed)
    model = ParameterMatchedCausalTransformer(
        vocabulary,
        dimension=dimension,
        heads=heads,
        feedforward=feedforward,
        max_seq_len=max_seq_len,
        num_layers=3,
    )
    parameter_count = model.parameter_count()
    parameter_delta = parameter_count - GRU_REFERENCE_PARAMETERS
    if abs(parameter_delta) / GRU_REFERENCE_PARAMETERS > 0.02:
        raise RuntimeError(
            f"parameter matching failed: {parameter_count} vs GRU {GRU_REFERENCE_PARAMETERS}"
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    epoch_reports = []
    all_exposures = []
    optimizer_steps = 0
    padded_positions = nonpadding_positions = 0
    padded_attention_pairs = nonpadding_attention_pairs = 0
    fit_started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        epoch_seed = seed + epoch * 1009
        exposures, family_target_quotas = select_source_family_exposures(
            family_windows, target_budget=max_train_examples,
            vocab_size=vocabulary.vocab_size, seed=epoch_seed,
            policy=sampling_policy,
        )
        examples = [(list(prefix), int(target)) for prefix, target in exposures]
        random.Random(seed + epoch).shuffle(examples)
        all_exposures.extend(exposures)

        loss_sum, seen = 0.0, 0
        for start in range(0, len(examples), batch_size):
            rows = examples[start:start + batch_size]
            inputs, positions, targets = _collate_sparse_prefixes(
                rows, max_seq_len=max_seq_len,
            )
            valid_targets = targets.ge(3) & targets.lt(vocabulary.vocab_size)
            if not bool(valid_targets.any()):
                continue

            batch, width = inputs.shape
            lengths = inputs.ne(PAD_ID).sum(dim=1)
            padded_positions += inputs.numel()
            nonpadding_positions += int(lengths.sum().item())
            padded_attention_pairs += batch * width * width
            nonpadding_attention_pairs += int((lengths * lengths).sum().item())

            optimizer.zero_grad(set_to_none=True)
            output = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
            row_ids = torch.arange(len(rows))
            losses = []
            for logits in output["logits_by_depth"]:
                selected = logits[row_ids, positions].float()
                selected = _mask_non_target_logits(selected)
                losses.append(_weighted_target_cross_entropy(
                    selected, targets, unk_target_weight=unk_target_weight,
                ))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite full-width Transformer objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            count = int(valid_targets.sum().item())
            loss_sum += float(loss.item()) * count
            seen += count

        epoch_reports.append({
            "epoch": epoch + 1,
            "sampling_policy": sampling_policy,
            "source_family_target_quotas": family_target_quotas,
            "training_targets": seen,
            "train_loss_nats_per_target": loss_sum / max(1, seen),
            "dev_causal": evaluate_causal(model, dev_examples, batch_size=batch_size),
        })

    fit_wall_seconds = time.perf_counter() - fit_started
    full_baseline = _baseline_metrics(
        dev_examples, *_baseline_counts(train_windows, vocabulary.vocab_size),
        vocabulary.vocab_size,
    )
    matched_baseline = _baseline_metrics(
        dev_examples, *_exposure_matched_counts(all_exposures),
        vocabulary.vocab_size,
    )
    final_eval = evaluate_causal(model, dev_examples, batch_size=batch_size)
    prompts = sample_known_prompts(
        dev_rows, vocabulary, per_record=2,
        max_chars=min(8, generation_tokens), seed=seed + 101,
    )
    prompt_report = prompt_conditioning_causal(
        model, vocabulary, prompts, generation_tokens=generation_tokens,
    )
    compute = estimate_transformer_compute(
        padded_positions=padded_positions,
        nonpadding_positions=nonpadding_positions,
        padded_attention_pairs=padded_attention_pairs,
        nonpadding_attention_pairs=nonpadding_attention_pairs,
        dimension=dimension,
        feedforward=feedforward,
        vocab_size=vocabulary.vocab_size,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"causal-transformer-seed-{seed}.pt"
    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    torch.save({
        "format": "zhouyi-ai.full-width-causal-transformer-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension, "heads": heads, "feedforward": feedforward,
            "max_seq_len": max_seq_len, "num_layers": 3,
            "dropout": 0.0, "tied_embeddings": True, "causal_attention": True,
        },
        "training_config": {
            "epochs": epochs, "batch_size": batch_size, "seed": seed,
            "max_train_examples": max_train_examples, "max_dev_examples": max_dev_examples,
            "max_vocab_chars": max_vocab_chars, "unk_target_weight": unk_target_weight,
            "learning_rate": learning_rate, "optimizer": "AdamW", "weight_decay": 0.01,
            "gradient_clip_norm": 1.0,
            "objective": "equal-weight next-codepoint CE at each causal Transformer depth",
            "training_exposure_sha256": exposure_sha,
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    report = {
        "benchmark_id": "zhouyi-ai.full-width-causal-transformer-v4096-30e-v1",
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "dev_examples": len(dev_examples), "epochs": epochs, "seed": seed,
            "max_train_examples_per_epoch": max_train_examples,
            "source_family_sampling_policy": sampling_policy,
            "source_family_train_record_counts": {family: len(rows) for family, rows in sorted(family_rows.items())},
            "source_family_train_window_counts": {family: len(windows) for family, windows in sorted(family_windows.items())},
            "source_family_target_exposures": {
                family: sum(epoch["source_family_target_quotas"].get(family, 0) for epoch in epoch_reports)
                for family in sorted(family_windows)
            },
            "total_training_target_exposures": len(all_exposures),
            "unique_prefix_target_examples": len(set(all_exposures)),
            "training_exposure_sha256": exposure_sha,
            "vocabulary_size": vocabulary.vocab_size,
            "mask_tokens_used": 0, "noise_level": 0.0,
            "future_context_visible": False, "locked_test_opened": False,
        },
        "source_corpus_run_id": CORPUS_SOURCE_RUN_ID,
        "gru_reference_run_id": GRU_REFERENCE_RUN_ID,
        "source_seed_manifest_sha256": (
            snapshot.get("manifest", {}).get("unsupervised_pretraining_admission", {})
            .get("source_seed_manifest_sha256")
        ),
        "parameter_count": parameter_count,
        "gru_reference_parameter_count": GRU_REFERENCE_PARAMETERS,
        "parameter_delta": parameter_delta,
        "parameter_delta_fraction": parameter_delta / GRU_REFERENCE_PARAMETERS,
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds_including_epoch_dev_evaluation": fit_wall_seconds,
        "input_position_accounting": {
            "padded_positions_processed": padded_positions,
            "nonpadding_positions_processed": nonpadding_positions,
            "padding_fraction": (padded_positions - nonpadding_positions) / max(1, padded_positions),
            "padded_attention_pairs": padded_attention_pairs,
            "nonpadding_attention_pairs": nonpadding_attention_pairs,
            "compute_estimate": compute,
        },
        "checkpoint_sha256": _sha256(checkpoint_path),
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "final_dev": final_eval,
        "known_prompt_conditioning": prompt_report,
        "epochs_report": epoch_reports,
        "claim_boundary": (
            "Four-thousand-codepoint causal Transformer, parameter-matched to the "
            "164,404-parameter full-width GRU and trained on the same pinned v1 CC0 "
            "cohort and ordered target exposures. Objective/target-exposure matched; "
            "not profiler-verified compute parity or evidence of semantic reasoning."
        ),
    }
    report_path = output_dir / f"causal-transformer-seed-{seed}-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "seed": seed, "parameter_count": parameter_count,
        "parameter_delta_fraction": report["parameter_delta_fraction"],
        "final_dev": final_eval, "matched_bigram": matched_baseline,
        "optimizer_steps": optimizer_steps, "fit_wall_seconds": fit_wall_seconds,
        "training_exposure_sha256": exposure_sha,
        "compute_estimate": compute,
        "prompt_conditioning": {k: v for k, v in prompt_report.items() if k != "rows"},
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-train-examples", type=int, default=8062)
    parser.add_argument("--max-dev-examples", type=int, default=4096)
    parser.add_argument("--max-vocab-chars", type=int, default=4096)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--feedforward", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--unk-target-weight", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--sampling-policy", choices=("natural", "equal", "sqrt"), default="natural")
    args = parser.parse_args()
    report = train_experiment(
        args.corpus_dir, args.output_dir, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_vocab_chars=args.max_vocab_chars,
        dimension=args.dimension, heads=args.heads,
        feedforward=args.feedforward, max_seq_len=args.max_seq_len,
        generation_tokens=args.generation_tokens,
        unk_target_weight=args.unk_target_weight,
        learning_rate=args.learning_rate,
        sampling_policy=args.sampling_policy,
    )
    print(json.dumps({
        "benchmark_id": report["benchmark_id"],
        "seed": report["protocol"]["seed"],
        "parameter_count": report["parameter_count"],
        "final_dev": report["final_dev"],
        "training_exposure_sha256": report["protocol"]["training_exposure_sha256"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
