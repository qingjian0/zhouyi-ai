"""Sparse real-prefix causal GRU control for the native language frontier.

This arm predicts one sampled next-codepoint target from each *real* prefix.
Unlike the historical prefix baseline, it uses no MASK token and zero noise;
unlike full-sequence training, it supervises only a sparse subset of positions.
This isolates sparse-vs-dense target coverage from the MASK/noise objective
confound while keeping the same parameter-matched GRU family.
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
import torch.nn.functional as F

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_native_language import BOS_ID, PAD_ID
from prototype.classiang_unicode_prefix_gru_baseline import (
    CLASSIANG_REFERENCE_PARAMETERS,
    ParameterMatchedGRUPrefixModel,
    _baseline_counts,
    _baseline_metrics,
    _exposure_matched_counts,
    _weighted_target_cross_entropy,
    _mask_non_target_logits,
)
from prototype.classiang_unicode_prefix_next_token import _examples, _bounded_examples
from prototype.classiang_unicode_full_sequence_gru import (
    evaluate_causal,
    prompt_conditioning_causal,
    select_full_sequence_windows,
)
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts
from prototype.classiang_unicode_wavefront import UNICODE_UNK_ID, UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import _windows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collate_sparse_prefixes(rows, *, max_seq_len: int):
    if not rows:
        raise ValueError("cannot collate an empty sparse-prefix batch")
    width = max(len(prefix) for prefix, _ in rows)
    if width > max_seq_len:
        raise ValueError("prefix exceeds configured max_seq_len")
    inputs = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
    positions, targets = [], []
    for index, (prefix, target) in enumerate(rows):
        if not prefix:
            raise ValueError("sparse causal prefix must contain BOS and/or context")
        inputs[index, :len(prefix)] = torch.tensor(prefix, dtype=torch.long)
        positions.append(len(prefix) - 1)
        targets.append(int(target))
    return inputs, torch.tensor(positions), torch.tensor(targets)


def estimate_gru_compute(*, padded_positions: int, nonpadding_positions: int,
                         dimension: int, hidden_size: int, vocab_size: int,
                         depths: int = 3) -> dict:
    """Transparent analytical estimate; not a hardware profiler measurement.

    Counts dense GRU gate matrix MACs, per-depth hidden-to-model projection and
    vocabulary projection. Ignores LayerNorm, embeddings, elementwise ops,
    optimizer, and kernel overhead. Training FLOPs use the common 3x-forward
    approximation and 2 FLOPs per MAC. Both padded and valid-position estimates
    are emitted so padding overhead is visible.
    """
    gru_macs_per_position = 3 * (dimension * hidden_size + hidden_size * hidden_size)
    gru_macs_per_position += (depths - 1) * 3 * (hidden_size * hidden_size + hidden_size * hidden_size)
    head_macs_per_position = depths * (hidden_size * dimension + dimension * vocab_size)
    macs_per_position = gru_macs_per_position + head_macs_per_position
    def counts(positions: int):
        forward_macs = positions * macs_per_position
        training_flops = forward_macs * 3 * 2
        return {"forward_macs": forward_macs, "approx_training_flops": training_flops}
    return {
        "method": "analytic dense GRU gate + per-depth projection estimate",
        "assumptions": [
            "one multiply-accumulate is two FLOPs",
            "training forward+backward approximated as 3x forward MACs",
            "LayerNorm, embeddings, elementwise operations, optimizer and kernel overhead omitted",
            "all three depth-specific vocabulary heads are counted",
        ],
        "macs_per_input_position": macs_per_position,
        "padded_positions": counts(padded_positions),
        "nonpadding_positions": counts(nonpadding_positions),
        "padding_position_overhead": max(0, padded_positions - nonpadding_positions),
    }


def train_experiment(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 10,
    batch_size: int = 32,
    seed: int = 17,
    max_train_examples: int = 8062,
    max_dev_examples: int = 4096,
    max_vocab_chars: int = 1024,
    dimension: int = 32,
    hidden_size: int = 36,
    max_seq_len: int = 128,
    generation_tokens: int = 16,
    unk_target_weight: float = 0.25,
    learning_rate: float = 2e-4,
) -> dict:
    if epochs < 1 or batch_size < 1 or generation_tokens < 1:
        raise ValueError("epochs, batch_size, and generation_tokens must be positive")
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
        max_examples=max_dev_examples,
        seed=seed + 29,
    )

    torch.manual_seed(seed)
    model = ParameterMatchedGRUPrefixModel(
        vocabulary, dimension=dimension, hidden_size=hidden_size,
        max_seq_len=max_seq_len, max_depth=3,
    )
    if abs(model.parameter_count() - CLASSIANG_REFERENCE_PARAMETERS) / CLASSIANG_REFERENCE_PARAMETERS > 0.02:
        raise RuntimeError("parameter matching failed")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    epoch_reports = []
    all_exposures = []
    optimizer_steps = 0
    padded_positions = 0
    nonpadding_positions = 0
    fit_started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        epoch_seed = seed + epoch * 1009
        # Reuse the exact same selected prefix-target pairs as the dense
        # full-sequence arm. Only supervision density / update grouping changes.
        _, exposures = select_full_sequence_windows(
            train_windows,
            target_budget=max_train_examples,
            vocab_size=vocabulary.vocab_size,
            seed=epoch_seed,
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
            valid = targets.ge(UNICODE_UNK_ID) & targets.lt(vocabulary.vocab_size)
            if not bool(valid.any()):
                continue
            padded_positions += inputs.numel()
            nonpadding_positions += int(inputs.ne(PAD_ID).sum().item())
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
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            count = int(valid.sum().item())
            loss_sum += float(loss.item()) * count
            seen += count

        epoch_reports.append({
            "epoch": epoch + 1,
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
    checkpoint_path = output_dir / f"sparse-causal-prefix-gru-seed-{seed}.pt"
    torch.save({
        "format": "zhouyi-ai.sparse-causal-prefix-gru-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension, "hidden_size": hidden_size,
            "max_seq_len": max_seq_len, "max_depth": 3,
        },
        "training_config": {
            "epochs": epochs, "batch_size": batch_size, "seed": seed,
            "max_train_examples": max_train_examples,
            "max_dev_examples": max_dev_examples,
            "max_vocab_chars": max_vocab_chars,
            "unk_target_weight": unk_target_weight,
            "learning_rate": learning_rate,
            "objective": "sparse real-prefix causal next-codepoint CE; no MASK; zero noise",
            "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip_norm": 1.0,
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    compute = estimate_gru_compute(
        padded_positions=padded_positions,
        nonpadding_positions=nonpadding_positions,
        dimension=dimension, hidden_size=hidden_size,
        vocab_size=vocabulary.vocab_size,
    )
    report = {
        "benchmark_id": "zhouyi-ai.sparse-causal-prefix-gru-v1",
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "dev_examples": len(dev_examples), "epochs": epochs, "seed": seed,
            "max_train_examples_per_epoch": max_train_examples,
            "total_training_target_exposures": len(all_exposures),
            "optimizer_steps": optimizer_steps,
            "training_exposure_sha256": exposure_sha,
            "vocabulary_size": vocabulary.vocab_size,
            "mask_tokens_used": 0,
            "noise_level": 0.0,
            "future_context_visible": False,
            "locked_test_opened": False,
        },
        "source_seed_manifest_sha256": (
            snapshot.get("manifest", {}).get("unsupervised_pretraining_admission", {})
            .get("source_seed_manifest_sha256")
        ),
        "parameter_count": model.parameter_count(),
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds_including_epoch_dev_evaluation": fit_wall_seconds,
        "input_position_accounting": {
            "padded_positions_processed": padded_positions,
            "nonpadding_positions_processed": nonpadding_positions,
            "padding_fraction": (
                (padded_positions - nonpadding_positions) / max(1, padded_positions)
            ),
            "compute_estimate": compute,
        },
        "checkpoint_sha256": _sha256(checkpoint_path),
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "final_dev": final_eval,
        "known_prompt_conditioning": prompt_report,
        "epochs_report": epoch_reports,
        "claim_boundary": (
            "Sparse real-prefix causal GRU; no MASK and zero noise. It uses the exact "
            "same sampled prefix-target pairs as the full-sequence arm, isolating "
            "supervision density from data selection and the historical MASK/noise recipe. "
            "It is not FLOP-matched to chunked full-sequence training."
        ),
    }
    report_path = output_dir / f"sparse-causal-prefix-gru-seed-{seed}-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": seed, "parameter_count": report["parameter_count"],
        "final_dev": final_eval, "matched_bigram": matched_baseline,
        "optimizer_steps": optimizer_steps, "fit_wall_seconds": fit_wall_seconds,
        "input_position_accounting": report["input_position_accounting"],
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-train-examples", type=int, default=8062)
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
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_vocab_chars=args.max_vocab_chars, dimension=args.dimension,
        hidden_size=args.hidden_size, max_seq_len=args.max_seq_len,
        generation_tokens=args.generation_tokens,
        unk_target_weight=args.unk_target_weight,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
