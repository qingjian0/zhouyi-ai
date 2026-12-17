"""Full-sequence causal GRU experiment for native Unicode language learning.

Unlike sampled prefix-target training, every eligible next-codepoint position in
each selected window contributes to the objective. The recurrent model is causal
by construction: logits at position t depend only on inputs through t.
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

from prototype.classiang_generation_collapse_metrics import stratified_generation_report

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_prefix_gru_baseline import (
    CLASSIANG_REFERENCE_PARAMETERS,
    ParameterMatchedGRUPrefixModel,
    _baseline_metrics,
    _baseline_counts,
    _exposure_matched_counts,
)
from prototype.classiang_unicode_prefix_next_token import (
    _bounded_examples,
    _examples,
    _mask_non_target_logits,
    _weighted_target_cross_entropy,
)
from prototype.classiang_native_language import EOS_ID
from prototype.classiang_unicode_wavefront import (
    BOS_ID, PAD_ID, UNICODE_UNK_ID, UnicodeCharacterVocabulary,
)
from prototype.classiang_unicode_wavefront_pretrain import _windows
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def partition_source_family_holdout(
    train_rows: list[dict],
    dev_rows: list[dict],
    heldout_source_family: str | None,
) -> tuple[list[dict], list[dict]]:
    """Build one leave-one-source-family-out fold from admitted train/dev rows."""
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    if heldout_source_family is None:
        return train_rows, dev_rows
    if not isinstance(heldout_source_family, str) or not heldout_source_family.strip():
        raise ValueError("heldout_source_family must be a non-empty source-family id")
    all_rows = train_rows + dev_rows
    if any(not isinstance(row.get("source_family_id"), str) or not row["source_family_id"].strip()
           for row in all_rows):
        raise ValueError("every source row must have a source_family_id")
    families = {row["source_family_id"] for row in all_rows}
    if heldout_source_family not in families:
        raise ValueError(f"unknown heldout source family: {heldout_source_family}")
    heldout = [row for row in all_rows if row["source_family_id"] == heldout_source_family]
    training = [row for row in all_rows if row["source_family_id"] != heldout_source_family]
    if not heldout or not training:
        raise ValueError("source-family holdout must leave non-empty train and dev splits")
    if {row["source_family_id"] for row in training} & {row["source_family_id"] for row in heldout}:
        raise ValueError("source-family leakage across the leave-one-family-out split")
    return training, heldout


def select_full_sequence_windows(
    windows: list[list[int]],
    *,
    target_budget: int,
    vocab_size: int,
    seed: int,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[tuple[int, ...], int]]]:
    """Select whole causal contexts up to an exact next-codepoint target budget."""
    if isinstance(target_budget, bool) or not isinstance(target_budget, int) or target_budget < 1:
        raise ValueError("target_budget must be a positive integer")
    order = list(range(len(windows)))
    random.Random(seed).shuffle(order)
    selected: list[tuple[list[int], list[int]]] = []
    exposures: list[tuple[tuple[int, ...], int]] = []
    remaining = target_budget

    for index in order:
        window = windows[index]
        if len(window) < 2:
            continue
        inputs = list(window[:-1])
        targets = list(window[1:])
        eligible = [
            pos for pos, token in enumerate(targets)
            if UNICODE_UNK_ID <= token < vocab_size and token not in (PAD_ID, BOS_ID, EOS_ID)
        ]
        if not eligible:
            continue
        take = min(remaining, len(eligible))
        last_pos = eligible[take - 1]
        inputs = inputs[:last_pos + 1]
        targets = targets[:last_pos + 1]
        selected.append((inputs, targets))
        for pos in eligible[:take]:
            exposures.append((tuple(window[:pos + 1]), int(window[pos + 1])))
        remaining -= take
        if remaining == 0:
            break

    if remaining:
        raise ValueError(
            f"insufficient eligible codepoints for target budget: missing {remaining}"
        )
    return selected, exposures


def estimate_gru_compute(*, padded_positions: int, nonpadding_positions: int,
                         dimension: int, hidden_size: int, vocab_size: int,
                         depths: int = 3) -> dict:
    """Transparent analytical MAC/FLOP estimate; not a profiler measurement."""
    gru_macs_per_position = 3 * (dimension * hidden_size + hidden_size * hidden_size)
    gru_macs_per_position += (depths - 1) * 3 * (hidden_size * hidden_size + hidden_size * hidden_size)
    head_macs_per_position = depths * (hidden_size * dimension + dimension * vocab_size)
    macs_per_position = gru_macs_per_position + head_macs_per_position

    def counts(positions: int):
        forward_macs = positions * macs_per_position
        return {
            "forward_macs": forward_macs,
            "approx_training_flops": forward_macs * 3 * 2,
        }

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


def collate_full_sequences(rows, *, max_seq_len: int):
    if not rows:
        raise ValueError("cannot collate an empty sequence batch")
    width = max(len(inputs) for inputs, _ in rows)
    if width > max_seq_len:
        raise ValueError("sequence exceeds configured max_seq_len")
    inputs = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
    targets = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
    for index, (source, target) in enumerate(rows):
        if len(source) != len(target) or not source:
            raise ValueError("causal input and target sequences must have equal nonzero length")
        inputs[index, :len(source)] = torch.tensor(source, dtype=torch.long)
        targets[index, :len(target)] = torch.tensor(target, dtype=torch.long)
    return inputs, targets


@torch.no_grad()
def evaluate_causal(model, examples, *, batch_size: int) -> dict:
    """Evaluate next-codepoint predictions from real prefixes, never a MASK token."""
    model.eval()
    sums = [0.0] * model.max_depth
    correct = [0] * model.max_depth
    count = 0
    for start in range(0, len(examples), batch_size):
        rows = examples[start:start + batch_size]
        width = max(len(prefix) for prefix, _ in rows)
        inputs = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
        positions, targets = [], []
        for row_index, (prefix, target) in enumerate(rows):
            if not prefix:
                raise ValueError("causal evaluation requires a non-empty prefix")
            inputs[row_index, :len(prefix)] = torch.tensor(prefix, dtype=torch.long)
            positions.append(len(prefix) - 1)
            targets.append(int(target))
        output = model(inputs, mask_ratio=0.0, depths=tuple(range(1, model.max_depth + 1)))
        row_ids = torch.arange(len(rows))
        pos_ids = torch.tensor(positions, dtype=torch.long)
        target_ids = torch.tensor(targets, dtype=torch.long)
        for depth, logits in enumerate(output["logits_by_depth"]):
            selected = _mask_non_target_logits(logits[row_ids, pos_ids].float())
            sums[depth] += float(torch.nn.functional.cross_entropy(
                selected, target_ids, reduction="sum",
            ).item())
            correct[depth] += int((selected.argmax(dim=-1) == target_ids).sum().item())
        count += len(rows)
    return {
        str(depth + 1): {
            "nll_bits_per_codepoint": sums[depth] / max(1, count) / math.log(2.0),
            "top1_accuracy": correct[depth] / max(1, count),
        }
        for depth in range(model.max_depth)
    }


@torch.no_grad()
def prompt_conditioning_causal(model, vocabulary, prompts, *, generation_tokens: int) -> dict:
    """Generate greedily and report learned distributions separately from decoded suffixes."""
    distributions, generated_texts, top1_ids, rows, metric_rows = [], [], [], [], []
    for prompt_index, item in enumerate(prompts):
        payload, unknown = vocabulary.encode(item["text"], add_special_tokens=False)
        prefix = [BOS_ID, *payload]
        if len(prefix) + generation_tokens > model.config.max_seq_len:
            continue
        ids = torch.tensor([prefix], dtype=torch.long)
        logits = model(ids, mask_ratio=0.0, depths=(model.max_depth,))["logits_by_depth"][-1][0, -1].float()
        logits = _mask_non_target_logits(logits.unsqueeze(0))[0]
        probabilities = torch.softmax(logits, dim=-1)
        distributions.append(probabilities)
        top1_ids.append(int(probabilities.argmax().item()))

        generated = list(prefix)
        for _ in range(generation_tokens):
            current = torch.tensor([generated], dtype=torch.long)
            step_logits = model(current, mask_ratio=0.0, depths=(model.max_depth,))["logits_by_depth"][-1][0, -1].float()
            step_logits = _mask_non_target_logits(step_logits.unsqueeze(0))[0]
            generated.append(int(step_logits.argmax().item()))
        suffix_ids = generated[len(prefix):]
        suffix_text, unknown_output = vocabulary.decode(suffix_ids)
        generated_texts.append(suffix_text)
        row = {
            "prompt": item["text"],
            "prompt_unknown_codepoints": unknown,
            "next_token_top1_id": top1_ids[-1],
            "generated_suffix": suffix_text,
            "generated_unknown_codepoints": unknown_output,
            "generated_token_ids": suffix_ids,
            "stratum": item.get("stratum", item.get("kind", "unspecified")),
            "prompt_id": item.get("prompt_id", f"prompt-{prompt_index}"),
            "source_family_id": item.get("source_family_id", "unknown"),
        }
        rows.append(row)
        metric_row = {
            "stratum": row["stratum"],
            "prompt_id": row["prompt_id"],
            "source_family_id": row["source_family_id"],
            "probabilities": probabilities.cpu().tolist(),
            "generated_token_ids": suffix_ids,
            "generated_text": suffix_text,
        }
        if item.get("target_id") is not None:
            metric_row["target_id"] = int(item["target_id"])
        metric_rows.append(metric_row)

    jsd_values = []
    for left in range(len(distributions)):
        for right in range(left + 1, len(distributions)):
            p, q = distributions[left], distributions[right]
            midpoint = 0.5 * (p + q)
            jsd = 0.5 * torch.sum(p * (
                torch.log(p.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))
            ))
            jsd += 0.5 * torch.sum(q * (
                torch.log(q.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))
            ))
            jsd_values.append(float(jsd.item()))
    return {
        "prompt_count": len(rows),
        "distinct_next_token_top1_count": len(set(top1_ids)),
        "mean_pairwise_next_token_jsd_nats": sum(jsd_values) / max(1, len(jsd_values)),
        "distinct_generated_suffix_count": len(set(generated_texts)),
        "mean_generated_unknown_codepoints": (
            sum(row["generated_unknown_codepoints"] for row in rows) / max(1, len(rows))
        ),
        "domain_stratified_metrics": stratified_generation_report(
            metric_rows, unk_token_id=UNICODE_UNK_ID, eos_token_id=EOS_ID,
        ),
        "rows": rows,
    }



def chunk_full_sequence_rows(
    rows: list[tuple[list[int], list[int]]],
    *,
    max_targets_per_chunk: int,
) -> list[tuple[list[int], list[int]]]:
    """Split supervision into small updates while retaining each chunk's causal prefix.

    Earlier target slots are PAD-masked, but their corresponding input tokens remain
    visible as context. Every eligible target is supervised exactly once.
    """
    if isinstance(max_targets_per_chunk, bool) or not isinstance(max_targets_per_chunk, int) or max_targets_per_chunk < 1:
        raise ValueError("max_targets_per_chunk must be a positive integer")
    chunks = []
    for inputs, targets in rows:
        if len(inputs) != len(targets) or not inputs:
            raise ValueError("causal input and target sequences must have equal nonzero length")
        eligible = [
            pos for pos, token in enumerate(targets)
            if token >= UNICODE_UNK_ID and token not in (PAD_ID, BOS_ID, EOS_ID)
        ]
        for offset in range(0, len(eligible), max_targets_per_chunk):
            selected = eligible[offset:offset + max_targets_per_chunk]
            first, last = selected[0], selected[-1] + 1
            chunk_targets = [PAD_ID] * first + list(targets[first:last])
            chunks.append((list(inputs[:last]), chunk_targets))
    return chunks


def train_experiment(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 10,
    batch_size: int = 1,
    max_targets_per_update: int = 32,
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
    heldout_source_family: str | None = None,
) -> dict:
    if epochs < 1 or batch_size < 1 or generation_tokens < 1 or max_targets_per_update < 1:
        raise ValueError("epochs, batch_size, generation_tokens, and max_targets_per_update must be positive")
    if not 0.0 <= unk_target_weight <= 1.0:
        raise ValueError("unk_target_weight must be in [0, 1]")

    snapshot, train_rows, dev_rows = load_source_text_seed(
        corpus_dir, license_cohort="CC0-1.0",
    )
    train_rows, dev_rows = partition_source_family_holdout(
        list(train_rows), list(dev_rows), heldout_source_family,
    )
    train_source_families = sorted({row["source_family_id"] for row in train_rows})
    dev_source_families = sorted({row["source_family_id"] for row in dev_rows})
    if set(train_source_families) & set(dev_source_families):
        raise ValueError("source-family leakage across the training/evaluation split")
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
        vocabulary,
        dimension=dimension,
        hidden_size=hidden_size,
        max_seq_len=max_seq_len,
        max_depth=3,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    fit_started = time.perf_counter()
    epoch_reports = []
    all_exposures = []
    optimizer_steps = 0
    padded_positions_processed = 0
    nonpadding_positions_processed = 0

    for epoch in range(epochs):
        model.train()
        rows, exposures = select_full_sequence_windows(
            train_windows,
            target_budget=max_train_targets_per_epoch,
            vocab_size=vocabulary.vocab_size,
            seed=seed + epoch * 1009,
        )
        all_exposures.extend(exposures)
        rows = chunk_full_sequence_rows(
            rows, max_targets_per_chunk=max_targets_per_update,
        )
        order = list(range(len(rows)))
        random.Random(seed + epoch * 17).shuffle(order)
        shuffled = [rows[index] for index in order]
        loss_sum = 0.0
        seen = 0

        for start in range(0, len(shuffled), batch_size):
            inputs, targets = collate_full_sequences(
                shuffled[start:start + batch_size], max_seq_len=max_seq_len,
            )
            valid = targets.ge(UNICODE_UNK_ID) & targets.lt(vocabulary.vocab_size)
            if not bool(valid.any()):
                continue
            padded_positions_processed += inputs.numel()
            nonpadding_positions_processed += int(inputs.ne(PAD_ID).sum().item())
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
            losses = []
            for logits in output["logits_by_depth"]:
                selected_logits = logits[valid].float()
                selected_targets = targets[valid]
                selected_logits = _mask_non_target_logits(selected_logits)
                losses.append(_weighted_target_cross_entropy(
                    selected_logits,
                    selected_targets,
                    unk_target_weight=unk_target_weight,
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
            "dev_causal": evaluate_causal(
                model, dev_examples, batch_size=batch_size,
            ),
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
    # Bound pairwise distribution diagnostics to a fixed prompt budget when a
    # held-out family contains hundreds of records. Rows were shuffled above,
    # so this deterministic prefix is a seed-specific sample of the family.
    prompt_rows = dev_rows[:12]
    prompts = sample_known_prompts(
        prompt_rows, vocabulary, per_record=2,
        max_chars=min(8, generation_tokens), seed=seed + 101,
    )
    prompt_report = prompt_conditioning_causal(
        model, vocabulary, prompts, generation_tokens=generation_tokens,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"full-sequence-gru-seed-{seed}.pt"
    torch.save({
        "format": "zhouyi-ai.full-sequence-causal-gru-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension, "hidden_size": hidden_size,
            "max_seq_len": max_seq_len, "max_depth": 3,
        },
        "training_config": {
            "epochs": epochs, "batch_size": batch_size, "seed": seed,
            "max_train_targets_per_epoch": max_train_targets_per_epoch,
            "max_targets_per_update": max_targets_per_update,
            "max_vocab_chars": max_vocab_chars,
            "unk_target_weight": unk_target_weight,
            "learning_rate": learning_rate,
            "objective": "full-sequence causal next-codepoint CE at every eligible position",
            "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip_norm": 1.0,
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    compute_estimate = estimate_gru_compute(
        padded_positions=padded_positions_processed,
        nonpadding_positions=nonpadding_positions_processed,
        dimension=dimension, hidden_size=hidden_size,
        vocab_size=vocabulary.vocab_size,
    )
    report = {
        "benchmark_id": "zhouyi-ai.full-sequence-causal-gru-v1",
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "dev_examples": len(dev_examples), "epochs": epochs, "seed": seed,
            "max_train_targets_per_epoch": max_train_targets_per_epoch,
            "total_training_target_exposures": len(all_exposures),
            "max_targets_per_update": max_targets_per_update,
            "optimizer_steps": optimizer_steps,
            "training_exposure_sha256": exposure_sha,
            "vocabulary_size": vocabulary.vocab_size,
            "heldout_source_family": heldout_source_family,
            "train_source_families": train_source_families,
            "dev_source_families": dev_source_families,
            "known_prompt_source_record_count": len(prompt_rows),
            "future_context_visible": False,
            "locked_test_opened": False,
        },
        "source_seed_manifest_sha256": (
            snapshot.get("manifest", {}).get("unsupervised_pretraining_admission", {})
            .get("source_seed_manifest_sha256")
        ),
        "parameter_count": model.parameter_count(),
        "classiang_reference_parameter_count": CLASSIANG_REFERENCE_PARAMETERS,
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds_including_epoch_dev_evaluation": fit_wall_seconds,
        "input_position_accounting": {
            "padded_positions_processed": padded_positions_processed,
            "nonpadding_positions_processed": nonpadding_positions_processed,
            "padding_fraction": (padded_positions_processed - nonpadding_positions_processed) / max(1, padded_positions_processed),
            "compute_estimate": compute_estimate,
        },
        "checkpoint_sha256": _sha256(checkpoint_path),
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "final_dev": final_eval,
        "known_prompt_conditioning": prompt_report,
        "epochs_report": epoch_reports,
        "claim_boundary": (
            "Full-sequence causal GRU trained on an admitted CC0 cohort. "
            "This is a controlled objective experiment, not evidence of semantic "
            "quality or general language competence."
        ),
    }
    report_path = output_dir / f"full-sequence-gru-seed-{seed}-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": seed,
        "parameter_count": report["parameter_count"],
        "final_dev": final_eval,
        "exposure_matched_bigram": matched_baseline,
        "prompt_conditioning": {
            key: value for key, value in prompt_report.items() if key != "rows"
        },
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds": fit_wall_seconds,
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-targets-per-update", type=int, default=32)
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
    parser.add_argument("--heldout-source-family", default=None)
    args = parser.parse_args()
    train_experiment(
        args.corpus_dir, args.output_dir, epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, max_train_targets_per_epoch=args.max_train_targets_per_epoch,
        max_targets_per_update=args.max_targets_per_update,
        max_dev_examples=args.max_dev_examples, max_vocab_chars=args.max_vocab_chars,
        dimension=args.dimension, hidden_size=args.hidden_size, max_seq_len=args.max_seq_len,
        generation_tokens=args.generation_tokens, unk_target_weight=args.unk_target_weight,
        learning_rate=args.learning_rate,
        heldout_source_family=args.heldout_source_family,
    )


if __name__ == "__main__":
    main()
