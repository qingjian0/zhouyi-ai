"""Train a Unicode denoiser with an explicit prefix-to-next-codepoint objective.

Every training input contains only a real prefix followed by one MASK token.
No future target or future suffix token is visible to the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
from prototype.classiang_unicode_wavefront import (
    BOS_ID, EOS_ID, PAD_ID, UNICODE_UNK_ID, UnicodeCharacterVocabulary,
    generate_unicode_left_to_right_reference,
)
from prototype.classiang_unicode_wavefront_pretrain import _windows


NOISE_LEVELS = (0.25, 0.4125, 0.575, 0.7375, 0.9, 1.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _examples(windows, *, seed: int, all_positions: bool):
    rng = random.Random(seed)
    result = []
    for window_index, window in enumerate(windows):
        # Windows are [BOS, codepoints..., EOS]. EOS is not a prediction target
        # in this experiment because the existing generation API suppresses it.
        positions = list(range(1, len(window) - 1))
        if not positions:
            continue
        if not all_positions:
            # Multiple independently sampled prefix/target pairs per source
            # window improve coverage without exposing any future token.
            positions = rng.sample(positions, min(4, len(positions)))
        for position in positions:
            result.append((window[:position], int(window[position])))
    if not result:
        raise ValueError("no prefix-to-next-codepoint examples were constructed")
    return result


def _bounded_examples(examples, *, max_examples: int, seed: int):
    """Take a deterministic, without-replacement sample under an explicit budget.

    A zero budget preserves the complete example set. Positive budgets make
    train/dev evaluation cost predictable while retaining broad sample coverage.
    """
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 0:
        raise ValueError("max_examples must be a non-negative integer")
    rows = list(examples)
    if max_examples == 0 or len(rows) <= max_examples:
        return rows
    selected = sorted(random.Random(seed).sample(range(len(rows)), max_examples))
    return [rows[index] for index in selected]


def _batches(examples, *, batch_size: int, max_seq_len: int, seed: int, shuffle: bool):
    indices = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        rows = [examples[index] for index in indices[start:start + batch_size]]
        input_ids = torch.full((len(rows), max_seq_len), PAD_ID, dtype=torch.long)
        noise = torch.zeros((len(rows), max_seq_len), dtype=torch.float32)
        targets = torch.tensor([target for _, target in rows], dtype=torch.long)
        target_positions = []
        for row_index, (prefix, _) in enumerate(rows):
            position = len(prefix)
            if position >= max_seq_len:
                raise ValueError("prefix leaves no room for the next-token MASK")
            input_ids[row_index, :position] = torch.tensor(prefix, dtype=torch.long)
            input_ids[row_index, position] = -1  # replaced with model MASK by caller
            target_positions.append(position)
        yield input_ids, noise, targets, torch.tensor(target_positions, dtype=torch.long)


def _make_batch(examples, *, start, batch_size, max_seq_len, mask_token_id, noise_level):
    rows = examples[start:start + batch_size]
    input_ids = torch.full((len(rows), max_seq_len), PAD_ID, dtype=torch.long)
    noise = torch.zeros((len(rows), max_seq_len), dtype=torch.float32)
    targets = torch.tensor([target for _, target in rows], dtype=torch.long)
    positions = []
    for row_index, (prefix, _) in enumerate(rows):
        position = len(prefix)
        if position >= max_seq_len:
            raise ValueError("prefix leaves no room for next-token MASK")
        input_ids[row_index, :position] = torch.tensor(prefix, dtype=torch.long)
        input_ids[row_index, position] = mask_token_id
        noise[row_index, position] = float(noise_level)
        positions.append(position)
    return input_ids, noise, targets, torch.tensor(positions, dtype=torch.long)


def _baseline_counts(train_windows, vocab_size):
    unigram = Counter()
    bigram = Counter()
    context = Counter()
    for window in train_windows:
        for token in window:
            if token >= 3 and token < vocab_size:
                unigram[token] += 1
        for index in range(1, len(window) - 1):
            previous, target = window[index - 1], window[index]
            if 3 <= target < vocab_size:
                bigram[(previous, target)] += 1
                context[previous] += 1
    return unigram, bigram, context


def _baseline_metrics(examples, unigram, bigram, context, vocab_size):
    vocab = max(1, vocab_size - 3)
    total = sum(unigram.values())
    uni_nll = bi_nll = 0.0
    uni_correct = bi_correct = 0
    count = 0
    for prefix, target in examples:
        if target < 3:
            continue
        previous = prefix[-1]
        u = (unigram[target] + 0.5) / (total + 0.5 * vocab)
        u_best = max(range(3, vocab_size), key=lambda token: unigram[token])
        denom = context[previous] + 0.5 * vocab
        b = (bigram[(previous, target)] + 0.5) / denom
        b_best = max(range(3, vocab_size), key=lambda token: bigram[(previous, token)] + 0.5)
        uni_nll -= math.log(max(u, 1e-12))
        bi_nll -= math.log(max(b, 1e-12))
        uni_correct += int(u_best == target)
        bi_correct += int(b_best == target)
        count += 1
    return {
        "example_count": count,
        "unigram_nll_bits": uni_nll / max(1, count) / math.log(2),
        "unigram_top1_accuracy": uni_correct / max(1, count),
        "previous_codepoint_bigram_nll_bits": bi_nll / max(1, count) / math.log(2),
        "previous_codepoint_bigram_top1_accuracy": bi_correct / max(1, count),
    }


def _mask_non_target_logits(logits: torch.Tensor) -> torch.Tensor:
    """Exclude structural PAD/BOS/EOS IDs from next-codepoint predictions."""
    if logits.ndim != 2 or logits.shape[1] <= max(PAD_ID, BOS_ID, EOS_ID):
        raise ValueError("logits must be [batch,vocab] and include reserved token IDs")
    result = logits.clone()
    result[:, [PAD_ID, BOS_ID, EOS_ID]] = -torch.inf
    return result


def _weighted_target_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    unk_target_weight: float,
) -> torch.Tensor:
    """Normalize per-example CE while downweighting only UNK target rows.

    UNK remains a valid input/context token. A zero weight removes UNK-target
    examples from the objective but keeps their gradients exactly zero.
    """
    if isinstance(unk_target_weight, bool) or not isinstance(unk_target_weight, (int, float)):
        raise ValueError("unk_target_weight must be finite and in [0, 1]")
    if not math.isfinite(unk_target_weight) or not 0.0 <= unk_target_weight <= 1.0:
        raise ValueError("unk_target_weight must be finite and in [0, 1]")
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError("logits must be [batch,vocab] and targets must be [batch]")
    unmasked_logits = logits
    logits = _mask_non_target_logits(logits)
    losses = F.cross_entropy(logits, targets, reduction="none")
    weights = torch.where(
        targets.eq(UNICODE_UNK_ID),
        torch.as_tensor(float(unk_target_weight), device=losses.device, dtype=losses.dtype),
        torch.ones((), device=losses.device, dtype=losses.dtype),
    )
    denominator = weights.sum()
    if float(denominator.detach().item()) == 0.0:
        return unmasked_logits.sum() * 0.0
    return (losses * weights).sum() / denominator


@torch.no_grad()
def _evaluate(model, examples, *, batch_size, noise_level):
    model.eval()
    depth_sums = [0.0] * model.max_depth
    depth_correct = [0] * model.max_depth
    count = 0
    for start in range(0, len(examples), batch_size):
        inputs, noise, targets, positions = _make_batch(
            examples, start=start, batch_size=batch_size,
            max_seq_len=model.config.max_seq_len,
            mask_token_id=model.mask_token_id, noise_level=noise_level,
        )
        output = model(inputs, mask_ratio=noise, depths=tuple(range(1, model.max_depth + 1)))
        rows = torch.arange(len(targets))
        for depth, logits in enumerate(output["logits_by_depth"]):
            selected = _mask_non_target_logits(logits[rows, positions].float())
            depth_sums[depth] += float(F.cross_entropy(selected, targets, reduction="sum").item())
            depth_correct[depth] += int((selected.argmax(dim=-1) == targets).sum().item())
        count += len(targets)
    return {
        str(depth + 1): {
            "nll_bits_per_codepoint": depth_sums[depth] / max(1, count) / math.log(2),
            "top1_accuracy": depth_correct[depth] / max(1, count),
        } for depth in range(model.max_depth)
    }


def train_experiment(
    corpus_dir: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 20,
    batch_size: int = 16,
    dimension: int = 32,
    slots: int = 8,
    max_seq_len: int = 128,
    max_depth: int = 3,
    local_kernel_size: int = 5,
    learning_rate: float = 2e-4,
    seed: int = 17,
    generation_tokens: int = 16,
    max_train_examples: int = 0,
    max_dev_examples: int = 0,
    unk_target_weight: float = 1.0,
    max_vocab_chars: int = 1024,
    fusion_preactivation_scale: float = 1.0,
    depth_gate_mode: str = "learned",
):
    if (
        isinstance(unk_target_weight, bool)
        or not isinstance(unk_target_weight, (int, float))
        or not math.isfinite(unk_target_weight)
        or not 0.0 <= unk_target_weight <= 1.0
    ):
        raise ValueError("unk_target_weight must be finite and in [0, 1]")
    if isinstance(max_vocab_chars, bool) or not isinstance(max_vocab_chars, int) or max_vocab_chars < 1:
        raise ValueError("max_vocab_chars must be a positive integer")
    if (
        isinstance(fusion_preactivation_scale, bool)
        or not isinstance(fusion_preactivation_scale, (int, float))
        or not math.isfinite(fusion_preactivation_scale)
        or fusion_preactivation_scale <= 0.0
    ):
        raise ValueError("fusion_preactivation_scale must be finite and positive")
    if depth_gate_mode not in ("learned", "open"):
        raise ValueError("depth_gate_mode must be 'learned' or 'open'")
    for value, name in (
        (max_train_examples, "max_train_examples"),
        (max_dev_examples, "max_dev_examples"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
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
    train_examples_available = _examples(
        train_windows, seed=seed, all_positions=False,
    )
    train_eval = _bounded_examples(
        train_examples_available,
        max_examples=max_train_examples,
        seed=seed + 17,
    )
    dev_examples_available = _examples(
        dev_windows, seed=seed + 1, all_positions=True,
    )
    dev_examples = _bounded_examples(
        dev_examples_available,
        max_examples=max_dev_examples,
        seed=seed + 29,
    )

    torch.manual_seed(seed)
    model = NativeUnicodeLocalContextDenoiser(
        vocabulary, dimension=dimension, slots=slots,
        max_seq_len=max_seq_len, max_depth=max_depth,
        local_kernel_size=local_kernel_size,
        fusion_preactivation_scale=fusion_preactivation_scale,
        depth_gate_mode=depth_gate_mode,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01,
    )
    epoch_rows = []
    for epoch in range(epochs):
        model.train()
        epoch_examples_available = _examples(
            train_windows, seed=seed + epoch * 1009, all_positions=False,
        )
        examples = _bounded_examples(
            epoch_examples_available,
            max_examples=max_train_examples,
            seed=seed + epoch * 1009 + 17,
        )
        random.Random(seed + epoch).shuffle(examples)
        loss_sum = 0.0
        seen = 0
        for start in range(0, len(examples), batch_size):
            noise_level = NOISE_LEVELS[(start // batch_size + epoch) % len(NOISE_LEVELS)]
            inputs, noise, targets, positions = _make_batch(
                examples, start=start, batch_size=batch_size,
                max_seq_len=max_seq_len, mask_token_id=model.mask_token_id,
                noise_level=noise_level,
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs, mask_ratio=noise, depths=tuple(range(1, max_depth + 1)))
            rows = torch.arange(len(targets))
            losses = []
            for logits in output["logits_by_depth"]:
                selected = logits[rows, positions].float()
                losses.append(_weighted_target_cross_entropy(
                    selected, targets, unk_target_weight=unk_target_weight,
                ))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            seen += len(targets)
        eval_rows = {
            str(noise): _evaluate(model, dev_examples, batch_size=batch_size, noise_level=noise)
            for noise in (0.575, 1.0)
        }
        epoch_rows.append({
            "epoch": epoch + 1,
            "train_examples": seen,
            "train_nll_nats": loss_sum / max(1, seen),
            "train_unk_target_count": sum(target == UNICODE_UNK_ID for _, target in examples),
            "train_known_target_count": sum(target >= 4 for _, target in examples),
            "unk_target_weight": float(unk_target_weight),
            "dev_next_token": eval_rows,
        })

    unigram, bigram, context = _baseline_counts(train_windows, vocabulary.vocab_size)
    baseline = _baseline_metrics(
        dev_examples, unigram, bigram, context, vocabulary.vocab_size,
    )
    final_eval = {
        str(noise): _evaluate(model, dev_examples, batch_size=batch_size, noise_level=noise)
        for noise in NOISE_LEVELS
    }

    prompts = []
    for row in dev_rows[:12]:
        text = row["text"]
        prompt = text[:min(8, max(1, len(text) // 4))]
        if not prompt:
            continue
        payload, unknown = vocabulary.encode(prompt, add_special_tokens=False)
        prefix = torch.tensor([[BOS_ID, *payload]], dtype=torch.long)
        if prefix.shape[1] + generation_tokens > max_seq_len:
            continue
        prompts.append((prompt, prefix, unknown))
    generation = []
    distributions = []
    for prompt, prefix, unknown in prompts:
        mask = torch.full((1, 1), model.mask_token_id, dtype=torch.long)
        inputs = torch.cat((prefix, mask), dim=1)
        noise = torch.zeros_like(inputs, dtype=torch.float32)
        noise[:, -1] = 1.0
        logits = model(inputs, mask_ratio=noise, depths=(max_depth,))["logits_by_depth"][0][0, -1].float()
        logits[[PAD_ID, BOS_ID, EOS_ID]] = -torch.inf
        distributions.append(torch.softmax(logits, dim=-1))
        generated = generate_unicode_left_to_right_reference(
            model, prefix, max_new_tokens=generation_tokens,
            depth=max_depth, noise_level=1.0,
        )
        text_out, unknown_out = vocabulary.decode(generated[0, prefix.shape[1]:].tolist())
        generation.append({
            "prompt": prompt, "generated": text_out,
            "prompt_unknown_codepoints": unknown,
            "output_unknown_codepoints": unknown_out,
        })

    jsd = []
    for left in range(len(distributions)):
        for right in range(left + 1, len(distributions)):
            p, q = distributions[left], distributions[right]
            midpoint = (p + q) * 0.5
            value = 0.5 * torch.sum(p * (torch.log(p.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
            value += 0.5 * torch.sum(q * (torch.log(q.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
            jsd.append(float(value.item()))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "unicode-prefix-next-token.pt"
    torch.save({
        "format": "zhouyi-ai.unicode-prefix-next-token-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension, "slots": slots, "max_seq_len": max_seq_len,
            "max_depth": max_depth, "local_kernel_size": local_kernel_size,
            "fusion_preactivation_scale": float(fusion_preactivation_scale),
            "depth_gate_mode": depth_gate_mode,
        },
        "training_config": {
            "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
            "seed": seed, "max_train_examples": max_train_examples,
            "max_dev_examples": max_dev_examples,
            "unk_target_weight": float(unk_target_weight),
            "max_vocab_chars": max_vocab_chars,
            "fusion_preactivation_scale": float(fusion_preactivation_scale),
            "depth_gate_mode": depth_gate_mode,
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)
    report = {
        "benchmark_id": "zhouyi-ai.unicode-prefix-next-token-objective-v1",
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "train_examples_per_epoch": len(train_eval),
            "train_examples_available_per_epoch": len(train_examples_available),
            "max_train_examples_per_epoch": max_train_examples or None,
            "dev_next_token_examples": len(dev_examples),
            "dev_next_token_examples_available": len(dev_examples_available),
            "max_dev_next_token_examples": max_dev_examples or None,
            "epochs": epochs, "seed": seed, "noise_levels": list(NOISE_LEVELS),
            "unk_target_weight": float(unk_target_weight),
            "max_vocab_chars": max_vocab_chars,
            "fusion_preactivation_scale": float(fusion_preactivation_scale),
            "depth_gate_mode": depth_gate_mode,
            "vocabulary_size": vocabulary.vocab_size,
            "objective": "per-example cross entropy with optional UNK-target weight; UNK remains an allowed input/context token",
            "locked_test_opened": False,
            "future_context_visible": False,
            "target_policy": "one next Unicode codepoint after a visible prefix; no future codepoints or EOS targets",
        },
        "source_seed_manifest_sha256": snapshot["manifest"].get("unsupervised_pretraining_admission", {}).get("source_seed_manifest_sha256"),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "parameter_count": model.parameter_count(),
        "baseline": baseline,
        "final_dev_by_noise": final_eval,
        "epochs": epoch_rows,
        "generation": {
            "prompt_count": len(generation),
            "distinct_output_count": len({row["generated"] for row in generation}),
            "distinct_next_token_top1_count": len({int(x.argmax().item()) for x in distributions}),
            "mean_pairwise_next_token_jsd_nats": sum(jsd) / len(jsd) if jsd else 0.0,
            "rows": generation,
        },
        "claim_boundary": "A controlled prefix-to-next-codepoint objective experiment. It does not establish semantic quality, broad language competence, or generalization beyond the admitted corpus.",
    }
    report_path = output_dir / "unicode-prefix-next-token-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "baseline": baseline, "final_dev_by_noise": final_eval,
        "generation": {k: v for k, v in report["generation"].items() if k != "rows"},
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dimension", type=int, default=32)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--local-kernel-size", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--max-train-examples", type=int, default=0)
    parser.add_argument("--max-dev-examples", type=int, default=0)
    parser.add_argument("--unk-target-weight", type=float, default=1.0)
    parser.add_argument("--max-vocab-chars", type=int, default=1024)
    parser.add_argument("--fusion-preactivation-scale", type=float, default=1.0)
    parser.add_argument("--depth-gate-mode", choices=("learned", "open"), default="learned")
    args = parser.parse_args()
    train_experiment(
        args.corpus_dir, args.output_dir,
        epochs=args.epochs, batch_size=args.batch_size,
        dimension=args.dimension, slots=args.slots,
        max_seq_len=args.max_seq_len, max_depth=args.max_depth,
        local_kernel_size=args.local_kernel_size,
        learning_rate=args.learning_rate, seed=args.seed,
        generation_tokens=args.generation_tokens,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        unk_target_weight=args.unk_target_weight,
        max_vocab_chars=args.max_vocab_chars,
        fusion_preactivation_scale=args.fusion_preactivation_scale,
        depth_gate_mode=args.depth_gate_mode,
    )


if __name__ == "__main__":
    main()
