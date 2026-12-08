"""Parameter-matched causal Transformer control for native Unicode language learning.

This is a small, deliberately conservative attention baseline. It keeps the
current train-only Unicode codepoint vocabulary and causal prefix-target
protocol while changing the token mixer from recurrent state to causal
self-attention. It is a control, not a proposed production architecture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts
from prototype.classiang_unicode_prefix_gru_baseline import (
    CLASSIANG_REFERENCE_PARAMETERS,
    _baseline_counts,
    _baseline_metrics,
    _exposure_matched_counts,
    _mask_non_target_logits,
    _weighted_target_cross_entropy,
)
from prototype.classiang_unicode_full_sequence_gru import (
    evaluate_causal,
    prompt_conditioning_causal,
    select_full_sequence_windows,
)
from prototype.classiang_unicode_sparse_causal_prefix_gru import _collate_sparse_prefixes
from prototype.classiang_unicode_prefix_next_token import _bounded_examples, _examples
from prototype.classiang_unicode_wavefront import PAD_ID, UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import _windows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CausalTransformerBlock(nn.Module):
    """Pre-sized Transformer block with explicit causal and padding masks."""

    def __init__(self, *, dimension: int, heads: int, feedforward: int) -> None:
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by attention heads")
        self.attention = nn.MultiheadAttention(
            embed_dim=dimension,
            num_heads=heads,
            dropout=0.0,
            batch_first=True,
        )
        self.norm_attention = nn.LayerNorm(dimension)
        self.feedforward_in = nn.Linear(dimension, feedforward)
        self.feedforward_out = nn.Linear(feedforward, dimension)
        self.norm_feedforward = nn.LayerNorm(dimension)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.attention(
            hidden,
            hidden,
            hidden,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden = self.norm_attention(hidden + attended)
        transformed = self.feedforward_out(F.gelu(self.feedforward_in(hidden)))
        return self.norm_feedforward(hidden + transformed)


class ParameterMatchedCausalTransformer(nn.Module):
    """Three-block causal Transformer with tied token/output embeddings."""

    model_type = "zhouyi-ai.parameter-matched-causal-transformer-v1"

    def __init__(
        self,
        vocabulary: UnicodeCharacterVocabulary,
        *,
        dimension: int = 32,
        heads: int = 4,
        feedforward: int = 64,
        max_seq_len: int = 128,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        if not isinstance(vocabulary, UnicodeCharacterVocabulary):
            raise TypeError("vocabulary must be UnicodeCharacterVocabulary")
        if dimension < 1 or heads < 1 or dimension % heads:
            raise ValueError("dimension and heads must be positive and divisible")
        if feedforward < 1 or max_seq_len < 2 or num_layers != 3:
            raise ValueError("feedforward must be positive, max_seq_len >= 2, and num_layers=3")
        self.vocabulary = vocabulary
        self.vocab_size = vocabulary.vocab_size
        self.max_depth = num_layers
        self.config = SimpleNamespace(
            d_model=dimension,
            max_seq_len=max_seq_len,
            heads=heads,
            feedforward=feedforward,
        )
        self.token_embedding = nn.Embedding(
            self.vocab_size, dimension, padding_idx=PAD_ID,
        )
        self.position_embedding = nn.Embedding(max_seq_len, dimension)
        # PyTorch's default nn.Embedding initialization has unit-scale variance.
        # That is pathological when the token matrix is also the output head:
        # initial logits saturate the softmax and collapse next-token predictions.
        # Use the conventional small Transformer initialization and keep PAD fixed.
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[PAD_ID].zero_()
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(
                dimension=dimension,
                heads=heads,
                feedforward=feedforward,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(dimension)
        self.output_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mask_ratio: float | torch.Tensor = 0.0,
        depths: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("input_ids must have [batch,time] shape")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use integer dtype")
        batch, time = input_ids.shape
        if batch < 1 or time < 1 or time > self.config.max_seq_len:
            raise ValueError("input shape is outside configured bounds")
        if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids >= self.vocab_size)):
            raise ValueError("token ID is outside the Unicode vocabulary")
        if torch.is_tensor(mask_ratio):
            if mask_ratio.numel() and bool(torch.any(mask_ratio != 0)):
                raise ValueError("causal Transformer control requires zero noise")
        elif isinstance(mask_ratio, bool) or float(mask_ratio) != 0.0:
            raise ValueError("causal Transformer control requires zero noise")

        pad_seen = input_ids.eq(PAD_ID).cummax(dim=1).values
        if bool(torch.any(pad_seen & input_ids.ne(PAD_ID))):
            raise ValueError("PAD tokens must be right-padded")
        valid = input_ids.ne(PAD_ID)
        if bool(torch.any(valid.sum(dim=1).eq(0))):
            raise ValueError("each sequence must contain a non-padding token")

        if depths is None:
            requested = tuple(range(1, self.max_depth + 1))
        else:
            requested = tuple(depths)
            if (
                not requested
                or tuple(sorted(set(requested))) != requested
                or any(isinstance(depth, bool) or not isinstance(depth, int)
                       or not 1 <= depth <= self.max_depth for depth in requested)
            ):
                raise ValueError("depths must be unique, increasing values in [1, max_depth]")

        positions = torch.arange(time, device=input_ids.device)
        active = valid.unsqueeze(-1).to(dtype=self.token_embedding.weight.dtype)
        hidden = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions).unsqueeze(0)
        ) * active
        causal_mask = torch.triu(
            torch.ones((time, time), dtype=torch.bool, device=input_ids.device),
            diagonal=1,
        )
        key_padding_mask = ~valid
        requested_set = set(requested)
        logits_by_depth = []
        latents_by_depth = []
        for index, block in enumerate(self.blocks, start=1):
            hidden = block(
                hidden,
                causal_mask=causal_mask,
                key_padding_mask=key_padding_mask,
            ) * active
            if index in requested_set:
                normalized = self.final_norm(hidden)
                logits = F.linear(normalized, self.token_embedding.weight, self.output_bias)
                logits_by_depth.append(logits)
                latents_by_depth.append(hidden)
        return {
            "depths": requested,
            "logits_by_depth": tuple(logits_by_depth),
            "latents_by_depth": tuple(latents_by_depth),
            "max_depth": self.max_depth,
        }


def estimate_transformer_compute(
    *,
    padded_positions: int,
    nonpadding_positions: int,
    padded_attention_pairs: int,
    nonpadding_attention_pairs: int,
    dimension: int,
    feedforward: int,
    vocab_size: int,
    layers: int = 3,
) -> dict[str, Any]:
    """Analytic dense-attention MAC/FLOP estimate; not a profiler measurement."""
    projection_macs_per_position = layers * (
        4 * dimension * dimension
        + 2 * dimension * feedforward
        + dimension * vocab_size
    )
    attention_macs_per_pair = layers * 2 * dimension

    def counts(positions: int, attention_pairs: int) -> dict[str, int]:
        macs = (
            positions * projection_macs_per_position
            + attention_pairs * attention_macs_per_pair
        )
        return {
            "forward_macs": macs,
            "approx_training_flops": macs * 6,
        }

    return {
        "method": "analytic dense multi-head attention + FFN + tied vocabulary projection",
        "assumptions": [
            "Q/K/V and output projections counted as 4*d_model^2 MACs per token/layer",
            "FFN counted as 2*d_model*d_ff MACs per token/layer",
            "QK and attention-value products counted as 2*d_model MACs per query-key pair/layer",
            "vocabulary projection counted at every token and every supervised depth",
            "one multiply-accumulate is two FLOPs",
            "training forward+backward approximated as 3x forward MACs",
            "LayerNorm, embeddings, softmax, masking, optimizer and kernel overhead omitted",
        ],
        "padded": counts(padded_positions, padded_attention_pairs),
        "nonpadding_lower_bound": counts(nonpadding_positions, nonpadding_attention_pairs),
        "padded_attention_pairs": padded_attention_pairs,
        "nonpadding_attention_pairs": nonpadding_attention_pairs,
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
    heads: int = 4,
    feedforward: int = 64,
    max_seq_len: int = 128,
    generation_tokens: int = 16,
    unk_target_weight: float = 0.25,
    learning_rate: float = 2e-4,
) -> dict[str, Any]:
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
    model = ParameterMatchedCausalTransformer(
        vocabulary,
        dimension=dimension,
        heads=heads,
        feedforward=feedforward,
        max_seq_len=max_seq_len,
        num_layers=3,
    )
    parameter_count = model.parameter_count()
    parameter_delta = parameter_count - CLASSIANG_REFERENCE_PARAMETERS
    if abs(parameter_delta) / CLASSIANG_REFERENCE_PARAMETERS > 0.02:
        raise RuntimeError(
            f"parameter matching failed: {parameter_count} vs {CLASSIANG_REFERENCE_PARAMETERS}"
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    epoch_reports = []
    all_exposures = []
    optimizer_steps = 0
    padded_positions = 0
    nonpadding_positions = 0
    padded_attention_pairs = 0
    nonpadding_attention_pairs = 0
    fit_started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        epoch_seed = seed + epoch * 1009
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
                    selected,
                    targets,
                    unk_target_weight=unk_target_weight,
                ))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            count = int(valid_targets.sum().item())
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
    torch.save({
        "format": "zhouyi-ai.parameter-matched-causal-transformer-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension,
            "heads": heads,
            "feedforward": feedforward,
            "max_seq_len": max_seq_len,
            "num_layers": 3,
            "dropout": 0.0,
            "tied_embeddings": True,
            "causal_attention": True,
        },
        "training_config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "max_train_examples": max_train_examples,
            "max_dev_examples": max_dev_examples,
            "max_vocab_chars": max_vocab_chars,
            "unk_target_weight": unk_target_weight,
            "learning_rate": learning_rate,
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "gradient_clip_norm": 1.0,
            "objective": "equal-weight next-codepoint CE at each causal Transformer depth",
            "training_exposure_sha256": hashlib.sha256(json.dumps(
                [[list(prefix), target] for prefix, target in all_exposures],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")).hexdigest(),
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    report = {
        "benchmark_id": "zhouyi-ai.parameter-matched-causal-transformer-v1",
        "protocol": {
            "train_records": len(train_rows),
            "dev_records": len(dev_rows),
            "train_windows": len(train_windows),
            "dev_windows": len(dev_windows),
            "dev_examples": len(dev_examples),
            "epochs": epochs,
            "seed": seed,
            "max_train_examples_per_epoch": max_train_examples,
            "total_training_target_exposures": len(all_exposures),
            "unique_prefix_target_examples": len(set(all_exposures)),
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
        "parameter_count": parameter_count,
        "classiang_reference_parameter_count": CLASSIANG_REFERENCE_PARAMETERS,
        "parameter_delta": parameter_delta,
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
            "Parameter-matched causal Transformer trained on an admitted CC0 cohort "
            "with the exact sparse real-prefix exposure sampler. This is an architecture "
            "control, not evidence of semantic quality or general intelligence."
        ),
    }
    report_path = output_dir / f"causal-transformer-seed-{seed}-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seed": seed,
        "parameter_count": parameter_count,
        "final_dev": final_eval,
        "matched_bigram": matched_baseline,
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds": fit_wall_seconds,
        "input_position_accounting": report["input_position_accounting"],
        "prompt_conditioning": {
            key: value for key, value in prompt_report.items() if key != "rows"
        },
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
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--feedforward", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--unk-target-weight", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    args = parser.parse_args()
    train_experiment(
        args.corpus_dir,
        args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_vocab_chars=args.max_vocab_chars,
        dimension=args.dimension,
        heads=args.heads,
        feedforward=args.feedforward,
        max_seq_len=args.max_seq_len,
        generation_tokens=args.generation_tokens,
        unk_target_weight=args.unk_target_weight,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
