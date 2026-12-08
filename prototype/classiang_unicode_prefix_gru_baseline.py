"""Parameter-matched causal GRU baseline for the Classiang prefix objective.

The model uses the same train-only Unicode vocabulary, BOS/prefix/MASK inputs,
noise embedding, exact sampled prefix-target exposures, multi-depth CE objective,
UNK weighting, optimizer, and development cohort as the native Classiang
prefix experiments. It is a conventional unidirectional stacked GRU control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from prototype.classiang_native_language import BOS_ID, EOS_ID, PAD_ID
from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_prefix_next_token import (
    NOISE_LEVELS,
    _baseline_metrics,
    _baseline_counts,
    _bounded_examples,
    _examples,
    _make_batch,
    _mask_non_target_logits,
    _weighted_target_cross_entropy,
)
from prototype.classiang_unicode_prefix_diagnostic import sample_known_prompts
from prototype.classiang_unicode_wavefront import (
    UNICODE_UNK_ID,
    UnicodeCharacterVocabulary,
)
from prototype.classiang_unicode_wavefront_pretrain import _windows


CLASSIANG_REFERENCE_PARAMETERS = 62_692


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _exposure_matched_counts(exposures):
    unigram, bigram, context = Counter(), Counter(), Counter()
    for prefix, target in exposures:
        if target >= 3:
            if not prefix:
                raise ValueError("prefix-target exposure must have a non-empty prefix")
            previous = int(prefix[-1])
            target = int(target)
            unigram[target] += 1
            bigram[(previous, target)] += 1
            context[previous] += 1
    return unigram, bigram, context


class ParameterMatchedGRUPrefixModel(nn.Module):
    """Three-layer causal GRU with approximately the Classiang parameter count."""

    model_type = "zhouyi-ai.parameter-matched-gru-prefix-v1"

    def __init__(
        self,
        vocabulary: UnicodeCharacterVocabulary,
        *,
        dimension: int = 32,
        hidden_size: int = 36,
        max_seq_len: int = 128,
        max_depth: int = 3,
    ) -> None:
        super().__init__()
        if not isinstance(vocabulary, UnicodeCharacterVocabulary):
            raise TypeError("vocabulary must be UnicodeCharacterVocabulary")
        if dimension < 1 or hidden_size < 1 or max_seq_len < 2 or max_depth != 3:
            raise ValueError("dimension/hidden_size must be positive, max_seq_len >= 2, depth=3")
        self.vocabulary = vocabulary
        self.vocab_size = vocabulary.vocab_size
        self.mask_token_id = vocabulary.mask_token_id
        self.max_depth = max_depth
        self.config = SimpleNamespace(
            d_model=dimension,
            max_seq_len=max_seq_len,
            hidden_size=hidden_size,
        )
        self.token_embedding = nn.Embedding(
            self.vocab_size + 1, dimension, padding_idx=PAD_ID,
        )
        self.position_embedding = nn.Embedding(max_seq_len, dimension)
        self.noise_level_embedding = nn.Linear(1, dimension, bias=False)
        self.recurrent_layers = nn.ModuleList([
            nn.GRU(
                input_size=dimension if layer == 0 else hidden_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                bias=True,
            )
            for layer in range(max_depth)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(max_depth)
        ])
        self.output_projection = nn.Linear(hidden_size, dimension)
        self.output_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _noise_tensor(self, mask_ratio, input_ids: torch.Tensor) -> torch.Tensor:
        batch, time = input_ids.shape
        dtype = self.token_embedding.weight.dtype
        device = input_ids.device
        if isinstance(mask_ratio, bool):
            raise ValueError("mask_ratio must be finite and in [0, 1]")
        if isinstance(mask_ratio, (int, float)):
            if not math.isfinite(float(mask_ratio)) or not 0.0 <= float(mask_ratio) <= 1.0:
                raise ValueError("mask_ratio must be finite and in [0, 1]")
            return torch.full((batch, time, 1), float(mask_ratio), device=device, dtype=dtype)
        if not torch.is_tensor(mask_ratio):
            raise TypeError("mask_ratio must be a number or tensor")
        if mask_ratio.ndim == 0:
            noise = mask_ratio.to(device=device, dtype=dtype).view(1, 1, 1).expand(batch, time, 1)
        elif tuple(mask_ratio.shape) == (batch,):
            noise = mask_ratio.to(device=device, dtype=dtype).view(batch, 1, 1).expand(batch, time, 1)
        elif tuple(mask_ratio.shape) == (batch, time):
            noise = mask_ratio.to(device=device, dtype=dtype).unsqueeze(-1)
        else:
            raise ValueError("mask_ratio tensor must be scalar, [batch], or [batch,time]")
        if not bool(torch.isfinite(noise).all()) or bool(torch.any(noise < 0)) or bool(torch.any(noise > 1)):
            raise ValueError("mask_ratio values must be finite and in [0, 1]")
        return noise

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        mask_ratio: float | torch.Tensor = 0.5,
        depths: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("input_ids must have [batch,time] shape")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use integer dtype")
        batch, time = input_ids.shape
        if batch < 1 or time < 1 or time > self.config.max_seq_len:
            raise ValueError("input shape is outside configured bounds")
        if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids > self.mask_token_id)):
            raise ValueError("token ID is outside Unicode vocabulary plus MASK")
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

        noise = self._noise_tensor(mask_ratio, input_ids)
        positions = torch.arange(time, device=input_ids.device)
        active = valid.unsqueeze(-1).to(dtype=self.token_embedding.weight.dtype)
        hidden = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions).unsqueeze(0)
            + self.noise_level_embedding(noise)
        ) * active

        requested_set = set(requested)
        logits_by_depth = []
        latents_by_depth = []
        for index, (recurrent, norm) in enumerate(zip(self.recurrent_layers, self.layer_norms), start=1):
            hidden, _ = recurrent(hidden)
            hidden = norm(hidden) * active
            if index in requested_set:
                projected = self.output_projection(hidden)
                logits = F.linear(
                    projected,
                    self.token_embedding.weight[:self.vocab_size],
                    self.output_bias,
                )
                logits_by_depth.append(logits)
                latents_by_depth.append(hidden)
        return {
            "depths": requested,
            "logits_by_depth": tuple(logits_by_depth),
            "latents_by_depth": tuple(latents_by_depth),
            "max_depth": self.max_depth,
        }


@torch.no_grad()
def _evaluate(model, examples, *, batch_size: int, noise_level: float) -> dict[str, Any]:
    model.eval()
    sums = [0.0] * model.max_depth
    correct = [0] * model.max_depth
    count = 0
    for start in range(0, len(examples), batch_size):
        inputs, noise, targets, positions = _make_batch(
            examples,
            start=start,
            batch_size=batch_size,
            max_seq_len=model.config.max_seq_len,
            mask_token_id=model.mask_token_id,
            noise_level=noise_level,
        )
        output = model(
            inputs,
            mask_ratio=noise,
            depths=tuple(range(1, model.max_depth + 1)),
        )
        rows = torch.arange(len(targets))
        for depth, logits in enumerate(output["logits_by_depth"]):
            selected = _mask_non_target_logits(logits[rows, positions].float())
            sums[depth] += float(F.cross_entropy(selected, targets, reduction="sum").item())
            correct[depth] += int((selected.argmax(dim=-1) == targets).sum().item())
        count += len(targets)
    return {
        str(depth + 1): {
            "nll_bits_per_codepoint": sums[depth] / max(1, count) / math.log(2.0),
            "top1_accuracy": correct[depth] / max(1, count),
        }
        for depth in range(model.max_depth)
    }


@torch.no_grad()
def _prompt_conditioning(model, vocabulary, prompts, *, generation_tokens: int) -> dict[str, Any]:
    distributions = []
    generated_texts = []
    top1_ids = []
    rows = []

    for item in prompts:
        payload, unknown = vocabulary.encode(item["text"], add_special_tokens=False)
        prefix = [BOS_ID, *payload]
        ids = torch.tensor([[*prefix, model.mask_token_id]], dtype=torch.long)
        noise = torch.zeros_like(ids, dtype=torch.float32)
        noise[:, -1] = 1.0
        logits = model(ids, mask_ratio=noise, depths=(model.max_depth,))["logits_by_depth"][-1][0, -1].float()
        logits = _mask_non_target_logits(logits.unsqueeze(0))[0]
        probabilities = torch.softmax(logits, dim=-1)
        distributions.append(probabilities)
        top1_ids.append(int(probabilities.argmax().item()))

        generated = list(prefix)
        for _ in range(generation_tokens):
            step_ids = torch.tensor([[*generated, model.mask_token_id]], dtype=torch.long)
            step_noise = torch.zeros_like(step_ids, dtype=torch.float32)
            step_noise[:, -1] = 1.0
            step_logits = model(
                step_ids,
                mask_ratio=step_noise,
                depths=(model.max_depth,),
            )["logits_by_depth"][-1][0, -1].float()
            step_logits = _mask_non_target_logits(step_logits.unsqueeze(0))[0]
            token = int(step_logits.argmax().item())
            generated.append(token)
        suffix_text, unknown_output = vocabulary.decode(generated[len(prefix):])
        generated_texts.append(suffix_text)
        rows.append({
            "prompt": item["text"],
            "prompt_unknown_codepoints": unknown,
            "next_token_top1_id": top1_ids[-1],
            "generated_suffix": suffix_text,
            "generated_unknown_codepoints": unknown_output,
        })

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
        "prompt_count": len(prompts),
        "distinct_next_token_top1_count": len(set(top1_ids)),
        "mean_pairwise_next_token_jsd_nats": sum(jsd_values) / max(1, len(jsd_values)),
        "distinct_generated_suffix_count": len(set(generated_texts)),
        "mean_generated_unknown_codepoints": (
            sum(row["generated_unknown_codepoints"] for row in rows) / max(1, len(rows))
        ),
        "rows": rows,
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
    model = ParameterMatchedGRUPrefixModel(
        vocabulary,
        dimension=dimension,
        hidden_size=hidden_size,
        max_seq_len=max_seq_len,
        max_depth=3,
    )
    target_parameter_delta = model.parameter_count() - CLASSIANG_REFERENCE_PARAMETERS
    if abs(target_parameter_delta) / CLASSIANG_REFERENCE_PARAMETERS > 0.02:
        raise RuntimeError(
            f"parameter matching failed: {model.parameter_count()} vs "
            f"{CLASSIANG_REFERENCE_PARAMETERS}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01,
    )
    epoch_rows = []
    all_exposures = []
    optimizer_steps = 0
    fit_started = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        epoch_seed = seed + epoch * 1009
        examples = _bounded_examples(
            _examples(train_windows, seed=epoch_seed, all_positions=False),
            max_examples=max_train_examples,
            seed=epoch_seed + 17,
        )
        random.Random(seed + epoch).shuffle(examples)
        all_exposures.extend((tuple(prefix), int(target)) for prefix, target in examples)
        loss_sum = 0.0
        seen = 0

        for batch_index, start in enumerate(range(0, len(examples), batch_size)):
            noise_level = NOISE_LEVELS[(batch_index + epoch) % len(NOISE_LEVELS)]
            inputs, noise, targets, positions = _make_batch(
                examples,
                start=start,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                mask_token_id=model.mask_token_id,
                noise_level=noise_level,
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(
                inputs,
                mask_ratio=noise,
                depths=(1, 2, 3),
            )
            row_indices = torch.arange(len(targets))
            losses = []
            for logits in output["logits_by_depth"]:
                selected = logits[row_indices, positions].float()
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
            loss_sum += float(loss.item()) * len(targets)
            seen += len(targets)

        epoch_rows.append({
            "epoch": epoch + 1,
            "training_examples": seen,
            "train_loss_nats_per_example": loss_sum / max(1, seen),
            "dev_noise_0_575": _evaluate(
                model, dev_examples, batch_size=batch_size, noise_level=0.575,
            ),
            "dev_noise_1_0": _evaluate(
                model, dev_examples, batch_size=batch_size, noise_level=1.0,
            ),
        })

    fit_wall_seconds = time.perf_counter() - fit_started
    full_counts = _baseline_counts(train_windows, vocabulary.vocab_size)
    full_baseline = _baseline_metrics(
        dev_examples, *full_counts, vocabulary.vocab_size,
    )
    matched_counts = _exposure_matched_counts(all_exposures)
    matched_baseline = _baseline_metrics(
        dev_examples, *matched_counts, vocabulary.vocab_size,
    )
    final_eval = {
        str(noise): _evaluate(
            model, dev_examples, batch_size=batch_size, noise_level=noise,
        )
        for noise in NOISE_LEVELS
    }
    known_prompts = sample_known_prompts(
        dev_rows, vocabulary, per_record=2, max_chars=min(8, generation_tokens), seed=seed + 101,
    )
    prompt_report = _prompt_conditioning(
        model, vocabulary, known_prompts,
        generation_tokens=generation_tokens,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"gru-prefix-seed-{seed}.pt"
    torch.save({
        "format": "zhouyi-ai.parameter-matched-gru-prefix-checkpoint",
        "schema_version": 1,
        "vocabulary": list(vocabulary.characters),
        "model_config": {
            "dimension": dimension,
            "hidden_size": hidden_size,
            "max_seq_len": max_seq_len,
            "max_depth": 3,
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
            "compute_budget_claim": "same sampled examples and optimizer steps as the Classiang control; actual FLOPs and wall time are measured rather than assumed equal",
            "objective": "equal-weight next-codepoint CE at each GRU depth",
            "noise_schedule": list(NOISE_LEVELS),
        },
        "state_dict": model.state_dict(),
    }, checkpoint_path)

    exposure_sha = hashlib.sha256(json.dumps(
        [[list(prefix), target] for prefix, target in all_exposures],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    report = {
        "benchmark_id": "zhouyi-ai.parameter-matched-gru-prefix-baseline-v1",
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
            "unk_target_weight": unk_target_weight,
            "max_vocab_chars": max_vocab_chars,
            "vocabulary_size": vocabulary.vocab_size,
            "future_context_visible": False,
            "locked_test_opened": False,
        },
        "source_seed_manifest_sha256": (
            snapshot.get("manifest", {})
            .get("unsupervised_pretraining_admission", {})
            .get("source_seed_manifest_sha256")
        ),
        "parameter_count": model.parameter_count(),
        "classiang_reference_parameter_count": CLASSIANG_REFERENCE_PARAMETERS,
        "parameter_delta": target_parameter_delta,
        "optimizer_steps": optimizer_steps,
        "fit_wall_seconds_including_epoch_dev_evaluation": fit_wall_seconds,
        "training_target_exposures_per_second_including_epoch_dev_evaluation": (
            len(all_exposures) / max(fit_wall_seconds, 1e-9)
        ),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "final_dev_by_noise": final_eval,
        "known_only_prompt_conditioning": prompt_report,
        "epochs_report": epoch_rows,
        "claim_boundary": (
            "Parameter-matched causal GRU control on the same prefix-only objective "
            "and admitted source cohort. This measures a conventional recurrent baseline; "
            "it does not establish semantic quality or general language competence."
        ),
    }
    report_path = output_dir / f"gru-prefix-seed-{seed}-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "seed": seed,
        "parameter_count": report["parameter_count"],
        "parameter_delta": target_parameter_delta,
        "full_corpus_baseline": full_baseline,
        "training_exposure_matched_baseline": matched_baseline,
        "depth3_noise1": final_eval["1.0"]["3"],
        "known_only_prompt_conditioning": {
            key: value for key, value in prompt_report.items() if key != "rows"
        },
        "checkpoint_sha256": report["checkpoint_sha256"],
        "optimizer_steps": report["optimizer_steps"],
        "fit_wall_seconds_including_epoch_dev_evaluation": report["fit_wall_seconds_including_epoch_dev_evaluation"],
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
        args.corpus_dir,
        args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        max_train_examples=args.max_train_examples,
        max_dev_examples=args.max_dev_examples,
        max_vocab_chars=args.max_vocab_chars,
        dimension=args.dimension,
        hidden_size=args.hidden_size,
        max_seq_len=args.max_seq_len,
        generation_tokens=args.generation_tokens,
        unk_target_weight=args.unk_target_weight,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
