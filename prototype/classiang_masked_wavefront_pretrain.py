"""Train and evaluate the CPG-EI masked-suffix denoising prototype."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from prototype.classiang_native_language import (
    BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, NativeLanguageConfig,
    encode_utf8_bytes,
)
from prototype.classiang_masked_wavefront import (
    NativeMaskedSuffixDenoiser,
    generate_masked_wavefront,
    mask_suffix_after_prefix,
    masked_suffix_denoising_loss,
)
from prototype.classiang_native_text_pretrain import load_source_text_seed


DEFAULT_PROMPTS = (
    "天地有道，万物有序。所谓",
    "象数理与变化关系需要逐步检验。",
    "先验证预测，再提交可信结果。",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_windows(rows: list[dict], *, max_seq_len: int) -> list[list[int]]:
    windows: list[list[int]] = []
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("admitted source rows must contain non-empty text")
        ids = encode_utf8_bytes(text)
        for start in range(0, len(ids), max_seq_len):
            chunk = ids[start:start + max_seq_len]
            if len(chunk) >= 3 and any(token >= BYTE_OFFSET for token in chunk):
                windows.append(chunk)
    if not windows:
        raise ValueError("source records did not produce maskable UTF-8 windows")
    return windows


def _collate(windows: list[list[int]], *, pad_to: int) -> torch.Tensor:
    rows = []
    for window in windows:
        if len(window) > pad_to:
            raise ValueError("window exceeds max sequence length")
        rows.append(window + [PAD_ID] * (pad_to - len(window)))
    return torch.tensor(rows, dtype=torch.long)


def _sample_prefix_lengths(
    inputs: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=inputs.device).manual_seed(seed)
    lengths = inputs.ne(PAD_ID).sum(dim=1)
    result = []
    for length in lengths.tolist():
        if length <= 2:
            result.append(1)
        else:
            result.append(int(torch.randint(1, length - 1, (1,), generator=generator).item()))
    return torch.tensor(result, dtype=torch.long, device=inputs.device)


def _batch_iter(
    windows: list[list[int]],
    *,
    batch_size: int,
    max_seq_len: int,
    seed: int,
    epoch: int,
    shuffle: bool,
):
    indices = list(range(len(windows)))
    if shuffle:
        random.Random(seed + epoch).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        selected = [windows[index] for index in indices[start:start + batch_size]]
        yield _collate(selected, pad_to=max_seq_len)


def _evaluate(
    model: NativeMaskedSuffixDenoiser,
    windows: list[list[int]],
    *,
    batch_size: int,
    seed: int,
) -> dict:
    model.eval()
    depth_sums = [0.0] * model.max_depth
    target_count = 0
    with torch.no_grad():
        for batch_index, targets in enumerate(_batch_iter(
            windows, batch_size=batch_size, max_seq_len=model.config.max_seq_len,
            seed=seed, epoch=0, shuffle=False,
        )):
            prefix = _sample_prefix_lengths(targets, seed=seed + batch_index)
            corrupted, mask = mask_suffix_after_prefix(
                targets,
                prefix_lengths=prefix,
                mask_ratio=0.6,
                mask_token_id=model.mask_token_id,
                generator=torch.Generator().manual_seed(seed + batch_index + 7919),
            )
            output = model(corrupted, mask_ratio=0.6)
            valid = mask & targets.ne(PAD_ID)
            count = int(valid.sum().item())
            if count == 0:
                continue
            target_count += count
            for depth, logits in enumerate(output["logits_by_depth"]):
                loss = F.cross_entropy(logits[valid].float(), targets[valid], reduction="mean")
                depth_sums[depth] += float(loss.item()) * count
    if target_count == 0:
        raise ValueError("validation windows produced no masked suffix targets")
    return {
        "masked_target_count": target_count,
        "per_depth": {
            str(depth + 1): {
                "mean_cross_entropy_nats": depth_sums[depth] / target_count,
                "nll_bits_per_byte": depth_sums[depth] / target_count / math.log(2.0),
                "perplexity": math.exp(min(80.0, depth_sums[depth] / target_count)),
            }
            for depth in range(model.max_depth)
        },
    }


def _decode_suffix(token_ids: list[int]) -> tuple[str, bool]:
    payload = []
    for token in token_ids:
        if token == EOS_ID:
            break
        if BYTE_OFFSET <= token < BYTE_OFFSET + 256:
            payload.append(token - BYTE_OFFSET)
    raw = bytes(payload)
    try:
        return raw.decode("utf-8", errors="strict"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


def _generation_diagnostics(
    model: NativeMaskedSuffixDenoiser,
    *,
    generation_tokens: int,
    wavefront_steps: int,
) -> dict:
    result = {}
    for depth in range(1, model.max_depth + 1):
        rows = []
        outputs = []
        for prompt in DEFAULT_PROMPTS:
            prompt_ids = torch.tensor(
                [[BOS_ID, *encode_utf8_bytes(prompt, add_special_tokens=False)]],
                dtype=torch.long,
            )
            available = model.config.max_seq_len - prompt_ids.shape[1]
            count = min(generation_tokens, available)
            if count < 1:
                raise ValueError("prompt leaves no room for masked wavefront generation")
            generated, trace = generate_masked_wavefront(
                model,
                prompt_ids,
                max_new_tokens=count,
                denoising_steps=min(wavefront_steps, count),
                depth=depth,
            )
            suffix = generated[0, prompt_ids.shape[1]:].tolist()
            text, utf8_valid = _decode_suffix(suffix)
            outputs.append(text)
            rows.append({
                "prompt": prompt,
                "generated": text,
                "utf8_valid": utf8_valid,
                "contains_replacement_character": "\ufffd" in text,
                "unique_character_ratio": len(set(text)) / len(text) if text else 0.0,
                "bigram_repeat_rate": (
                    sum(text[i:i + 2] in text[:i] for i in range(len(text) - 1))
                    / max(1, len(text) - 1)
                ),
                "trigram_repeat_rate": (
                    sum(text[i:i + 3] in text[:i] for i in range(len(text) - 2))
                    / max(1, len(text) - 2)
                ),
                "wavefront_trace": trace,
            })
        result[str(depth)] = {
            "distinct_output_count": len(set(outputs)),
            "utf8_valid_output_count": sum(row["utf8_valid"] for row in rows),
            "mean_unique_character_ratio": sum(row["unique_character_ratio"] for row in rows) / len(rows),
            "mean_bigram_repeat_rate": sum(row["bigram_repeat_rate"] for row in rows) / len(rows),
            "mean_trigram_repeat_rate": sum(row["trigram_repeat_rate"] for row in rows) / len(rows),
            "rows": rows,
        }
    return result


def train_masked_wavefront(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    dimension: int = 16,
    slots: int = 4,
    max_seq_len: int = 128,
    max_depth: int = 3,
    batch_size: int = 8,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    max_train_records: int = 32,
    max_dev_records: int = 12,
    generation_tokens: int = 16,
    wavefront_steps: int = 4,
    seed: int = 17,
) -> dict:
    for value, name in (
        (dimension, "dimension"), (slots, "slots"), (max_seq_len, "max_seq_len"),
        (max_depth, "max_depth"), (batch_size, "batch_size"), (epochs, "epochs"),
        (generation_tokens, "generation_tokens"), (wavefront_steps, "wavefront_steps"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_seq_len < 2 or generation_tokens >= max_seq_len:
        raise ValueError("max_seq_len must exceed the generation length")
    if wavefront_steps > generation_tokens:
        raise ValueError("wavefront_steps cannot exceed generation_tokens")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    for value, name in ((max_train_records, "max_train_records"), (max_dev_records, "max_dev_records")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if Path(checkpoint_path).resolve() == Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")

    torch.manual_seed(seed)
    snapshot, train_rows_all, dev_rows_all = load_source_text_seed(
        corpus_dir, license_cohort=license_cohort,
    )
    train_rows = list(train_rows_all)
    dev_rows = list(dev_rows_all)
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(dev_rows)
    if max_train_records:
        train_rows = train_rows[:max_train_records]
    if max_dev_records:
        dev_rows = dev_rows[:max_dev_records]
    train_windows = _build_windows(train_rows, max_seq_len=max_seq_len)
    dev_windows = _build_windows(dev_rows, max_seq_len=max_seq_len)

    config = NativeLanguageConfig(
        vocab_size=259,
        d_model=dimension,
        n_layers=1,
        num_classiang_slots=slots,
        max_seq_len=max_seq_len,
        dropout=0.0,
        parallel_prediction_horizon=1,
    )
    model = NativeMaskedSuffixDenoiser(config, max_depth=max_depth)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay),
    )
    epoch_metrics = []
    for epoch in range(epochs):
        model.train()
        total_targets = 0
        total_batches = 0
        weighted_losses = [0.0] * max_depth
        for batch_index, targets in enumerate(_batch_iter(
            train_windows, batch_size=batch_size, max_seq_len=max_seq_len,
            seed=seed, epoch=epoch, shuffle=True,
        )):
            prefix = _sample_prefix_lengths(targets, seed=seed + epoch * 100003 + batch_index)
            ratio = 0.25 + 0.65 * ((batch_index % 5) / 4.0)
            corrupted, mask = mask_suffix_after_prefix(
                targets, prefix_lengths=prefix, mask_ratio=ratio,
                mask_token_id=model.mask_token_id,
                generator=torch.Generator().manual_seed(seed + epoch * 1009 + batch_index),
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(corrupted, mask_ratio=ratio)
            loss, metrics = masked_suffix_denoising_loss(
                output["logits_by_depth"], targets, mask,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(metrics["masked_target_count"])
            total_targets += count
            total_batches += 1
            for depth in range(1, max_depth + 1):
                weighted_losses[depth - 1] += metrics[f"depth_{depth}_cross_entropy"] * count
        if total_targets == 0:
            raise ValueError("training data produced no masked suffix targets")
        epoch_metrics.append({
            "epoch": epoch + 1,
            "batch_count": total_batches,
            "masked_target_count": total_targets,
            "per_depth_masked_cross_entropy_nats": {
                str(depth + 1): weighted_losses[depth] / total_targets
                for depth in range(max_depth)
            },
        })

    validation = _evaluate(model, dev_windows, batch_size=batch_size, seed=seed + 31337)
    generation = _generation_diagnostics(
        model, generation_tokens=generation_tokens, wavefront_steps=wavefront_steps,
    )
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "zhouyi-ai.native-masked-suffix-wavefront-checkpoint",
        "schema_version": 1,
        "model_config": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "num_classiang_slots": config.num_classiang_slots,
            "max_seq_len": config.max_seq_len,
            "max_depth": max_depth,
        },
        "state_dict": model.state_dict(),
    }, checkpoint)
    admission = snapshot["manifest"].get("unsupervised_pretraining_admission", {})
    report = {
        "format": "zhouyi-ai.native-masked-suffix-wavefront-report",
        "schema_version": 1,
        "license_cohort": snapshot["license"],
        "parameter_count": model.parameter_count(),
        "config": {
            "dimension": dimension,
            "slots": slots,
            "max_seq_len": max_seq_len,
            "max_depth": max_depth,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "objective": "masked_suffix_multi_depth_cross_entropy",
            "mask_schedule": "0.25_to_0.90_cyclic_batch_schedule",
            "sampler": "confidence_ordered_frozen_commit_wavefront",
            "wavefront_steps": wavefront_steps,
        },
        "train_record_count": len(train_rows),
        "train_record_count_available": len(train_rows_all),
        "dev_record_count": len(dev_rows),
        "dev_record_count_available": len(dev_rows_all),
        "train_window_count": len(train_windows),
        "dev_window_count": len(dev_windows),
        "train_source_families": sorted({row["source_family_id"] for row in train_rows}),
        "dev_source_families": sorted({row["source_family_id"] for row in dev_rows}),
        "source_seed_manifest_sha256": admission.get("source_seed_manifest_sha256"),
        "pretraining_admission_ledger_sha256": admission.get("admission_ledger_sha256"),
        "epoch_metrics": epoch_metrics,
        "validation": validation,
        "generation": generation,
        "checkpoint_sha256": _sha256_file(checkpoint),
        "locked_test_opened": False,
        "semantic_gold_used": False,
        "claim_boundary": (
            "A small train-only masked-suffix denoising and confidence-wavefront pilot. "
            "The sampler is non-causal and is not guaranteed to match serial AR output. "
            "UTF-8 validity and semantic quality must be evaluated independently. "
            "No speedup or semantic capability claim follows from this training run."
        ),
    }
    report_target = Path(report_path)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--license-cohort", choices=("CC0-1.0", "CC-BY-SA-4.0"), default="CC0-1.0")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-train-records", type=int, default=32)
    parser.add_argument("--max-dev-records", type=int, default=12)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--wavefront-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    report = train_masked_wavefront(
        args.corpus_dir, args.checkpoint, args.report,
        license_cohort=args.license_cohort,
        dimension=args.dimension, slots=args.slots,
        max_seq_len=args.max_seq_len, max_depth=args.max_depth,
        batch_size=args.batch_size, epochs=args.epochs,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        max_train_records=args.max_train_records, max_dev_records=args.max_dev_records,
        generation_tokens=args.generation_tokens,
        wavefront_steps=args.wavefront_steps, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
