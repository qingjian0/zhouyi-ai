"""Train and evaluate the native shared recurrent-depth CPG-EI prototype."""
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
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    NativeLanguageConfig,
    encode_utf8_bytes,
)
from prototype.classiang_recurrent_depth import (
    NativeRecurrentDepthClassiangLM,
    generate_greedy_at_depth,
    multidepth_next_token_loss,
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


def _select_records(rows: list[dict], *, limit: int, seed: int) -> list[dict]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("record limit must be a non-negative integer")
    selected = list(rows)
    random.Random(seed).shuffle(selected)
    return selected[:limit] if limit else selected


def _build_windows(rows: list[dict], *, max_seq_len: int) -> tuple[Tensor, Tensor]:
    """Create document-local next-token windows; never concatenate across works."""
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or not text:
            raise ValueError("training rows must contain non-empty source text")
        tokens = encode_utf8_bytes(text)
        for start in range(0, len(tokens) - 1, max_seq_len):
            chunk = tokens[start:start + max_seq_len + 1]
            if len(chunk) < 2:
                continue
            source = chunk[:-1]
            target = chunk[1:]
            padding = max_seq_len - len(source)
            if padding:
                source = source + [PAD_ID] * padding
                target = target + [PAD_ID] * padding
            inputs.append(source)
            targets.append(target)
    if not inputs:
        raise ValueError("selected records did not produce any next-token windows")
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def _batches(
    inputs: Tensor,
    targets: Tensor,
    *,
    batch_size: int,
    seed: int,
    epoch: int,
    shuffle: bool,
):
    indices = list(range(inputs.shape[0]))
    if shuffle:
        random.Random(seed + epoch).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch = torch.tensor(indices[start:start + batch_size], dtype=torch.long)
        yield inputs.index_select(0, batch), targets.index_select(0, batch)


def _evaluate_depths(
    model: NativeRecurrentDepthClassiangLM,
    inputs: Tensor,
    targets: Tensor,
    *,
    batch_size: int,
) -> dict:
    model.eval()
    sums = [0.0] * model.max_depth
    target_count = 0
    with torch.no_grad():
        for batch_inputs, batch_targets in _batches(
            inputs, targets, batch_size=batch_size, seed=0, epoch=0, shuffle=False,
        ):
            output = model(batch_inputs)
            valid = batch_targets.ne(PAD_ID)
            count = int(valid.sum().item())
            if count == 0:
                continue
            target_count += count
            for index, logits in enumerate(output["logits_by_depth"]):
                loss = F.cross_entropy(logits[valid].float(), batch_targets[valid], reduction="mean")
                sums[index] += float(loss.item()) * count
    if target_count == 0:
        raise ValueError("validation set contains no valid next-token targets")
    return {
        "target_count": target_count,
        "per_depth": {
            str(depth): {
                "mean_cross_entropy_nats": sums[depth - 1] / target_count,
                "nll_bits_per_byte": (
                    sums[depth - 1] / target_count / math.log(2.0)
                ),
                "perplexity": math.exp(min(80.0, sums[depth - 1] / target_count)),
            }
            for depth in range(1, model.max_depth + 1)
        },
    }


def _generation_diagnostics(
    model: NativeRecurrentDepthClassiangLM,
    *,
    max_new_tokens: int,
) -> dict:
    results = {}
    for depth in range(1, model.max_depth + 1):
        mode_results = {}
        for mode, constrain_utf8 in (
            ("unconstrained", False),
            ("utf8_constrained", True),
        ):
            outputs = []
            rows = []
            for prompt in DEFAULT_PROMPTS:
                prompt_ids = torch.tensor(
                    [[BOS_ID, *encode_utf8_bytes(prompt, add_special_tokens=False)]],
                    dtype=torch.long,
                )
                generated = generate_greedy_at_depth(
                    model,
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    depth=depth,
                    constrain_utf8=constrain_utf8,
                )[0].tolist()
                new_tokens = generated[len(prompt_ids[0]):]
                raw = bytes(
                    token - BYTE_OFFSET
                    for token in new_tokens
                    if BYTE_OFFSET <= token < BYTE_OFFSET + 256
                )
                try:
                    text = raw.decode("utf-8", errors="strict")
                    utf8_valid = True
                except UnicodeDecodeError:
                    text = raw.decode("utf-8", errors="replace")
                    utf8_valid = False
                outputs.append(text)
                rows.append({
                    "prompt": prompt,
                    "generated": text,
                    "generated_token_count": len(new_tokens),
                    "utf8_valid": utf8_valid,
                    "contains_replacement_character": "\ufffd" in text,
                    "unique_character_ratio": (
                        len(set(text)) / len(text) if text else 0.0
                    ),
                    "bigram_repeat_rate": (
                        sum(text[i:i + 2] in text[:i] for i in range(len(text) - 1))
                        / max(1, len(text) - 1)
                    ),
                    "trigram_repeat_rate": (
                        sum(text[i:i + 3] in text[:i] for i in range(len(text) - 2))
                        / max(1, len(text) - 2)
                    ),
                })
            mode_results[mode] = {
                "distinct_output_count": len(set(outputs)),
                "utf8_valid_output_count": sum(row["utf8_valid"] for row in rows),
                "mean_unique_character_ratio": sum(row["unique_character_ratio"] for row in rows) / len(rows),
                "mean_bigram_repeat_rate": sum(row["bigram_repeat_rate"] for row in rows) / len(rows),
                "mean_trigram_repeat_rate": sum(row["trigram_repeat_rate"] for row in rows) / len(rows),
                "rows": rows,
            }
        results[str(depth)] = mode_results
    return results


def train_recurrent_depth(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    report_path: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    dimension: int = 16,
    slots: int = 4,
    max_seq_len: int = 128,
    max_depth: int = 4,
    batch_size: int = 16,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    max_train_records: int = 128,
    max_dev_records: int = 32,
    generation_tokens: int = 32,
    seed: int = 17,
) -> dict:
    for value, name in (
        (dimension, "dimension"), (slots, "slots"), (max_seq_len, "max_seq_len"),
        (max_depth, "max_depth"), (batch_size, "batch_size"), (epochs, "epochs"),
        (generation_tokens, "generation_tokens"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least two")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if Path(checkpoint_path).resolve() == Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")

    torch.manual_seed(seed)
    snapshot, train_rows_all, dev_rows_all = load_source_text_seed(
        corpus_dir, license_cohort=license_cohort,
    )
    train_rows = _select_records(train_rows_all, limit=max_train_records, seed=seed)
    dev_rows = _select_records(dev_rows_all, limit=max_dev_records, seed=seed + 1)
    config = NativeLanguageConfig(
        vocab_size=259,
        d_model=dimension,
        n_layers=1,
        num_classiang_slots=slots,
        max_seq_len=max_seq_len,
        dropout=0.0,
        parallel_prediction_horizon=1,
    )
    model = NativeRecurrentDepthClassiangLM(config, max_depth=max_depth)
    train_inputs, train_targets = _build_windows(train_rows, max_seq_len=max_seq_len)
    dev_inputs, dev_targets = _build_windows(dev_rows, max_seq_len=max_seq_len)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay),
    )
    epoch_metrics = []
    for epoch in range(epochs):
        model.train()
        weighted_sums = [0.0] * max_depth
        valid_total = 0
        batch_count = 0
        for batch_inputs, batch_targets in _batches(
            train_inputs, train_targets, batch_size=batch_size,
            seed=seed, epoch=epoch, shuffle=True,
        ):
            optimizer.zero_grad(set_to_none=True)
            output = model(batch_inputs)
            loss, metrics = multidepth_next_token_loss(
                output["logits_by_depth"], batch_targets,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = int(metrics["valid_target_count"])
            valid_total += count
            for depth in range(1, max_depth + 1):
                weighted_sums[depth - 1] += metrics[f"depth_{depth}_cross_entropy"] * count
            batch_count += 1
        if valid_total < 1:
            raise ValueError("training set contains no valid next-token targets")
        epoch_metrics.append({
            "epoch": epoch + 1,
            "batch_count": batch_count,
            "target_count": valid_total,
            "per_depth_cross_entropy_nats": {
                str(depth): weighted_sums[depth - 1] / valid_total
                for depth in range(1, max_depth + 1)
            },
        })

    validation = _evaluate_depths(
        model, dev_inputs, dev_targets, batch_size=batch_size,
    )
    generation = _generation_diagnostics(model, max_new_tokens=generation_tokens)
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "zhouyi-ai.native-recurrent-depth-classiang-checkpoint",
        "schema_version": 1,
        "model_config": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "num_classiang_slots": config.num_classiang_slots,
            "max_seq_len": config.max_seq_len,
            "max_depth": max_depth,
        },
        "state_dict": model.state_dict(),
    }, target)
    admission = snapshot["manifest"].get("unsupervised_pretraining_admission", {})
    report = {
        "format": "zhouyi-ai.native-recurrent-depth-classiang-pretraining-report",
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
            "multi_depth_loss": "equal_weight_next_byte_cross_entropy_at_every_depth",
            "input_injection": "immutable_token_plus_position_embedding_at_each_shared_recurrence",
        },
        "train_record_count": len(train_rows),
        "train_record_count_available": len(train_rows_all),
        "dev_record_count": len(dev_rows),
        "dev_record_count_available": len(dev_rows_all),
        "train_source_families": sorted({row["source_family_id"] for row in train_rows}),
        "dev_source_families": sorted({row["source_family_id"] for row in dev_rows}),
        "train_window_count": int(train_inputs.shape[0]),
        "dev_window_count": int(dev_inputs.shape[0]),
        "source_seed_manifest_sha256": admission.get("source_seed_manifest_sha256"),
        "pretraining_admission_ledger_sha256": admission.get("admission_ledger_sha256"),
        "epoch_metrics": epoch_metrics,
        "validation": validation,
        "generation": generation,
        "checkpoint_sha256": _sha256_file(target),
        "locked_test_opened": False,
        "semantic_gold_used": False,
        "claim_boundary": (
            "A small shared-depth training pilot with direct supervision at every "
            "recurrent depth. It is not a diffusion-forcing sampler and does not "
            "establish semantic capability, target-device speed, or superiority "
            "to the existing native byte-GRU."
        ),
    }
    report_target = Path(report_path)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--license-cohort", choices=("CC0-1.0", "CC-BY-SA-4.0"), default="CC0-1.0")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-train-records", type=int, default=128)
    parser.add_argument("--max-dev-records", type=int, default=32)
    parser.add_argument("--generation-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    report = train_recurrent_depth(
        args.corpus_dir, args.checkpoint, args.report,
        license_cohort=args.license_cohort, dimension=args.dimension,
        slots=args.slots, max_seq_len=args.max_seq_len, max_depth=args.max_depth,
        batch_size=args.batch_size, epochs=args.epochs,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        max_train_records=args.max_train_records, max_dev_records=args.max_dev_records,
        generation_tokens=args.generation_tokens, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
