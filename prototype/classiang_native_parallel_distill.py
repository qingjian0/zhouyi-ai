"""Distill native Classiang future-offset heads from the frozen causal model."""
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
    NativeClassiangLanguageModel,
    encode_utf8_bytes,
    load_native_language_checkpoint,
    native_language_model_sha256,
    parallel_span_boundary_mask,
    save_native_language_checkpoint,
)
from prototype.classiang_native_text_pretrain import _detach_stream_state, load_source_text_seed


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parameter_sha256(model: NativeClassiangLanguageModel, *, parallel_heads: bool) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        is_head = name.startswith("parallel_token_heads.")
        if is_head != parallel_heads:
            continue
        value = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parallel_distribution_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    kl_weight: float = 1.0,
    tv_weight: float = 0.1,
    objective: str = "reverse_kl",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Distill draft q with reverse KL, forward KL, or teacher argmax cross entropy."""
    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("student and teacher logits must have shape [tokens, vocabulary]")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    for value, name in ((kl_weight, "kl_weight"), (tv_weight, "tv_weight")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if objective not in {"reverse_kl", "forward_kl", "teacher_top1_ce"}:
        raise ValueError("objective must be reverse_kl, forward_kl, or teacher_top1_ce")
    if kl_weight == 0 and tv_weight == 0:
        raise ValueError("at least one distillation loss weight must be positive")
    if student_logits.shape[0] < 1 or student_logits.shape[1] < 2:
        raise ValueError("distillation requires non-empty token rows and vocabulary")

    q_log = F.log_softmax(student_logits.float(), dim=-1)
    p_log = F.log_softmax(teacher_logits.detach().float(), dim=-1)
    q = q_log.exp()
    p = p_log.exp()
    reverse_kl = (q * (q_log - p_log)).sum(dim=-1).mean()
    forward_kl = (p * (p_log - q_log)).sum(dim=-1).mean()
    total_variation = 0.5 * (q - p).abs().sum(dim=-1).mean()
    teacher_top1 = p.argmax(dim=-1)
    teacher_top1_ce = F.cross_entropy(student_logits.float(), teacher_top1)
    teacher_top1_match = (student_logits.argmax(dim=-1) == teacher_top1).float().mean()
    primary = {
        "reverse_kl": reverse_kl,
        "forward_kl": forward_kl,
        "teacher_top1_ce": teacher_top1_ce,
    }[objective]
    loss = kl_weight * primary + tv_weight * total_variation
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite parallel distribution distillation loss")
    return loss, {
        "reverse_kl": reverse_kl.detach(),
        "forward_kl": forward_kl.detach(),
        "teacher_top1_ce": teacher_top1_ce.detach(),
        "teacher_top1_match_rate": teacher_top1_match.detach(),
        "total_variation": total_variation.detach(),
    }


def _offset_pairs(output: dict[str, torch.Tensor], input_ids: torch.Tensor, horizon: int):
    """Yield q_j at prefix t and p_j after observing real bytes through t+j-1."""
    valid_spans = parallel_span_boundary_mask(input_ids, horizon)
    width = input_ids.shape[1]
    for offset in range(1, horizon + 1):
        usable = width - offset
        if usable <= 0:
            continue
        valid = valid_spans[:, :usable, offset - 1]
        if not bool(valid.any()):
            continue
        student = output["parallel_logits"][:, :usable, offset - 1, :][valid]
        teacher = output["logits"][:, offset - 1:offset - 1 + usable, :][valid]
        yield offset, student, teacher, int(valid.sum().item())


def _packed_lanes(rows: list[dict], *, batch_size: int, seed: int, epoch: int):
    ordered = list(rows)
    random.Random(seed + epoch).shuffle(ordered)
    tokens = []
    for row in ordered:
        tokens.extend(encode_utf8_bytes(row["text"]))
    if len(tokens) <= batch_size:
        raise ValueError("packed source stream is too short for the requested batch size")
    lane_length = (len(tokens) - 1) // batch_size
    if lane_length < 2:
        raise ValueError("parallel distillation lanes must contain at least two tokens")
    return tokens, [index * lane_length for index in range(batch_size)], lane_length


def _run_epoch(
    model: NativeClassiangLanguageModel,
    rows: list[dict],
    *,
    max_seq_len: int,
    batch_size: int,
    seed: int,
    epoch: int,
    optimizer: torch.optim.Optimizer | None,
    kl_weight: float,
    tv_weight: float,
    objective: str = "reverse_kl",
) -> dict:
    tokens, starts, lane_length = _packed_lanes(
        rows, batch_size=batch_size, seed=seed, epoch=epoch,
    )
    state = None
    offset = chunks = target_count = 0
    kl_total = forward_kl_total = tv_total = top1_ce_total = top1_match_total = 0.0
    per_offset = {
        str(index): {"kl": 0.0, "forward_kl": 0.0, "tv": 0.0,
                     "top1_ce": 0.0, "top1_match": 0.0, "count": 0}
        for index in range(1, model.config.parallel_prediction_horizon + 1)
    }

    while offset < lane_length:
        width = min(max_seq_len, lane_length - offset)
        input_ids = torch.tensor(
            [tokens[start + offset:start + offset + width] for start in starts],
            dtype=torch.long,
        )
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        output, next_state = model.forward_stream(
            input_ids, state, include_parallel_logits=True,
        )
        losses = []
        chunk_count = chunk_kl = chunk_forward_kl = chunk_tv = 0.0
        chunk_top1_ce = chunk_top1_match = 0.0
        for head_offset, student, teacher, count in _offset_pairs(
            output, input_ids, model.config.parallel_prediction_horizon,
        ):
            loss, metrics = parallel_distribution_distillation_loss(
                student, teacher, kl_weight=kl_weight, tv_weight=tv_weight,
                objective=objective,
            )
            losses.append(loss * count)
            kl_value = float(metrics["reverse_kl"].item())
            forward_kl_value = float(metrics["forward_kl"].item())
            tv_value = float(metrics["total_variation"].item())
            top1_ce_value = float(metrics["teacher_top1_ce"].item())
            top1_match_value = float(metrics["teacher_top1_match_rate"].item())
            chunk_count += count
            chunk_kl += kl_value * count
            chunk_forward_kl += forward_kl_value * count
            chunk_tv += tv_value * count
            chunk_top1_ce += top1_ce_value * count
            chunk_top1_match += top1_match_value * count
            item = per_offset[str(head_offset)]
            item["kl"] += kl_value * count
            item["forward_kl"] += forward_kl_value * count
            item["tv"] += tv_value * count
            item["top1_ce"] += top1_ce_value * count
            item["top1_match"] += top1_match_value * count
            item["count"] += count
        if not losses or chunk_count < 1:
            raise ValueError("no within-document future-offset targets were available")
        batch_loss = torch.stack(losses).sum() / chunk_count
        if not torch.isfinite(batch_loss):
            raise FloatingPointError("non-finite parallel distillation objective")
        if optimizer is not None:
            batch_loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

        # Only proposal heads change; detach and explicitly rebind stream state.
        state = _detach_stream_state(next_state, model=model)
        target_count += int(chunk_count)
        kl_total += chunk_kl
        forward_kl_total += chunk_forward_kl
        tv_total += chunk_tv
        top1_ce_total += chunk_top1_ce
        top1_match_total += chunk_top1_match
        chunks += 1
        offset += width

    if target_count < 1:
        raise ValueError("parallel distillation epoch produced no targets")
    return {
        "epoch": epoch + 1,
        "stream_chunks": chunks,
        "future_offset_targets": target_count,
        "objective": objective,
        "mean_reverse_kl": kl_total / target_count,
        "mean_forward_kl": forward_kl_total / target_count,
        "mean_total_variation": tv_total / target_count,
        "mean_teacher_top1_ce": top1_ce_total / target_count,
        "teacher_top1_match_rate": top1_match_total / target_count,
        "per_offset": {
            key: {
                "target_count": item["count"],
                "mean_reverse_kl": item["kl"] / max(1, item["count"]),
                "mean_forward_kl": item["forward_kl"] / max(1, item["count"]),
                "mean_total_variation": item["tv"] / max(1, item["count"]),
                "mean_teacher_top1_ce": item["top1_ce"] / max(1, item["count"]),
                "teacher_top1_match_rate": item["top1_match"] / max(1, item["count"]),
            }
            for key, item in per_offset.items()
        },
    }


def distill_parallel_heads(
    checkpoint: str | Path,
    corpus_dir: str | Path,
    output_checkpoint: str | Path,
    report_path: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    max_seq_len: int = 128,
    batch_size: int = 8,
    epochs: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.0,
    kl_weight: float = 1.0,
    tv_weight: float = 0.1,
    objective: str = "reverse_kl",
    seed: int = 17,
) -> dict:
    """Fit only parallel_token_heads; causal GRU and Classiang workspace are frozen."""
    for value, name in ((max_seq_len, "max_seq_len"), (batch_size, "batch_size"), (epochs, "epochs")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_seq_len < 2:
        raise ValueError("max_seq_len must be at least two")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if objective not in {"reverse_kl", "forward_kl", "teacher_top1_ce"}:
        raise ValueError("objective must be reverse_kl, forward_kl, or teacher_top1_ce")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if Path(checkpoint).resolve() == Path(output_checkpoint).resolve():
        raise ValueError("input and output checkpoints must differ")
    if Path(output_checkpoint).resolve() == Path(report_path).resolve():
        raise ValueError("checkpoint and report paths must differ")

    snapshot, train_rows, dev_rows = load_source_text_seed(
        corpus_dir, license_cohort=license_cohort,
    )
    model = load_native_language_checkpoint(checkpoint, map_location="cpu")
    if model.config.parallel_prediction_horizon < 1:
        raise ValueError("checkpoint has no parallel proposal heads")
    if max_seq_len > model.config.max_seq_len:
        raise ValueError("max_seq_len exceeds the checkpoint configuration")

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("parallel_token_heads."))
    head_parameters = [p for p in model.parameters() if p.requires_grad]
    if not head_parameters:
        raise RuntimeError("checkpoint has no trainable parallel proposal-head parameters")
    model.eval()

    causal_before = _parameter_sha256(model, parallel_heads=False)
    heads_before = _parameter_sha256(model, parallel_heads=True)
    model_before = native_language_model_sha256(model)
    optimizer = torch.optim.AdamW(
        head_parameters, lr=float(learning_rate), weight_decay=float(weight_decay),
    )
    epoch_metrics = [
        _run_epoch(
            model, train_rows, max_seq_len=max_seq_len, batch_size=batch_size,
            seed=seed, epoch=epoch, optimizer=optimizer,
            kl_weight=kl_weight, tv_weight=tv_weight, objective=objective,
        )
        for epoch in range(epochs)
    ]
    with torch.no_grad():
        validation = _run_epoch(
            model, dev_rows, max_seq_len=max_seq_len, batch_size=batch_size,
            seed=seed, epoch=0, optimizer=None,
            kl_weight=kl_weight, tv_weight=tv_weight, objective=objective,
        )

    causal_after = _parameter_sha256(model, parallel_heads=False)
    heads_after = _parameter_sha256(model, parallel_heads=True)
    if causal_before != causal_after:
        raise RuntimeError("causal parameters changed during proposal-head distillation")
    if heads_before == heads_after:
        raise RuntimeError("parallel proposal heads did not change during distillation")

    save_native_language_checkpoint(model, output_checkpoint)
    admission = snapshot["manifest"].get("unsupervised_pretraining_admission", {})
    report = {
        "format": "zhouyi-ai.native-classiang-parallel-head-distillation",
        "schema_version": 1,
        "license_cohort": snapshot["license"],
        "architecture": model.architecture,
        "parameter_count": model.parameter_count(),
        "trainable_parameter_count": sum(p.numel() for p in head_parameters),
        "train_records": len(train_rows),
        "dev_records": len(dev_rows),
        "train_source_families": sorted({r["source_family_id"] for r in train_rows}),
        "dev_source_families": sorted({r["source_family_id"] for r in dev_rows}),
        "source_seed_manifest_sha256": admission.get("source_seed_manifest_sha256"),
        "pretraining_admission_ledger_sha256": admission.get("admission_ledger_sha256"),
        "input_checkpoint_sha256": _file_sha256(Path(checkpoint)),
        "output_checkpoint_sha256": _file_sha256(Path(output_checkpoint)),
        "input_model_sha256": model_before,
        "causal_parameter_sha256_before": causal_before,
        "causal_parameter_sha256_after": causal_after,
        "parallel_heads_sha256_before": heads_before,
        "parallel_heads_sha256_after": heads_after,
        "config": {
            "max_seq_len": max_seq_len,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "objective": objective,
            "primary_loss_weight": kl_weight,
            "total_variation_weight": tv_weight,
            "seed": seed,
            "trainable_scope": "parallel_token_heads_only",
        },
        "epoch_metrics": epoch_metrics,
        "validation_metrics": validation,
        "locked_test_opened": False,
        "semantic_gold_used": False,
        "claim_boundary": (
            "Only native future-offset proposal heads are trained to approximate "
            "the frozen causal model's later-position distributions. The causal "
            "GRU/Classiang workspace is unchanged; committed output must still be "
            "verified by the causal model. This does not itself prove higher "
            "acceptance, speed, or semantic quality."
        ),
    }
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--license-cohort", choices=("CC0-1.0", "CC-BY-SA-4.0"), default="CC0-1.0")
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--tv-weight", type=float, default=0.1)
    parser.add_argument("--objective", choices=("reverse_kl", "forward_kl", "teacher_top1_ce"), default="reverse_kl")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    report = distill_parallel_heads(
        args.checkpoint, args.corpus_dir, args.output_checkpoint, args.report,
        license_cohort=args.license_cohort, max_seq_len=args.max_seq_len,
        batch_size=args.batch_size, epochs=args.epochs,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        kl_weight=args.kl_weight, tv_weight=args.tv_weight,
        objective=args.objective, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
