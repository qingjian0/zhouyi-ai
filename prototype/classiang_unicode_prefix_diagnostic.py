"""Diagnose UNK-target and prompt-conditioning collapse in a trained prefix model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from prototype.classiang_native_language import BOS_ID, EOS_ID, PAD_ID
from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
from prototype.classiang_unicode_prefix_next_token import (
    _bounded_examples, _examples, _make_batch, _mask_non_target_logits,
)
from prototype.classiang_unicode_wavefront import UNICODE_UNK_ID, UnicodeCharacterVocabulary
from prototype.classiang_unicode_wavefront_pretrain import _windows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def longest_known_span(text: str, vocabulary: UnicodeCharacterVocabulary,
                        *, max_chars: int = 8, min_chars: int = 2) -> str | None:
    """Return the earliest longest contiguous span made entirely of known codepoints."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or not 1 <= min_chars <= max_chars:
        raise ValueError("min_chars must be in [1, max_chars]")
    lookup = vocabulary.char_to_id
    best = ""
    for start in range(len(text)):
        span = []
        for char in text[start:start + max_chars]:
            if char not in lookup:
                break
            span.append(char)
        candidate = "".join(span)
        if len(candidate) > len(best):
            best = candidate
        if len(best) == max_chars:
            break
    return best if len(best) >= min_chars else None


def sample_known_prompts(
    rows: list[dict],
    vocabulary: UnicodeCharacterVocabulary,
    *,
    per_record: int = 2,
    max_chars: int = 8,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """Sample distinct all-in-vocabulary spans across complete dev records."""
    if isinstance(per_record, bool) or not isinstance(per_record, int) or per_record < 1:
        raise ValueError("per_record must be a positive integer")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 2:
        raise ValueError("max_chars must be an integer >= 2")
    lookup = vocabulary.char_to_id
    result = []
    seen = set()
    for row_index, row in enumerate(rows):
        text = row["text"]
        candidates = []
        # Keep a real held-out next-codepoint target after every prompt.
        for start in range(max(0, len(text) - max_chars)):
            span = text[start:start + max_chars]
            if len(span) == max_chars and all(char in lookup for char in span):
                candidates.append((start, span))
        rng = random.Random(seed + row_index)
        rng.shuffle(candidates)
        selected = 0
        for start, span in candidates:
            if span in seen:
                continue
            seen.add(span)
            source_family = str(row.get("source_family_id", "unknown"))
            next_char = text[start + len(span)]
            result.append({
                "kind": "known_only",
                "stratum": "in_domain_known_only",
                "prompt_id": f"{source_family}:{row_index}:{start}",
                "source_family_id": source_family,
                "target_id": lookup.get(next_char, UNICODE_UNK_ID),
                "text": span,
                "source_row_index": row_index,
                "source_position": start,
            })
            selected += 1
            if selected >= per_record:
                break
    return result


def _label(token_id: int, vocabulary: UnicodeCharacterVocabulary) -> str:
    if token_id == PAD_ID:
        return "<PAD>"
    if token_id == BOS_ID:
        return "<BOS>"
    if token_id == EOS_ID:
        return "<EOS>"
    if token_id == UNICODE_UNK_ID:
        return "<UNK>"
    return vocabulary.characters[token_id - 4]


def _jsd(p: torch.Tensor, q: torch.Tensor) -> float:
    midpoint = (p + q) * 0.5
    left = 0.5 * torch.sum(p * (torch.log(p.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
    right = 0.5 * torch.sum(q * (torch.log(q.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
    return float((left + right).item())


def _target_group_eval(model, examples, *, batch_size: int, noise_level: float) -> dict[str, Any]:
    groups = {
        "known_codepoint": {"loss": [0.0] * model.max_depth, "correct": [0] * model.max_depth, "pred_unk": [0] * model.max_depth, "count": 0},
        "unk_target": {"loss": [0.0] * model.max_depth, "correct": [0] * model.max_depth, "pred_unk": [0] * model.max_depth, "count": 0},
    }
    model.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            inputs, noise, targets, positions = _make_batch(
                examples, start=start, batch_size=batch_size,
                max_seq_len=model.config.max_seq_len,
                mask_token_id=model.mask_token_id, noise_level=noise_level,
            )
            output = model(inputs, mask_ratio=noise, depths=tuple(range(1, model.max_depth + 1)))
            row_indices = torch.arange(len(targets))
            masks = {
                "known_codepoint": targets.ge(4),
                "unk_target": targets.eq(UNICODE_UNK_ID),
            }
            for name, mask in masks.items():
                if not bool(mask.any()):
                    continue
                group = groups[name]
                selected_targets = targets[mask]
                selected_positions = positions[mask]
                selected_rows = row_indices[mask]
                group["count"] += int(mask.sum().item())
                for depth, logits in enumerate(output["logits_by_depth"]):
                    selected_logits = logits[selected_rows, selected_positions].float()
                    # Keep diagnostic target-group metrics on the same valid
                    # next-codepoint output vocabulary as training and decoding.
                    selected_logits = _mask_non_target_logits(selected_logits)
                    losses = F.cross_entropy(selected_logits, selected_targets, reduction="none")
                    predictions = selected_logits.argmax(dim=-1)
                    group["loss"][depth] += float(losses.sum().item()) / math.log(2.0)
                    group["correct"][depth] += int((predictions == selected_targets).sum().item())
                    group["pred_unk"][depth] += int(predictions.eq(UNICODE_UNK_ID).sum().item())
    result = {}
    for name, group in groups.items():
        count = group["count"]
        result[name] = {
            "examples": count,
            "nll_bits_by_depth": {str(i + 1): group["loss"][i] / max(1, count) for i in range(model.max_depth)},
            "top1_accuracy_by_depth": {str(i + 1): group["correct"][i] / max(1, count) for i in range(model.max_depth)},
            "predicted_unk_rate_by_depth": {str(i + 1): group["pred_unk"][i] / max(1, count) for i in range(model.max_depth)},
        }
    result["total_examples"] = sum(g["count"] for g in groups.values())
    return result


def _prompt_eval(model, vocabulary, prompts, *, depth: int, generation_tokens: int) -> dict[str, Any]:
    records = []
    distributions: dict[str, list[torch.Tensor]] = {"raw": [], "known_only": []}
    generated: dict[str, dict[str, list[dict]]] = {
        "raw": {"allow_unk": [], "suppress_unk": []},
        "known_only": {"allow_unk": [], "suppress_unk": []},
    }

    @torch.no_grad()
    def next_logits(prefix: torch.Tensor) -> torch.Tensor:
        mask = torch.full((1, 1), model.mask_token_id, dtype=torch.long)
        ids = torch.cat((prefix, mask), dim=1)
        noise = torch.zeros_like(ids, dtype=torch.float32)
        noise[:, -1] = 1.0
        logits = model(ids, mask_ratio=noise, depths=(depth,))["logits_by_depth"][0][0, -1].float()
        logits[[PAD_ID, BOS_ID, EOS_ID]] = -torch.inf
        return logits

    @torch.no_grad()
    def generate(prefix: torch.Tensor, suppress_unk: bool) -> tuple[str, int]:
        seq = prefix.clone()
        for _ in range(generation_tokens):
            mask = torch.full((1, 1), model.mask_token_id, dtype=torch.long)
            ids = torch.cat((seq, mask), dim=1)
            noise = torch.zeros_like(ids, dtype=torch.float32)
            noise[:, -1] = 1.0
            logits = model(ids, mask_ratio=noise, depths=(depth,))["logits_by_depth"][0][0, -1].float()
            logits[[PAD_ID, BOS_ID, EOS_ID]] = -torch.inf
            if suppress_unk:
                logits[UNICODE_UNK_ID] = -torch.inf
            token = logits.argmax().view(1, 1)
            seq = torch.cat((seq, token), dim=1)
        return vocabulary.decode(seq[0, prefix.shape[1]:].tolist())

    was_training = model.training
    model.eval()
    try:
        for item in prompts:
            payload, unknown = vocabulary.encode(item["text"], add_special_tokens=False)
            prefix = torch.tensor([[BOS_ID, *payload]], dtype=torch.long)
            logits = next_logits(prefix)
            raw = torch.softmax(logits, dim=-1)
            known_logits = logits.clone()
            known_logits[UNICODE_UNK_ID] = -torch.inf
            known = torch.softmax(known_logits, dim=-1)
            distributions[item["kind"]].append(raw)
            top_raw = int(raw.argmax().item())
            top_known = int(known.argmax().item())
            records.append({
                "kind": item["kind"],
                "prompt": item["text"],
                "source_row_index": item.get("source_row_index"),
                "source_position": item.get("source_position"),
                "prompt_unknown_codepoints": unknown,
                "top1_allow_unk": _label(top_raw, vocabulary),
                "top1_suppress_unk": _label(top_known, vocabulary),
                "unk_probability": float(raw[UNICODE_UNK_ID].item()),
                "top5_allow_unk": [
                    {"token": _label(int(k), vocabulary), "probability": float(raw[int(k)].item())}
                    for k in torch.topk(raw, 5).indices.tolist()
                ],
            })
            for mode, suppress in (("allow_unk", False), ("suppress_unk", True)):
                text_out, unknown_out = generate(prefix, suppress)
                generated[item["kind"]][mode].append({
                    "prompt": item["text"],
                    "generated": text_out,
                    "output_unknown_codepoints": unknown_out,
                })
    finally:
        model.train(was_training)

    summary = {}
    for kind, mode_results in generated.items():
        summary[kind] = {}
        for mode, rows in mode_results.items():
            summary[kind][mode] = {
                "prompt_count": len(rows),
                "distinct_output_count": len({x["generated"] for x in rows}),
                "mean_unknown_codepoints": sum(x["output_unknown_codepoints"] for x in rows) / max(1, len(rows)),
                "rows": rows,
            }

    def mean_jsd(values: list[torch.Tensor]) -> float:
        pairs = [(i, j) for i in range(len(values)) for j in range(i + 1, len(values))]
        return sum(_jsd(values[i], values[j]) for i, j in pairs) / max(1, len(pairs))

    return {
        "raw_prompt_count": len(distributions["raw"]),
        "known_only_prompt_count": len(distributions["known_only"]),
        "raw_distinct_top1_count": len({int(p.argmax().item()) for p in distributions["raw"]}),
        "known_only_distinct_top1_count": len({int(p.argmax().item()) for p in distributions["known_only"]}),
        "raw_mean_pairwise_jsd_nats": mean_jsd(distributions["raw"]),
        "known_only_mean_pairwise_jsd_nats": mean_jsd(distributions["known_only"]),
        "mean_unk_probability": sum(x["unk_probability"] for x in records) / max(1, len(records)),
        "rows": records,
        "generation": summary,
    }


def _representation_summary(hidden: torch.Tensor, logits: torch.Tensor,
                            positions: torch.Tensor, previous_hidden: torch.Tensor | None = None) -> dict[str, Any]:
    """Summarize representation diversity and output confidence at target positions."""
    if hidden.ndim != 2 or logits.ndim != 2 or hidden.shape[0] != logits.shape[0]:
        raise ValueError("hidden and logits must be [examples,width/vocab]")
    if positions.ndim != 1 or positions.shape[0] != hidden.shape[0]:
        raise ValueError("positions must have one value per example")
    if hidden.shape[0] < 1:
        raise ValueError("at least one representation is required")
    hidden_float = hidden.float()
    pair_sum = 0.0
    pair_count = 0
    centered_pair_sum = 0.0
    centered_pair_count = 0
    centered_feature_stds = []
    for position in torch.unique(positions):
        group = hidden_float[positions.eq(position)]
        count = int(group.shape[0])
        if count < 2:
            continue
        raw_group = F.normalize(group, dim=-1)
        raw_norm_sum = float(raw_group.sum(dim=0).square().sum().item())
        pair_sum += (raw_norm_sum - count) / 2.0
        pair_count += count * (count - 1) // 2

        centered = group - group.mean(dim=0, keepdim=True)
        centered_feature_stds.append(centered.std(dim=0, unbiased=False).mean())
        centered_group = F.normalize(centered, dim=-1)
        centered_norm_sum = float(centered_group.sum(dim=0).square().sum().item())
        centered_norm_sq_sum = float(centered_group.square().sum().item())
        centered_pair_sum += (centered_norm_sum - centered_norm_sq_sum) / 2.0
        centered_pair_count += count * (count - 1) // 2
    from prototype.classiang_unicode_prefix_next_token import _mask_non_target_logits
    logits = _mask_non_target_logits(logits.float())
    probabilities = torch.softmax(logits, dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log2()).sum(dim=-1)
    result = {
        "examples": int(hidden.shape[0]),
        "same_position_pair_count": pair_count,
        "same_position_mean_pairwise_cosine": pair_sum / pair_count if pair_count else None,
        "same_position_centered_mean_pairwise_cosine": centered_pair_sum / centered_pair_count if centered_pair_count else None,
        "same_position_centered_mean_feature_std": float(torch.stack(centered_feature_stds).mean().item()) if centered_feature_stds else None,
        "mean_feature_std": float(hidden_float.std(dim=0, unbiased=False).mean().item()),
        "mean_l2_norm": float(hidden.float().norm(dim=-1).mean().item()),
        "mean_predictive_entropy_bits": float(entropy.mean().item()),
        "distinct_top1_count": int(logits.argmax(dim=-1).unique().numel()),
        "mean_unk_probability": float(probabilities[:, UNICODE_UNK_ID].mean().item()),
    }
    if previous_hidden is not None:
        if previous_hidden.shape != hidden.shape:
            raise ValueError("previous_hidden must match hidden shape")
        previous = previous_hidden.float()
        current = hidden.float()
        result["mean_cosine_to_previous_depth"] = float(
            F.cosine_similarity(current, previous, dim=-1).mean().item()
        )
        denominator = float(previous.square().mean().sqrt().item())
        result["relative_update_rms"] = float(
            (current - previous).square().mean().sqrt().item() / max(denominator, 1e-12)
        )
    return result


def _nonlinearity_diagnostics(
    name: str,
    preactivation: torch.Tensor,
    *,
    preactivation_scale: float = 1.0,
) -> dict[str, float]:
    """Measure saturation at the actual nonlinear input, including configured scale."""
    raw_values = preactivation.float()
    if not bool(torch.isfinite(raw_values).all()):
        raise ValueError(f"{name} preactivation must be finite")
    if (
        isinstance(preactivation_scale, bool)
        or not isinstance(preactivation_scale, (int, float))
        or not math.isfinite(preactivation_scale)
        or preactivation_scale <= 0.0
    ):
        raise ValueError("preactivation_scale must be finite and positive")
    scale = float(preactivation_scale)
    values = raw_values * scale if name == "relation_fusion" else raw_values
    if name == "relation_fusion":
        activated = torch.tanh(values)
        derivative = 1.0 - activated.square()
        return {
            "input_preactivation_scale": scale,
            "raw_relation_fusion_linear_mean_abs": float(raw_values.abs().mean().item()),
            "raw_relation_fusion_linear_fraction_abs_gt_3": float(raw_values.abs().gt(3.0).float().mean().item()),
            "mean_abs_preactivation": float(values.abs().mean().item()),
            "mean_tanh_derivative": float(derivative.mean().item()),
            "fraction_abs_preactivation_gt_3": float(values.abs().gt(3.0).float().mean().item()),
            "activated_mean_feature_std": float(activated.std(dim=0, unbiased=False).mean().item()),
        }
    if name == "depth_gate":
        gate = torch.sigmoid(values)
        return {
            "input_preactivation_scale": 1.0,
            "mean_abs_preactivation": float(values.abs().mean().item()),
            "mean_sigmoid_gate": float(gate.mean().item()),
            "fraction_gate_below_0_01": float(gate.lt(0.01).float().mean().item()),
            "fraction_gate_above_0_99": float(gate.gt(0.99).float().mean().item()),
        }
    raise ValueError(f"unsupported nonlinear component: {name}")


@torch.no_grad()
def _depth_representation_audit(model, examples, *, batch_size: int, noise_level: float) -> dict[str, Any]:
    hidden_by_depth: list[list[torch.Tensor]] = [[] for _ in range(model.max_depth)]
    logits_by_depth: list[list[torch.Tensor]] = [[] for _ in range(model.max_depth)]
    position_batches: list[torch.Tensor] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        inputs, noise, _, positions = _make_batch(
            examples, start=start, batch_size=batch_size,
            max_seq_len=model.config.max_seq_len,
            mask_token_id=model.mask_token_id, noise_level=noise_level,
        )
        output = model(
            inputs, mask_ratio=noise,
            depths=tuple(range(1, model.max_depth + 1)), return_latents=True,
        )
        rows = torch.arange(len(positions))
        position_batches.append(positions)
        for index, (hidden, logits) in enumerate(zip(output["latents_by_depth"], output["logits_by_depth"])):
            hidden_by_depth[index].append(hidden[rows, positions].float())
            logits_by_depth[index].append(logits[rows, positions].float())
    positions_all = torch.cat(position_batches)
    result = {}
    previous = None
    for index in range(model.max_depth):
        hidden = torch.cat(hidden_by_depth[index])
        logits = torch.cat(logits_by_depth[index])
        result[str(index + 1)] = _representation_summary(
            hidden, logits, positions_all, previous_hidden=previous,
        )
        previous = hidden
    return {
        "noise_level": float(noise_level),
        "position_control": "pairwise cosine is computed only among examples with the same target position",
        "by_depth": result,
        "interpretation_boundary": (
            "Representation similarity and predictive entropy are diagnostics, not proof of semantic understanding."
        ),
    }



@torch.no_grad()
def _activation_flow_audit(model, examples, *, batch_size: int, noise_level: float) -> dict[str, Any]:
    """Measure where prefix-context variation is retained or lost across the update path."""
    modules = {
        "forward_scan_output": model.shared_update.forward_scan.output_projection,
        "reverse_scan_output": model.shared_update.reverse_scan.output_projection,
        "bidirectional_fusion": model.shared_update.context_fusion,
        "slot_workspace": model.shared_update.workspace,
        "relation_fusion": model.shared_update.relation_fusion,
        "updated_latent": model.shared_update.norm,
    }
    if model.shared_update.depth_gate_mode == "learned":
        modules["depth_gate"] = model.shared_update.depth_gate
    if model.shared_update.local_projection is not None:
        modules["local_projection"] = model.shared_update.local_projection

    captured: dict[str, list[torch.Tensor]] = {}
    handles = []
    activation_batches: dict[str, list[list[torch.Tensor]]] = {
        name: [[] for _ in range(model.max_depth)] for name in modules
    }
    logits_batches: list[list[torch.Tensor]] = [[] for _ in range(model.max_depth)]
    position_batches: list[torch.Tensor] = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            if torch.is_tensor(value):
                captured.setdefault(name, []).append(value.detach())
        return hook

    was_training = model.training
    model.eval()
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        for start in range(0, len(examples), batch_size):
            captured = {}
            inputs, noise, _, positions = _make_batch(
                examples, start=start, batch_size=batch_size,
                max_seq_len=model.config.max_seq_len,
                mask_token_id=model.mask_token_id, noise_level=noise_level,
            )
            output = model(
                inputs, mask_ratio=noise,
                depths=tuple(range(1, model.max_depth + 1)),
            )
            rows = torch.arange(len(positions), device=positions.device)
            position_batches.append(positions)
            for name in modules:
                values = captured.get(name, [])
                if len(values) != model.max_depth:
                    raise RuntimeError(
                        f"{name} hook captured {len(values)} activations; expected {model.max_depth}"
                    )
                for depth, activation in enumerate(values):
                    if activation.ndim != 3 or activation.shape[:2] != inputs.shape:
                        raise RuntimeError(f"{name} activation must have [batch,time,width] shape")
                    activation_batches[name][depth].append(
                        activation[rows, positions].float()
                    )
            for depth, logits in enumerate(output["logits_by_depth"]):
                logits_batches[depth].append(logits[rows, positions].float())
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    positions_all = torch.cat(position_batches)
    result: dict[str, Any] = {}
    nonlinearities: dict[str, dict[str, dict[str, float]]] = {}
    for name in modules:
        by_depth = {}
        for depth in range(model.max_depth):
            hidden = torch.cat(activation_batches[name][depth])
            logits = torch.cat(logits_batches[depth])
            by_depth[str(depth + 1)] = _representation_summary(
                hidden, logits, positions_all,
            )
            if name in ("relation_fusion", "depth_gate"):
                nonlinearities.setdefault(name, {})[str(depth + 1)] = (
                    _nonlinearity_diagnostics(
                        name,
                        hidden,
                        preactivation_scale=(
                            model.shared_update.fusion_preactivation_scale
                            if name == "relation_fusion" else 1.0
                        ),
                    )
                )
        result[name] = by_depth
    return {
        "noise_level": float(noise_level),
        "configured_depth_gate_mode": model.shared_update.depth_gate_mode,
        "bypassed_components": ["depth_gate"] if model.shared_update.depth_gate_mode == "open" else [],
        "effective_open_gate_value": 1.0 if model.shared_update.depth_gate_mode == "open" else None,
        "components": result,
        "nonlinearity_diagnostics": nonlinearities,
        "interpretation_boundary": (
            "Activation variation localizes representation collapse within this model path; "
            "it does not establish semantic understanding or causal attribution by itself."
        ),
    }


@torch.no_grad()
def _gate_intervention_audit(model, examples, *, batch_size: int, noise_level: float) -> dict[str, Any]:
    """Causally probe whether the learned depth gate suppresses context-bearing updates."""
    if model.shared_update.depth_gate_mode == "open":
        return {
            "configured_mode": "open",
            "interventions": {},
            "skipped_reason": "The trained model already bypasses the learned gate; a learned-vs-forced-open hook comparison is not applicable.",
            "interpretation_boundary": "The open-gate training variant is evaluated as configured; it is not a causal comparison against a learned-gate checkpoint.",
        }
    module = model.shared_update.depth_gate
    was_training = model.training
    results: dict[str, Any] = {}
    try:
        for mode in ("learned", "constant_logit_one", "forced_open"):
            handles = []
            if mode in ("constant_logit_one", "forced_open"):
                forced_logit = 1.0 if mode == "constant_logit_one" else 20.0
                def force_gate_logit(_module, _inputs, output, value=forced_logit):
                    return torch.full_like(output, value)
                handles.append(module.register_forward_hook(force_gate_logit))
            model.eval()
            logits_by_depth: list[list[torch.Tensor]] = [[] for _ in range(model.max_depth)]
            targets_all: list[torch.Tensor] = []
            positions_all: list[torch.Tensor] = []
            try:
                for start in range(0, len(examples), batch_size):
                    inputs, noise, targets, positions = _make_batch(
                        examples, start=start, batch_size=batch_size,
                        max_seq_len=model.config.max_seq_len,
                        mask_token_id=model.mask_token_id, noise_level=noise_level,
                    )
                    output = model(
                        inputs, mask_ratio=noise,
                        depths=tuple(range(1, model.max_depth + 1)),
                        return_latents=True,
                    )
                    rows = torch.arange(len(targets), device=targets.device)
                    targets_all.append(targets)
                    positions_all.append(positions)
                    for depth, logits in enumerate(output["logits_by_depth"]):
                        logits_by_depth[depth].append(logits[rows, positions].float())
            finally:
                for handle in handles:
                    handle.remove()
            targets = torch.cat(targets_all)
            rows_result = {}
            for depth, chunks in enumerate(logits_by_depth):
                logits = torch.cat(chunks)
                from prototype.classiang_unicode_prefix_next_token import _mask_non_target_logits
                logits = _mask_non_target_logits(logits)
                prediction = logits.argmax(dim=-1)
                known = targets.ge(4)
                rows_result[str(depth + 1)] = {
                    "examples": int(targets.numel()),
                    "known_target_count": int(known.sum().item()),
                    "known_target_top1_accuracy": float(
                        (prediction[known] == targets[known]).float().mean().item()
                    ) if bool(known.any()) else None,
                    "distinct_top1_count": int(prediction.unique().numel()),
                    "predicted_unk_rate": float(prediction.eq(UNICODE_UNK_ID).float().mean().item()),
                    "mean_entropy_bits": float((
                        -(torch.softmax(logits, dim=-1) *
                          torch.log2(torch.softmax(logits, dim=-1).clamp_min(1e-12))).sum(-1)
                    ).mean().item()),
                }
            results[mode] = rows_result
    finally:
        model.train(was_training)
    return {
        "configured_mode": "learned",
        "interventions": results,
        "intervention_gate_values": {
            "constant_logit_one": float(torch.sigmoid(torch.tensor(1.0)).item()),
            "forced_open": float(torch.sigmoid(torch.tensor(20.0)).item()),
        },
        "interpretation_boundary": (
            "Constant-logit and forced-open modes are interventions on this checkpoint, not trained alternatives; "
            "they localize gate sensitivity but do not establish semantic competence."
        ),
    }


def _checkpoint_max_vocab_chars(checkpoint: dict[str, Any]) -> int:
    """Return the exact vocabulary budget recorded by the training checkpoint."""
    training_config = checkpoint.get("training_config")
    if not isinstance(training_config, dict):
        training_config = {}
    max_chars = training_config.get("max_vocab_chars")
    if max_chars is None:
        # Older v1 checkpoints predate the explicit budget field. Their stored
        # vocabulary is already the exact train-only truncated vocabulary, so
        # its length is a lossless cap for reconstructing that same vocabulary.
        stored_vocabulary = checkpoint.get("vocabulary")
        if not isinstance(stored_vocabulary, list) or not stored_vocabulary:
            raise ValueError("legacy checkpoint must contain a non-empty vocabulary")
        max_chars = len(stored_vocabulary)
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("checkpoint max_vocab_chars must be a positive integer")
    return max_chars


def diagnose_prefix_checkpoint(corpus_dir: str | Path, checkpoint_path: str | Path,
                               *, max_dev_examples: int = 4096, seed: int = 17,
                               batch_size: int = 64, generation_tokens: int = 16) -> dict[str, Any]:
    for value, name in ((max_dev_examples, "max_dev_examples"), (batch_size, "batch_size"), (generation_tokens, "generation_tokens")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    snapshot, train_raw, dev_raw = load_source_text_seed(corpus_dir, license_cohort="CC0-1.0")
    train_rows, dev_rows = list(train_raw), list(dev_raw)
    random.Random(seed).shuffle(train_rows)
    random.Random(seed + 1).shuffle(dev_rows)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    training_config = checkpoint.get("training_config")
    max_vocab_chars_source = (
        "checkpoint_training_config"
        if isinstance(training_config, dict)
        and training_config.get("max_vocab_chars") is not None
        else "stored_vocabulary_length_legacy"
    )
    max_vocab_chars = _checkpoint_max_vocab_chars(checkpoint)
    vocabulary = UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows], max_chars=max_vocab_chars,
    )
    if tuple(checkpoint["vocabulary"]) != vocabulary.characters:
        raise ValueError("checkpoint vocabulary differs from exact admitted train-only vocabulary")
    config = checkpoint["model_config"]
    model = NativeUnicodeLocalContextDenoiser(
        vocabulary, dimension=config["dimension"], slots=config["slots"],
        max_seq_len=config["max_seq_len"], max_depth=config["max_depth"],
        local_kernel_size=config["local_kernel_size"],
        fusion_preactivation_scale=config.get("fusion_preactivation_scale", 1.0),
        depth_gate_mode=config.get("depth_gate_mode", "learned"),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    train_windows = _windows(train_rows, vocabulary, model.config.max_seq_len)
    dev_windows = _windows(dev_rows, vocabulary, model.config.max_seq_len)
    train_available = _examples(train_windows, seed=seed, all_positions=False)
    train_selected = _bounded_examples(train_available, max_examples=min(4096, len(train_available)), seed=seed + 17)
    dev_available = _examples(dev_windows, seed=seed + 1, all_positions=True)
    dev_selected = _bounded_examples(dev_available, max_examples=min(max_dev_examples, len(dev_available)), seed=seed + 29)

    def coverage(rows: list[dict]) -> dict[str, Any]:
        total = unknown = 0
        unseen = Counter()
        for row in rows:
            for char in row["text"]:
                total += 1
                if char not in vocabulary.char_to_id:
                    unknown += 1
                    unseen[char] += 1
        return {
            "codepoints": total,
            "unknown_codepoints": unknown,
            "unknown_rate": unknown / max(1, total),
            "unique_unknown_codepoints": len(unseen),
            "top_unknown_characters": [{"character": c, "count": n} for c, n in unseen.most_common(20)],
        }

    def target_unk_rate(rows: list[tuple[list[int], int]]) -> float:
        return sum(target == UNICODE_UNK_ID for _, target in rows) / max(1, len(rows))

    prompts = []
    for row in dev_rows[:12]:
        raw = row["text"][:min(8, max(1, len(row["text"]) // 4))]
        if raw:
            prompts.append({"kind": "raw", "text": raw})
    prompts.extend(sample_known_prompts(
        dev_rows,
        vocabulary,
        per_record=2,
        max_chars=min(8, generation_tokens),
        seed=seed + 101,
    ))

    return {
        "benchmark_id": "zhouyi-ai.unicode-prefix-unk-conditioning-diagnostic-v1",
        "source_seed_manifest_sha256": snapshot["manifest"].get("unsupervised_pretraining_admission", {}).get("source_seed_manifest_sha256"),
        "checkpoint_sha256": _sha256(Path(checkpoint_path)),
        "checkpoint_parameter_count": model.parameter_count(),
        "protocol": {
            "seed": seed, "train_records": len(train_rows), "dev_records": len(dev_rows),
            "max_vocab_chars": max_vocab_chars,
            "fusion_preactivation_scale": float(model.shared_update.fusion_preactivation_scale),
            "depth_gate_mode": model.shared_update.depth_gate_mode,
            "max_vocab_chars_source": max_vocab_chars_source,
            "vocabulary_character_count": len(vocabulary.characters),
            "train_windows": len(train_windows), "dev_windows": len(dev_windows),
            "train_examples_available": len(train_available), "train_examples_selected": len(train_selected),
            "train_selected_unknown_target_rate": target_unk_rate(train_selected),
            "dev_examples_available": len(dev_available), "dev_examples_selected": len(dev_selected),
            "dev_selected_unknown_target_rate": target_unk_rate(dev_selected),
            "full_train_codepoint_coverage": coverage(train_rows),
            "full_dev_codepoint_coverage": coverage(dev_rows),
            "locked_test_opened": False, "query_labels_used_for_selection": False,
        },
        "dev_target_group_evaluation": _target_group_eval(model, dev_selected, batch_size=batch_size, noise_level=1.0),
        "depth_representation_audit": _depth_representation_audit(model, dev_selected, batch_size=batch_size, noise_level=1.0),
        "activation_flow_audit": _activation_flow_audit(model, dev_selected, batch_size=batch_size, noise_level=1.0),
        "gate_intervention_audit": _gate_intervention_audit(model, dev_selected, batch_size=batch_size, noise_level=1.0),
        "prompt_conditioning": _prompt_eval(model, vocabulary, prompts, depth=model.max_depth, generation_tokens=generation_tokens),
        "claim_boundary": (
            "Development-only diagnostic of a fixed prefix checkpoint. It separates "
            "known-codepoint and UNK target behavior and compares raw versus known-only "
            "prompts and UNK-suppressed decoding. It does not alter checkpoint weights, "
            "open locked test data, or establish semantic language competence."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-dev-examples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--generation-tokens", type=int, default=16)
    args = parser.parse_args()
    report = diagnose_prefix_checkpoint(
        args.corpus_dir, args.checkpoint, max_dev_examples=args.max_dev_examples,
        seed=args.seed, batch_size=args.batch_size, generation_tokens=args.generation_tokens,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "protocol": report["protocol"],
        "dev_target_group_evaluation": report["dev_target_group_evaluation"],
        "depth_representation_audit": report["depth_representation_audit"],
        "activation_flow_audit": report["activation_flow_audit"],
        "prompt_conditioning_summary": {
            k: v for k, v in report["prompt_conditioning"].items() if k not in ("rows", "generation")
        },
        "generation": report["prompt_conditioning"]["generation"],
        "checkpoint_sha256": report["checkpoint_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
