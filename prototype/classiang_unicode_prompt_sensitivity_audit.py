"""Audit prompt sensitivity and generation stability of a trained Unicode prefix model.

This is an evaluation-only follow-up to the prefix-to-next-codepoint experiment.
It reuses its exact checkpoint, prompt set, train-only vocabulary and dev prompts;
it does not train, read locked labels, or modify the source checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from prototype.classiang_native_language import BOS_ID, EOS_ID, PAD_ID
from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
from prototype.classiang_unicode_wavefront import (
    UnicodeCharacterVocabulary,
    generate_unicode_left_to_right_reference,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsd(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.float().clamp_min(1e-12)
    right = right.float().clamp_min(1e-12)
    left = left / left.sum()
    right = right / right.sum()
    middle = (left + right) * 0.5
    value = 0.5 * torch.sum(left * (left.log() - middle.log()))
    value += 0.5 * torch.sum(right * (right.log() - middle.log()))
    return float(value.item())


def _next_distribution(model, prefix_ids, noise_level: float):
    prefix = torch.tensor([[BOS_ID, *prefix_ids]], dtype=torch.long)
    mask = torch.full((1, 1), model.mask_token_id, dtype=torch.long)
    inputs = torch.cat((prefix, mask), dim=1)
    noise = torch.zeros_like(inputs, dtype=torch.float32)
    noise[:, -1] = float(noise_level)
    logits = model(
        inputs, mask_ratio=noise, depths=(model.max_depth,)
    )["logits_by_depth"][0][0, -1].float().clone()
    logits[[PAD_ID, BOS_ID, EOS_ID]] = -torch.inf
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def audit(checkpoint_path: str | Path, training_report_path: str | Path,
          output_path: str | Path, *, generation_tokens: int = 16):
    checkpoint_path = Path(checkpoint_path)
    training_report_path = Path(training_report_path)
    training_report = json.loads(training_report_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    expected_sha = training_report.get("checkpoint_sha256")
    actual_sha = _sha256(checkpoint_path)
    if not expected_sha or expected_sha != actual_sha:
        raise ValueError("checkpoint SHA-256 does not match the training report")
    if training_report.get("protocol", {}).get("locked_test_opened") is not False:
        raise ValueError("training report does not certify a sealed locked test")
    if training_report.get("protocol", {}).get("future_context_visible") is not False:
        raise ValueError("training report does not certify prefix-only inputs")

    vocabulary = UnicodeCharacterVocabulary(tuple(checkpoint["vocabulary"]))
    config = checkpoint["model_config"]
    model = NativeUnicodeLocalContextDenoiser(
        vocabulary,
        dimension=int(config["dimension"]),
        slots=int(config["slots"]),
        max_seq_len=int(config["max_seq_len"]),
        max_depth=int(config["max_depth"]),
        local_kernel_size=int(config["local_kernel_size"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    prompts = training_report.get("generation", {}).get("rows", [])
    if len(prompts) < 2:
        raise ValueError("training report must contain at least two development prompts")
    noise_levels = training_report.get("protocol", {}).get("noise_levels", [])
    if not noise_levels:
        raise ValueError("training report is missing the declared noise-level sweep")

    encoded = []
    for row in prompts:
        prompt = str(row.get("prompt", ""))
        ids, unknown = vocabulary.encode(prompt, add_special_tokens=False)
        if not ids:
            continue
        if len(ids) + generation_tokens + 1 > int(config["max_seq_len"]):
            continue
        encoded.append({"prompt": prompt, "ids": list(ids), "unknown": int(unknown)})
    if len(encoded) < 2:
        raise ValueError("fewer than two usable prompts remain after vocabulary encoding")

    results = {}
    for raw_noise in noise_levels:
        noise = float(raw_noise)
        distributions = []
        counterfactual_jsd = []
        counterfactual_top1_changes = []
        generations = []
        for row in encoded:
            distribution = _next_distribution(model, row["ids"], noise)
            distributions.append(distribution)
            ids = row["ids"]
            if len(ids) > 1:
                rotated = ids[1:] + ids[:1]
                alternative = _next_distribution(model, rotated, noise)
                counterfactual_jsd.append(_jsd(distribution, alternative))
                counterfactual_top1_changes.append(
                    int(distribution.argmax().item() != alternative.argmax().item())
                )

            prefix = torch.tensor([[BOS_ID, *ids]], dtype=torch.long)
            generated = generate_unicode_left_to_right_reference(
                model, prefix, max_new_tokens=generation_tokens,
                depth=model.max_depth, noise_level=noise,
            )
            text, unknown = vocabulary.decode(
                generated[0, prefix.shape[1]:].tolist()
            )
            generations.append({
                "prompt": row["prompt"],
                "generated": text,
                "prompt_unknown_codepoints": row["unknown"],
                "output_unknown_codepoints": int(unknown),
                "unique_codepoint_ratio": (
                    len(set(text)) / len(text) if text else 0.0
                ),
                "adjacent_repeat_rate": (
                    sum(text[i] == text[i - 1] for i in range(1, len(text)))
                    / max(1, len(text) - 1)
                ),
            })

        pairwise = [
            _jsd(distributions[i], distributions[j])
            for i in range(len(distributions))
            for j in range(i + 1, len(distributions))
        ]
        top1 = [int(row.argmax().item()) for row in distributions]
        outputs = [row["generated"] for row in generations]
        results[str(noise)] = {
            "prompt_count": len(encoded),
            "distinct_next_token_top1_count": len(set(top1)),
            "mean_pairwise_prompt_jsd_nats": (
                sum(pairwise) / len(pairwise) if pairwise else 0.0
            ),
            "same_length_rotated_prefix_comparisons": len(counterfactual_jsd),
            "mean_original_vs_rotated_prefix_jsd_nats": (
                sum(counterfactual_jsd) / len(counterfactual_jsd)
                if counterfactual_jsd else 0.0
            ),
            "rotated_prefix_top1_change_rate": (
                sum(counterfactual_top1_changes) / len(counterfactual_top1_changes)
                if counterfactual_top1_changes else 0.0
            ),
            "distinct_generation_count": len(set(outputs)),
            "mean_unique_codepoint_ratio": (
                sum(row["unique_codepoint_ratio"] for row in generations)
                / len(generations)
            ),
            "mean_adjacent_repeat_rate": (
                sum(row["adjacent_repeat_rate"] for row in generations)
                / len(generations)
            ),
            "rows": generations,
        }

    report = {
        "benchmark_id": "zhouyi-ai.unicode-prefix-prompt-sensitivity-audit-v1",
        "source_training_benchmark": training_report.get("benchmark_id"),
        "source_checkpoint_sha256": actual_sha,
        "source_seed_manifest_sha256": training_report.get("source_seed_manifest_sha256"),
        "protocol": {
            "noise_levels": [float(x) for x in noise_levels],
            "prompt_source": "exact development prompt set saved by the prefix-objective training report",
            "counterfactual": "same-length cyclic rotation of visible prefix codepoints",
            "locked_test_opened": False,
            "training_performed": False,
            "checkpoint_modified": False,
            "interpretation": "Distribution sensitivity is not semantic understanding; generation diversity is not language quality.",
        },
        "results_by_noise": results,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "checkpoint_sha256": actual_sha,
        "results_by_noise": {
            key: {name: value for name, value in row.items() if name != "rows"}
            for key, row in results.items()
        },
    }, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--generation-tokens", type=int, default=16)
    args = parser.parse_args()
    audit(
        args.checkpoint, args.training_report, args.output,
        generation_tokens=args.generation_tokens,
    )


if __name__ == "__main__":
    main()
