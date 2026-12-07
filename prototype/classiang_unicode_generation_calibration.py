"""Calibrate inference noise levels against the exact training corruption schedule."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from prototype.classiang_native_text_pretrain import load_source_text_seed
from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
from prototype.classiang_unicode_wavefront import (
    BOS_ID, UnicodeCharacterVocabulary, generate_unicode_left_to_right_reference,
    generate_unicode_wavefront,
)


TRAINING_NOISE_LEVELS = (0.25, 0.4125, 0.575, 0.7375, 0.9, 1.0)


def _decode_suffix(vocabulary, sequence, prefix_length):
    text, unknown = vocabulary.decode(sequence[0, prefix_length:].tolist())
    return {"text": text, "unknown_codepoints": unknown}


def calibrate_generation(
    corpus_dir: str | Path,
    checkpoint_path: str | Path,
    *,
    license_cohort: str = "CC0-1.0",
    noise_levels=TRAINING_NOISE_LEVELS,
    generation_tokens: int = 16,
    wavefront_steps: int = 4,
):
    snapshot, train_all, dev_all = load_source_text_seed(
        corpus_dir, license_cohort=license_cohort,
    )
    train_rows, dev_rows = list(train_all), list(dev_all)
    random.Random(17).shuffle(train_rows)
    random.Random(18).shuffle(dev_rows)
    vocabulary = UnicodeCharacterVocabulary.fit(
        [row["text"] for row in train_rows], max_chars=1024,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    if tuple(checkpoint["vocabulary"]) != vocabulary.characters:
        raise ValueError("checkpoint vocabulary does not match the admitted train-only corpus")
    model = NativeUnicodeLocalContextDenoiser(
        vocabulary,
        dimension=config["dimension"],
        slots=config["slots"],
        max_seq_len=config["max_seq_len"],
        max_depth=config["max_depth"],
        local_kernel_size=config["local_kernel_size"],
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    noise_levels = tuple(noise_levels)
    prompts = []
    for row in dev_rows[:3]:
        text = row["text"]
        prompt = text[:min(8, max(1, len(text) // 4))]
        if not prompt:
            prompt = "天"
        payload, prompt_unknown = vocabulary.encode(prompt, add_special_tokens=False)
        prefix = torch.tensor([[BOS_ID, *payload]], dtype=torch.long)
        count = min(generation_tokens, model.config.max_seq_len - prefix.shape[1])
        if count < 1:
            continue
        prompts.append({
            "prompt": prompt, "prefix": prefix,
            "prompt_unknown_codepoints": prompt_unknown,
            "generation_tokens": count,
            "next_char": text[len(prompt)] if len(text) > len(prompt) else None,
            "next_token_id": vocabulary.char_to_id.get(text[len(prompt)], 3) if len(text) > len(prompt) else None,
        })
    if len(prompts) < 2:
        raise ValueError("calibration requires at least two validation prompts")

    results = []
    prompt_logit_sensitivity = []
    for noise_level in noise_levels:
        for depth in range(1, model.max_depth + 1):
            distributions = []
            prompt_rows = []
            for item in prompts:
                prefix = item["prefix"]
                mask_slot = torch.full((1, 1), model.mask_token_id, dtype=prefix.dtype)
                input_ids = torch.cat((prefix, mask_slot), dim=1)
                noise = torch.zeros((1, input_ids.shape[1]), dtype=torch.float32)
                noise[:, -1] = float(noise_level)
                logits = model(input_ids, mask_ratio=noise, depths=(depth,))["logits_by_depth"][0][0, -1].float()
                logits[0] = -torch.inf
                logits[1] = -torch.inf
                logits[2] = -torch.inf
                probabilities = torch.softmax(logits, dim=-1)
                distributions.append(probabilities)
                predicted_id = int(probabilities.argmax().item())
                target_id = item["next_token_id"]
                prompt_rows.append({
                    "prompt": item["prompt"],
                    "next_char": item["next_char"],
                    "predicted_token_id": predicted_id,
                    "target_token_id": target_id,
                    "target_nll_nats": float(-torch.log(probabilities[target_id].clamp_min(1e-12)).item()) if target_id is not None else None,
                    "top1_correct": predicted_id == target_id if target_id is not None else None,
                })
            pairwise_jsd = []
            for left in range(len(distributions)):
                for right in range(left + 1, len(distributions)):
                    p, q = distributions[left], distributions[right]
                    midpoint = (p + q) * 0.5
                    jsd = 0.5 * torch.sum(p * (torch.log(p.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
                    jsd += 0.5 * torch.sum(q * (torch.log(q.clamp_min(1e-12)) - torch.log(midpoint.clamp_min(1e-12))))
                    pairwise_jsd.append(float(jsd.item()))
            prompt_logit_sensitivity.append({
                "noise_level": float(noise_level),
                "depth": depth,
                "distinct_top1_count": len({row["predicted_token_id"] for row in prompt_rows}),
                "mean_pairwise_jsd_nats": sum(pairwise_jsd) / len(pairwise_jsd) if pairwise_jsd else 0.0,
                "mean_next_token_nll_nats": sum(row["target_nll_nats"] for row in prompt_rows if row["target_nll_nats"] is not None) / max(1, sum(row["target_nll_nats"] is not None for row in prompt_rows)),
                "next_token_top1_accuracy": sum(bool(row["top1_correct"]) for row in prompt_rows if row["top1_correct"] is not None) / max(1, sum(row["top1_correct"] is not None for row in prompt_rows)),
                "prompts": prompt_rows,
            })
    for noise_level in noise_levels:
        if isinstance(noise_level, bool) or not isinstance(noise_level, (int, float)) or not 0 <= noise_level <= 1:
            raise ValueError("noise levels must be finite values in [0, 1]")
        for depth in range(1, model.max_depth + 1):
            for mode in ("wavefront", "left_to_right"):
                outputs = []
                rows = []
                for item in prompts:
                    prefix = item["prefix"]
                    if mode == "wavefront":
                        sequence, trace = generate_unicode_wavefront(
                            model, prefix,
                            max_new_tokens=item["generation_tokens"],
                            denoising_steps=min(wavefront_steps, item["generation_tokens"]),
                            depth=depth, noise_level=float(noise_level),
                        )
                    else:
                        sequence = generate_unicode_left_to_right_reference(
                            model, prefix,
                            max_new_tokens=item["generation_tokens"],
                            depth=depth, noise_level=float(noise_level),
                        )
                        trace = []
                    decoded = _decode_suffix(vocabulary, sequence, prefix.shape[1])
                    decoded["text"].encode("utf-8", errors="strict")
                    outputs.append(decoded["text"])
                    rows.append({
                        "prompt": item["prompt"],
                        "prompt_unknown_codepoints": item["prompt_unknown_codepoints"],
                        "generated": decoded["text"],
                        "output_unknown_codepoints": decoded["unknown_codepoints"],
                        "utf8_valid": True,
                        "unique_character_ratio": len(set(decoded["text"])) / len(decoded["text"]) if decoded["text"] else 0.0,
                        "trace": trace,
                    })
                results.append({
                    "noise_level": float(noise_level),
                    "depth": depth,
                    "sampler": mode,
                    "prompt_count": len(rows),
                    "distinct_output_count": len(set(outputs)),
                    "mean_unique_character_ratio": sum(x["unique_character_ratio"] for x in rows) / len(rows),
                    "mean_unknown_codepoints": sum(x["output_unknown_codepoints"] for x in rows) / len(rows),
                    "rows": rows,
                })

    return {
        "benchmark_id": "zhouyi-ai.unicode-generation-noise-calibration-v1",
        "source_seed_manifest_sha256": snapshot["manifest"].get("unsupervised_pretraining_admission", {}).get("source_seed_manifest_sha256"),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "protocol": {
            "train_records": len(train_rows), "dev_records": len(dev_rows),
            "max_chars": 1024, "seed": 17,
            "noise_levels": list(noise_levels),
            "training_mask_schedule": [0.25, 0.4125, 0.575, 0.7375, 0.9],
            "prompt_count": len(prompts),
            "locked_test_opened": False,
        },
        "prompt_logit_sensitivity": prompt_logit_sensitivity,
        "results": results,
        "claim_boundary": "Inference-only calibration of mask-noise conditioning on the existing checkpoint. Prompt distinctness on three development prompts is a diagnostic, not a semantic-quality benchmark.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = calibrate_generation(args.corpus_dir, args.checkpoint)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summaries = [
        {k: row[k] for k in ("noise_level", "depth", "sampler", "distinct_output_count", "mean_unique_character_ratio", "mean_unknown_codepoints")}
        for row in report["results"]
    ]
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
