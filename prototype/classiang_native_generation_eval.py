"""Canonical prompt-conditioned generation probe for native Classiang checkpoints.

This evaluates checkpoints through the repository's production model loader and
streaming generation API. It is a diagnostic, not a semantic capability score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_PROMPTS = (
    "天地有道，万物有序。所谓",
    "人工智能是一种能够",
    "请解释什么是阴阳。",
    "《道德经》曰：道可道，非常道。其意是",
    "如果今天下雨，那么地面可能会",
)


def _repeat_rate(text: str, n: int) -> float:
    grams = [text[i:i+n] for i in range(max(0, len(text)-n+1))]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def _longest_common_span_length(left: str, right: str) -> int:
    """Return the longest exact contiguous span shared by two generated strings."""
    if len(left) > len(right):
        left, right = right, left
    previous = [0] * (len(left) + 1)
    longest = 0
    for right_char in right:
        current = [0] * (len(left) + 1)
        for index, left_char in enumerate(left, 1):
            if left_char == right_char:
                current[index] = previous[index - 1] + 1
                longest = max(longest, current[index])
        previous = current
    return longest


def _pairwise_common_span_metrics(outputs: list[str]) -> dict[str, float]:
    """Measure cross-prompt output overlap; this is a collapse diagnostic, not quality."""
    ratios = []
    for left_index, left in enumerate(outputs):
        for right in outputs[left_index + 1:]:
            denominator = min(len(left), len(right))
            ratios.append(
                _longest_common_span_length(left, right) / denominator
                if denominator else 0.0
            )
    return {
        "mean_pairwise_common_span_ratio": sum(ratios) / len(ratios) if ratios else 0.0,
        "max_pairwise_common_span_ratio": max(ratios, default=0.0),
    }


def evaluate_checkpoint(checkpoint: str | Path, *, max_new_tokens: int = 160) -> dict:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    import torch
    from prototype.classiang_native_language import (
        BOS_ID, BYTE_OFFSET, decode_utf8_bytes, encode_utf8_bytes, load_native_language_checkpoint,
    )

    model = load_native_language_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    rows = []
    with torch.no_grad():
        for prompt in DEFAULT_PROMPTS:
            prompt_ids = torch.tensor([[BOS_ID, *encode_utf8_bytes(prompt, add_special_tokens=False)]], dtype=torch.long)
            generated, _ = model.generate_stream(
                prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0,
                do_sample=False,
            )
            token_ids = generated[0].tolist()
            generated_bytes = bytes(
                int(token_id) - BYTE_OFFSET for token_id in token_ids
                if int(token_id) >= BYTE_OFFSET
            )
            try:
                text = generated_bytes.decode("utf-8", errors="strict")
                utf8_valid = True
            except UnicodeDecodeError:
                text = decode_utf8_bytes(token_ids)
                utf8_valid = False
            rows.append({
                "prompt": prompt,
                "generated": text,
                "generated_token_count": len(token_ids),
                "utf8_valid": utf8_valid,
                "unique_character_ratio": (
                    len(set(text)) / len(text) if text else 0.0
                ),
                "bigram_repeat_rate": _repeat_rate(text, 2),
                "trigram_repeat_rate": _repeat_rate(text, 3),
                "contains_replacement_character": "\\ufffd" in text,
            })
    outputs = [row["generated"] for row in rows]
    overlap = _pairwise_common_span_metrics(outputs)
    return {
        "format": "zhouyi-ai.native-classiang-generation-evaluation",
        "schema_version": 2,
        "checkpoint": str(checkpoint),
        "parameter_count": model.parameter_count(),
        "architecture": model.architecture,
        "decode": "greedy",
        "max_new_tokens": max_new_tokens,
        "prompt_count": len(rows),
        "distinct_output_count": len(set(outputs)),
        "utf8_valid_output_count": sum(1 for row in rows if row["utf8_valid"]),
        "outputs_with_replacement_character": sum(
            1 for row in rows if row["contains_replacement_character"]
        ),
        "mean_unique_character_ratio": sum(r["unique_character_ratio"] for r in rows) / len(rows),
        "mean_bigram_repeat_rate": sum(r["bigram_repeat_rate"] for r in rows) / len(rows),
        "mean_trigram_repeat_rate": sum(r["trigram_repeat_rate"] for r in rows) / len(rows),
        **overlap,
        "rows": rows,
        "claim_boundary": (
            "Deterministic generation diagnostic through the canonical checkpoint "
            "loader and streaming API; cross-prompt common-span ratios measure output "
            "overlap only, not semantic quality. This is not a semantic Gold evaluation "
            "or proof of general language/reasoning capability."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args(argv)
    report = evaluate_checkpoint(args.checkpoint, max_new_tokens=args.max_new_tokens)
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
