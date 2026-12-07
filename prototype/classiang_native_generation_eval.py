"""Canonical prompt-conditioned generation probe for native Classiang checkpoints.

This evaluates checkpoints through the repository's production model loader and
streaming generation APIs. It is a diagnostic, not a semantic capability score.
"""
from __future__ import annotations

import argparse
import json
import math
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


def _decode_generated(token_ids: list[int], *, byte_offset: int, decode_utf8_bytes) -> tuple[str, bool]:
    generated_bytes = bytes(
        int(token_id) - byte_offset for token_id in token_ids
        if int(token_id) >= byte_offset
    )
    try:
        return generated_bytes.decode("utf-8", errors="strict"), True
    except UnicodeDecodeError:
        return decode_utf8_bytes(token_ids), False


def _common_prefix_ratio(left: str, right: str) -> float:
    """Return shared-prefix length divided by the longer output length."""
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    prefix = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        prefix += 1
    return prefix / denominator


def _summarize_outputs(outputs: list[str]) -> dict:
    overlap = _pairwise_common_span_metrics(outputs)
    return {
        "prompt_count": len(outputs),
        "distinct_output_count": len(set(outputs)),
        "mean_unique_character_ratio": sum(
            len(set(text)) / len(text) if text else 0.0 for text in outputs
        ) / len(outputs) if outputs else 0.0,
        "mean_bigram_repeat_rate": sum(_repeat_rate(text, 2) for text in outputs) / len(outputs) if outputs else 0.0,
        "mean_trigram_repeat_rate": sum(_repeat_rate(text, 3) for text in outputs) / len(outputs) if outputs else 0.0,
        **overlap,
    }


def evaluate_checkpoint(
    checkpoint: str | Path, *, max_new_tokens: int = 160,
    tokenizer_path_override: str | Path | None = None,
    sampling_temperatures: tuple[float, ...] | list[float] = (),
    sampling_seeds: tuple[int, ...] | list[int] = (17, 29, 43),
) -> dict:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    temperatures = tuple(sampling_temperatures)
    seeds = tuple(sampling_seeds)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or value <= 0 or not math.isfinite(value)
           for value in temperatures):
        raise ValueError("sampling temperatures must be finite and positive")
    if temperatures and (
        not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("sampling seeds must be non-empty, unique integers")
    import torch
    from prototype.classiang_native_language import (
        BOS_ID, BYTE_OFFSET, decode_utf8_bytes, encode_utf8_bytes, load_native_language_checkpoint,
    )
    from prototype.classiang_native_char_tokenizer import CharacterByteFallbackTokenizer

    model = load_native_language_checkpoint(checkpoint, map_location="cpu")
    tokenizer = None
    if model.config.tokenizer_sha256 is not None:
        tokenizer_path = (
            Path(tokenizer_path_override)
            if tokenizer_path_override is not None
            else Path(checkpoint).with_suffix(".tokenizer.json")
        )
        tokenizer = CharacterByteFallbackTokenizer.load(tokenizer_path)
        if tokenizer.sha256 != model.config.tokenizer_sha256:
            raise ValueError("checkpoint/tokenizer SHA-256 mismatch")
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("checkpoint/tokenizer vocabulary size mismatch")
    elif tokenizer_path_override is not None:
        raise ValueError("a tokenizer path was supplied for a byte-only checkpoint")
    model.eval()
    rows = []
    serial_outputs = []
    parallel_outputs = []
    block_size = model.config.parallel_prediction_horizon
    with torch.no_grad():
        for prompt in DEFAULT_PROMPTS:
            prompt_tokens = (
                tokenizer.encode(prompt, add_special_tokens=False)
                if tokenizer is not None
                else encode_utf8_bytes(prompt, add_special_tokens=False)
            )
            prompt_ids = torch.tensor([[BOS_ID, *prompt_tokens]], dtype=torch.long)
            generated, _ = model.generate_stream(
                prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0,
                do_sample=False,
            )
            parallel_generated, _ = model.generate_parallel_stream(
                prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0,
                do_sample=False, block_size=block_size,
            )
            token_ids = generated[0].tolist()
            parallel_token_ids = parallel_generated[0].tolist()
            if tokenizer is None:
                text, utf8_valid = _decode_generated(
                    token_ids, byte_offset=BYTE_OFFSET, decode_utf8_bytes=decode_utf8_bytes,
                )
                parallel_text, parallel_utf8_valid = _decode_generated(
                    parallel_token_ids, byte_offset=BYTE_OFFSET, decode_utf8_bytes=decode_utf8_bytes,
                )
            else:
                try:
                    text = tokenizer.decode(token_ids, errors="strict")
                    utf8_valid = True
                except UnicodeDecodeError:
                    text = tokenizer.decode(token_ids, errors="replace")
                    utf8_valid = False
                try:
                    parallel_text = tokenizer.decode(parallel_token_ids, errors="strict")
                    parallel_utf8_valid = True
                except UnicodeDecodeError:
                    parallel_text = tokenizer.decode(parallel_token_ids, errors="replace")
                    parallel_utf8_valid = False
            serial_outputs.append(text)
            parallel_outputs.append(parallel_text)
            rows.append({
                "prompt": prompt,
                "generated": text,
                "generated_token_count": len(token_ids),
                "utf8_valid": utf8_valid,
                "unique_character_ratio": len(set(text)) / len(text) if text else 0.0,
                "bigram_repeat_rate": _repeat_rate(text, 2),
                "trigram_repeat_rate": _repeat_rate(text, 3),
                "contains_replacement_character": "\ufffd" in text,
                "parallel_generated": parallel_text,
                "parallel_generated_token_count": len(parallel_token_ids),
                "parallel_utf8_valid": parallel_utf8_valid,
                "parallel_contains_replacement_character": "\ufffd" in parallel_text,
                "serial_parallel_common_prefix_ratio": _common_prefix_ratio(text, parallel_text),
                "serial_parallel_exact_match": text == parallel_text,
            })
    sampling_diagnostics = None
    if temperatures:
        sampling_results = []
        sampling_rows = []
        with torch.random.fork_rng(devices=[]):
            for temperature in temperatures:
                sampled_outputs = []
                temperature_rows = []
                for seed in seeds:
                    torch.manual_seed(seed)
                    for prompt in DEFAULT_PROMPTS:
                        prompt_tokens = (
                            tokenizer.encode(prompt, add_special_tokens=False)
                            if tokenizer is not None
                            else encode_utf8_bytes(prompt, add_special_tokens=False)
                        )
                        prompt_ids = torch.tensor([[BOS_ID, *prompt_tokens]], dtype=torch.long)
                        sampled, _ = model.generate_stream(
                            prompt_ids, max_new_tokens=max_new_tokens,
                            temperature=float(temperature), do_sample=True,
                        )
                        token_ids = sampled[0].tolist()
                        if tokenizer is None:
                            text, utf8_valid = _decode_generated(
                                token_ids, byte_offset=BYTE_OFFSET,
                                decode_utf8_bytes=decode_utf8_bytes,
                            )
                        else:
                            try:
                                text = tokenizer.decode(token_ids, errors="strict")
                                utf8_valid = True
                            except UnicodeDecodeError:
                                text = tokenizer.decode(token_ids, errors="replace")
                                utf8_valid = False
                        sampled_outputs.append(text)
                        row = {
                            "temperature": float(temperature),
                            "seed": seed,
                            "prompt": prompt,
                            "generated": text,
                            "generated_token_count": len(token_ids),
                            "utf8_valid": utf8_valid,
                            "contains_replacement_character": "\ufffd" in text,
                        }
                        sampling_rows.append(row)
                        temperature_rows.append(row)
                sampling_results.append({
                    "temperature": float(temperature),
                    "seed_count": len(seeds),
                    **_summarize_outputs(sampled_outputs),
                    "utf8_valid_output_count": sum(
                        1 for row in temperature_rows if row["utf8_valid"]
                    ),
                })
        sampling_diagnostics = {
            "method": "categorical sampling from temperature-scaled logits; no top-k/top-p or repetition penalty",
            "temperatures": [float(value) for value in temperatures],
            "seeds": list(seeds),
            "results": sampling_results,
            "rows": sampling_rows,
            "claim_boundary": (
                "Sampling diversity is a decoding diagnostic, not evidence of semantic correctness. "
                "Sampling cannot repair a model that has not learned the source distribution."
            ),
        }
    return {
        "format": "zhouyi-ai.native-classiang-generation-evaluation",
        "schema_version": 4,
        "checkpoint": str(checkpoint),
        "parameter_count": model.parameter_count(),
        "architecture": model.architecture,
        "tokenizer": (
            {
                "type": "character_byte_fallback",
                "sha256": tokenizer.sha256,
                "vocab_size": tokenizer.vocab_size,
                "character_token_count": len(tokenizer.characters),
            }
            if tokenizer is not None else {"type": "utf8_bytes", "sha256": None, "vocab_size": model.config.vocab_size}
        ),
        "decode": "greedy",
        "parallel_decode": "parallel_greedy",
        "sampling_diagnostics": sampling_diagnostics,
        "parallel_block_size": block_size,
        "max_new_tokens": max_new_tokens,
        "prompt_count": len(rows),
        "distinct_output_count": len(set(serial_outputs)),
        "utf8_valid_output_count": sum(1 for row in rows if row["utf8_valid"]),
        "outputs_with_replacement_character": sum(
            1 for row in rows if row["contains_replacement_character"]
        ),
        "mean_unique_character_ratio": sum(r["unique_character_ratio"] for r in rows) / len(rows),
        "mean_bigram_repeat_rate": sum(r["bigram_repeat_rate"] for r in rows) / len(rows),
        "mean_trigram_repeat_rate": sum(r["trigram_repeat_rate"] for r in rows) / len(rows),
        **_pairwise_common_span_metrics(serial_outputs),
        "serial_parallel_agreement": {
            "mean_common_prefix_ratio": sum(r["serial_parallel_common_prefix_ratio"] for r in rows) / len(rows),
            "exact_match_count": sum(1 for r in rows if r["serial_parallel_exact_match"]),
            "exact_match_rate": sum(1 for r in rows if r["serial_parallel_exact_match"]) / len(rows),
            "normalization": "common_prefix_characters / max(serial_length, parallel_length)",
        },
        "parallel_greedy": {
            **_summarize_outputs(parallel_outputs),
            "utf8_valid_output_count": sum(1 for row in rows if row["parallel_utf8_valid"]),
            "outputs_with_replacement_character": sum(
                1 for row in rows if row["parallel_contains_replacement_character"]
            ),
        },
        "rows": rows,
        "claim_boundary": (
            "Deterministic serial and parallel-within-block generation diagnostics "
            "through canonical streaming APIs. Parallel decoding commits each block "
            "recurrently and is not fully non-autoregressive. Cross-prompt overlap "
            "measures output similarity only, not semantic quality. This is not a "
            "semantic Gold evaluation or proof of general language/reasoning capability."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--tokenizer", default=None, help="tokenizer JSON for extended character-byte checkpoints; defaults beside checkpoint")
    parser.add_argument("--sampling-temperatures", type=float, nargs="*", default=[])
    parser.add_argument("--sampling-seeds", type=int, nargs="*", default=[17, 29, 43])
    args = parser.parse_args(argv)
    report = evaluate_checkpoint(
        args.checkpoint,
        max_new_tokens=args.max_new_tokens,
        tokenizer_path_override=args.tokenizer,
        sampling_temperatures=args.sampling_temperatures,
        sampling_seeds=args.sampling_seeds,
    )
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
