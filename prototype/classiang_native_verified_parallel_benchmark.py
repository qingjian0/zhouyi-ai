"""Matched CPU benchmark for serial and causally verified Classiang decoding.

The benchmark always checks exact token equality before reporting timings.
It measures wall time only; it does not assume the verified decoder is faster.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

from prototype.classiang_native_language import (
    BOS_ID,
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
    encode_utf8_bytes,
    load_native_language_checkpoint,
)
from prototype.classiang_native_verified_parallel import generate_verified_parallel_stream


DEFAULT_PROMPTS = (
    "天地有道，万物有序。所谓",
    "象数理与变化关系需要逐步检验。",
    "先验证预测，再提交可信结果。",
)


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def run_benchmark(
    *,
    seeds: tuple[int, ...] = (17, 29),
    repeats: int = 3,
    warmup: int = 1,
    max_new_tokens: int = 32,
    block_sizes: tuple[int, ...] = (2, 4),
    d_model: int = 16,
    n_layers: int = 1,
    slots: int = 4,
    max_seq_len: int = 64,
    horizon: int = 4,
    threads: int = 1,
    checkpoint: str | Path | None = None,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
) -> dict:
    """Run paired greedy comparisons on fixed prompts and initialized weights."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if not prompts or any(not isinstance(prompt, str) or not prompt for prompt in prompts):
        raise ValueError("prompts must be non-empty strings")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")

    checkpoint_model = None
    if checkpoint is None:
        config = NativeLanguageConfig(
            d_model=d_model,
            n_layers=n_layers,
            num_classiang_slots=slots,
            max_seq_len=max_seq_len,
            dropout=0.0,
            parallel_prediction_horizon=horizon,
        )
    else:
        checkpoint_model = load_native_language_checkpoint(checkpoint, map_location="cpu")
        config = checkpoint_model.config

    max_block_size = min(
        config.parallel_prediction_horizon, config.max_seq_len,
    )
    if (
        not block_sizes
        or len(set(block_sizes)) != len(block_sizes)
        or any(isinstance(size, bool) or not isinstance(size, int)
               or not 1 <= size <= max_block_size for size in block_sizes)
    ):
        raise ValueError(f"block_sizes must be unique integers in [1, {max_block_size}]")
    serial_times: list[float] = []
    serial_token_counts: list[int] = []
    verified = {
        size: {"times": [], "token_counts": [], "metrics": []}
        for size in block_sizes
    }

    prior_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        for seed in seeds:
            if checkpoint_model is None:
                torch.manual_seed(seed)
                model = NativeClassiangLanguageModel(config)
            else:
                model = checkpoint_model
            model.eval()
            for prompt in prompts:
                prompt_ids = torch.tensor(
                    [[BOS_ID, *encode_utf8_bytes(prompt, add_special_tokens=False)]],
                    dtype=torch.long,
                )
                reference, _ = model.generate_stream(
                    prompt_ids, max_new_tokens=max_new_tokens, do_sample=False,
                )

                for _ in range(warmup):
                    warm_serial, _ = model.generate_stream(
                        prompt_ids, max_new_tokens=max_new_tokens, do_sample=False,
                    )
                    if not torch.equal(warm_serial, reference):
                        raise AssertionError("serial warm-up output changed under greedy decoding")
                    for size in block_sizes:
                        warm_verified, _, _ = generate_verified_parallel_stream(
                            model, prompt_ids, max_new_tokens=max_new_tokens, block_size=size,
                        )
                        if not torch.equal(warm_verified, reference):
                            raise AssertionError(
                                f"verified decoder output differs from serial greedy (block_size={size})"
                            )

                for _ in range(repeats):
                    start = time.perf_counter()
                    generated, _ = model.generate_stream(
                        prompt_ids, max_new_tokens=max_new_tokens, do_sample=False,
                    )
                    elapsed = time.perf_counter() - start
                    if not torch.equal(generated, reference):
                        raise AssertionError("serial greedy output is not deterministic")
                    serial_times.append(elapsed)
                    serial_token_counts.append(int(generated.shape[1]))

                for size in block_sizes:
                    for _ in range(repeats):
                        start = time.perf_counter()
                        generated, _state, metrics = generate_verified_parallel_stream(
                            model, prompt_ids, max_new_tokens=max_new_tokens, block_size=size,
                        )
                        elapsed = time.perf_counter() - start
                        if not torch.equal(generated, reference):
                            raise AssertionError(
                                f"verified output differs from serial greedy (block_size={size})"
                            )
                        verified[size]["times"].append(elapsed)
                        verified[size]["token_counts"].append(int(generated.shape[1]))
                        verified[size]["metrics"].append(metrics.to_dict())
    finally:
        torch.set_num_threads(prior_threads)

    serial_median = statistics.median(serial_times)
    serial_total = sum(serial_times)
    serial_tokens = sum(serial_token_counts)
    serial_summary = {
        "trial_count": len(serial_times),
        "median_latency_seconds": serial_median,
        "p95_latency_seconds": _percentile(serial_times, 0.95),
        "total_generated_tokens": serial_tokens,
        "tokens_per_second": serial_tokens / serial_total if serial_total else 0.0,
    }
    verified_summary = {}
    for size, result in verified.items():
        median = statistics.median(result["times"])
        total_time = sum(result["times"])
        total_tokens = sum(result["token_counts"])
        metric_rows = result["metrics"]
        verified_summary[str(size)] = {
            "block_size": size,
            "trial_count": len(result["times"]),
            "median_latency_seconds": median,
            "p95_latency_seconds": _percentile(result["times"], 0.95),
            "total_generated_tokens": total_tokens,
            "tokens_per_second": total_tokens / total_time if total_time else 0.0,
            "speedup_vs_serial_median": serial_median / median if median else 0.0,
            "mean_draft_acceptance_rate": statistics.mean(
                row["draft_acceptance_rate"] for row in metric_rows
            ),
            "mean_prefill_passes": statistics.mean(
                row["prefill_passes"] for row in metric_rows
            ),
            "mean_verification_passes": statistics.mean(
                row["verification_passes"] for row in metric_rows
            ),
            "mean_commit_passes": statistics.mean(
                row["commit_passes"] for row in metric_rows
            ),
            "mean_correction_tokens": statistics.mean(
                row["correction_tokens"] for row in metric_rows
            ),
        }

    return {
        "format": "zhouyi-ai.native-classiang-verified-parallel-benchmark",
        "schema_version": 1,
        "device": "cpu",
        "model": {
            "d_model": config.d_model,
            "layers": config.n_layers,
            "slots": config.num_classiang_slots,
            "max_seq_len": config.max_seq_len,
            "parallel_prediction_horizon": config.parallel_prediction_horizon,
            "parameter_count": (
                checkpoint_model.parameter_count()
                if checkpoint_model is not None
                else NativeClassiangLanguageModel(config).parameter_count()
            ),
            "weight_source": "trained_checkpoint" if checkpoint_model is not None else "random_initialization",
            "checkpoint_path": str(checkpoint) if checkpoint is not None else None,
            "checkpoint_sha256": (
                hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
                if checkpoint is not None else None
            ),
        },
        "protocol": {
            "seeds": list(seeds),
            "seed_semantics": (
                "repeat labels for one fixed checkpoint; weights are not reinitialized"
                if checkpoint_model is not None
                else "independent random model initialization seeds"
            ),
            "prompts": list(prompts),
            "repeats": repeats,
            "warmup": warmup,
            "max_new_tokens": max_new_tokens,
            "torch_threads": threads,
            "greedy_output_equivalence_required": True,
        },
        "serial": serial_summary,
        "verified_parallel": verified_summary,
        "claim_boundary": (
            "All measured verified outputs were required to exactly match serial greedy output. "
            "Wall-clock measurements are hardware/runtime-specific; a small pilot is not a "
            "general speedup claim. Promote only after repeated measurements on target hardware."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/native-classiang-verified-parallel-benchmark.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkpoint", default=None, help="trained native language checkpoint; if set, benchmark this fixed model instead of random initialization")
    args = parser.parse_args(argv)

    report = run_benchmark(
        seeds=tuple(args.seeds),
        repeats=args.repeats,
        warmup=args.warmup,
        max_new_tokens=args.max_new_tokens,
        block_sizes=tuple(args.block_sizes),
        d_model=args.dimension,
        n_layers=args.layers,
        slots=args.slots,
        max_seq_len=args.max_seq_len,
        horizon=args.horizon,
        threads=args.threads,
        checkpoint=args.checkpoint,
    )
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
