"""Microbenchmark the associative CPG-EI recurrence scan against its loop reference."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from prototype.classiang_parallel_scan import (
    CausalParallelScanMixer,
    causal_affine_parallel_scan,
    sequential_affine_reference,
)


def _measure(function, *, warmup: int, repeats: int, synchronize: bool = False) -> list[float]:
    values = []
    with torch.inference_mode():
        for _ in range(warmup):
            function()
            if synchronize:
                torch.cuda.synchronize()
        for _ in range(repeats):
            start = time.perf_counter()
            function()
            if synchronize:
                torch.cuda.synchronize()
            values.append(time.perf_counter() - start)
    return values


def _summary(values: list[float], tokens: int) -> dict:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    median = statistics.median(values)
    return {
        "trials": len(values),
        "median_latency_seconds": median,
        "p95_latency_seconds": p95,
        "tokens_per_second": tokens / median if median > 0 else None,
    }


def run_benchmark(
    *,
    batch_sizes: tuple[int, ...] = (1, 8),
    sequence_lengths: tuple[int, ...] = (32, 128, 512),
    d_model: int = 64,
    warmup: int = 5,
    repeats: int = 20,
    threads: int = 1,
    device: str = "cpu",
) -> dict:
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 8:
        raise ValueError("d_model must be an integer >= 8")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if warmup < 0 or repeats < 3:
        raise ValueError("warmup must be non-negative and repeats at least 3")
    if not batch_sizes or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in batch_sizes):
        raise ValueError("batch_sizes must contain positive integers")
    if not sequence_lengths or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in sequence_lengths):
        raise ValueError("sequence_lengths must contain positive integers")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    old_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    target = torch.device(device)
    results = []
    try:
        for batch in batch_sizes:
            for length in sequence_lengths:
                torch.manual_seed(41)
                decay = 0.05 + 0.94 * torch.rand(batch, length, d_model, device=target)
                drive = torch.randn(batch, length, d_model, device=target)
                initial = torch.randn(batch, d_model, device=target)
                scan = lambda: causal_affine_parallel_scan(decay, drive, initial)
                loop = lambda: sequential_affine_reference(decay, drive, initial)
                mixer = CausalParallelScanMixer(d_model).to(target).eval()
                gru = torch.nn.GRU(d_model, d_model, batch_first=True).to(target).eval()
                inputs = torch.randn(batch, length, d_model, device=target)
                recurrent_state = torch.zeros(1, batch, d_model, device=target)
                mixer_forward = lambda: mixer(inputs, recurrent_state)
                gru_forward = lambda: gru(inputs, recurrent_state)

                parallel_times = _measure(scan, warmup=warmup, repeats=repeats, synchronize=device == "cuda")
                sequential_times = _measure(loop, warmup=warmup, repeats=repeats, synchronize=device == "cuda")
                mixer_times = _measure(mixer_forward, warmup=warmup, repeats=repeats, synchronize=device == "cuda")
                gru_times = _measure(gru_forward, warmup=warmup, repeats=repeats, synchronize=device == "cuda")
                parallel_summary = _summary(parallel_times, batch * length)
                sequential_summary = _summary(sequential_times, batch * length)
                mixer_summary = _summary(mixer_times, batch * length)
                gru_summary = _summary(gru_times, batch * length)
                with torch.inference_mode():
                    parallel_states, _ = scan()
                    sequential_states, _ = loop()
                max_abs_error = float((parallel_states - sequential_states).abs().max().item())
                results.append({
                    "batch_size": batch,
                    "sequence_length": length,
                    "d_model": d_model,
                    "parallel_prefix_scan": parallel_summary,
                    "sequential_recurrence": sequential_summary,
                    "scan_speedup": (
                        sequential_summary["median_latency_seconds"]
                        / parallel_summary["median_latency_seconds"]
                    ),
                    "parallel_scan_mixer": mixer_summary,
                    "gru_baseline": gru_summary,
                    "parallel_mixer_speedup_vs_gru": (
                        gru_summary["median_latency_seconds"]
                        / mixer_summary["median_latency_seconds"]
                    ),
                    "max_abs_output_error": max_abs_error,
                })
    finally:
        torch.set_num_threads(old_threads)

    mixer = CausalParallelScanMixer(d_model).to(target)
    gru = torch.nn.GRU(d_model, d_model, batch_first=True).to(target)
    return {
        "format": "zhouyi-ai.native-classiang-parallel-scan-benchmark",
        "schema_version": 1,
        "device": device,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "thread_count": threads,
        "mixer_parameter_count": sum(p.numel() for p in mixer.parameters()),
        "gru_parameter_count": sum(p.numel() for p in gru.parameters()),
        "results": results,
        "claim_boundary": (
            "This compares an associative affine scan with the exact sequential reference "
            "for the same recurrence. It does not compare language-model quality or prove "
            "that a full Classiang model is faster; projection and workspace costs are "
            "outside this recurrence microbenchmark."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--sequence-lengths", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    report = run_benchmark(
        batch_sizes=tuple(args.batch_sizes),
        sequence_lengths=tuple(args.sequence_lengths),
        d_model=args.dimension,
        warmup=args.warmup,
        repeats=args.repeats,
        threads=args.threads,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
