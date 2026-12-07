"""Mechanism-level collision and overwrite stress test for Classiang memories.

This benchmark bypasses learned projections and training: all candidates receive
identical non-negative keys, values, write order and queries. It measures
pre-overwrite retrieval error, overwritten-target error and collateral drift.
Scalar-beta controls are mean-gate matched to the channel-wise GDN-2 profiles.
It is diagnostic, not a language-model capability test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import torch
from torch import Tensor

from prototype.classiang_content_addressable_memory import causal_content_addressed_scan
from prototype.classiang_delta_rule_memory import causal_delta_rule_scan
from prototype.classiang_integral_delta_memory import causal_integral_delta_scan
from prototype.classiang_gdn2_memory import causal_gdn2_scan, causal_integral_gdn2_scan


MATCHED_CHANNEL_BETA = 0.75


def make_keys(count: int, cosine: float, *, dtype: torch.dtype = torch.float64) -> Tensor:
    if count < 2 or not 0.0 <= cosine < 1.0:
        raise ValueError("count must be >=2 and cosine must be in [0,1)")
    common = torch.full((count, 1), cosine ** 0.5, dtype=dtype)
    basis = torch.eye(count, dtype=dtype) * (1.0 - cosine) ** 0.5
    keys = torch.cat((common, basis), dim=1)
    norms = keys.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return keys / norms


def _run_all(
    keys: Tensor,
    values: Tensor,
    replacement: Tensor,
    *,
    integration: float,
    read_fast: float,
    channel_gate_strength: float,
) -> dict[str, Tensor]:
    count, key_dim = keys.shape
    value_dim = values.shape[-1]
    query = torch.cat(
        (keys.new_zeros((count, key_dim)), keys, keys.new_zeros((1, key_dim)), keys),
        dim=0,
    )
    key = torch.cat(
        (keys, keys.new_zeros((count, key_dim)), keys[:1], keys.new_zeros((count, key_dim))),
        dim=0,
    )
    value = torch.cat(
        (
            values,
            values.new_zeros((count, value_dim)),
            replacement.unsqueeze(0),
            values.new_zeros((count, value_dim)),
        ),
        dim=0,
    )
    time = query.shape[0]
    decay = torch.ones((1, time, 1), dtype=keys.dtype)
    write_gate = torch.ones_like(decay)
    matched_write_gate = torch.full_like(decay, MATCHED_CHANNEL_BETA)
    write_mask = torch.zeros((1, time), dtype=torch.bool)
    write_mask[:, :count] = True
    write_mask[:, 2 * count] = True
    q = query.view(1, time, 1, key_dim)
    k = key.view(1, time, 1, key_dim)
    v = value.view(1, time, 1, value_dim)

    additive, _ = causal_content_addressed_scan(q, k, v, decay, write_gate, write_mask=write_mask)
    delta, _ = causal_delta_rule_scan(q, k, v, decay, write_gate, write_mask=write_mask)
    delta_matched, _ = causal_delta_rule_scan(
        q, k, v, decay, matched_write_gate, write_mask=write_mask,
    )
    dual_fast, _ = causal_delta_rule_scan(q, k, v, decay, write_gate, write_mask=write_mask)
    dual_slow, _ = causal_content_addressed_scan(q, k, v, decay, write_gate, write_mask=write_mask)

    channel_decay = torch.ones((1, time, 1, key_dim), dtype=keys.dtype)
    erase_base = torch.linspace(0.5, 1.0, key_dim, dtype=keys.dtype)
    write_base = torch.linspace(0.5, 1.0, value_dim, dtype=keys.dtype)
    # Every profile has the same mean (beta=0.75); strength changes only the
    # per-channel dispersion, not the aggregate erase/write scale.
    erase_profile = MATCHED_CHANNEL_BETA + channel_gate_strength * (
        erase_base - MATCHED_CHANNEL_BETA
    )
    write_profile = MATCHED_CHANNEL_BETA + channel_gate_strength * (
        write_base - MATCHED_CHANNEL_BETA
    )
    erase_gate = erase_profile.view(1, 1, 1, key_dim).expand(1, time, 1, key_dim)
    value_write_gate = write_profile.view(1, 1, 1, value_dim).expand(1, time, 1, value_dim)

    gdn2, _ = causal_gdn2_scan(
        q, k, v, channel_decay, erase_gate, value_write_gate,
        write_mask=write_mask,
    )
    integral_gdn2, _ = causal_integral_gdn2_scan(
        q, k, v, channel_decay, erase_gate, value_write_gate,
        torch.full_like(channel_decay, integration),
        torch.full_like(channel_decay, read_fast),
        write_mask=write_mask,
    )
    integral, _ = causal_integral_delta_scan(
        q, k, v, decay, write_gate,
        torch.full((1, time, 1, key_dim), integration, dtype=keys.dtype),
        torch.full((1, time, 1, key_dim), read_fast, dtype=keys.dtype),
        write_mask=write_mask,
    )
    integral_matched, _ = causal_integral_delta_scan(
        q, k, v, decay, matched_write_gate,
        torch.full((1, time, 1, key_dim), integration, dtype=keys.dtype),
        torch.full((1, time, 1, key_dim), read_fast, dtype=keys.dtype),
        write_mask=write_mask,
    )
    return {
        "additive": additive[0, :, 0],
        "delta": delta[0, :, 0],
        "delta_beta_0_75": delta_matched[0, :, 0],
        "dual_fixed_0_5": 0.5 * (dual_fast[0, :, 0] + dual_slow[0, :, 0]),
        "integral_delta": integral[0, :, 0],
        "integral_delta_beta_0_75": integral_matched[0, :, 0],
        "gdn2": gdn2[0, :, 0],
        "integral_gdn2": integral_gdn2[0, :, 0],
    }


def run_episode(
    count: int,
    cosine: float,
    seed: int,
    *,
    integration: float = 1.0 / 1024.0,
    read_fast: float = 1.0 - 1.0 / 1024.0,
    channel_gate_strength: float = 1.0,
) -> dict:
    generator = torch.Generator().manual_seed(seed)
    keys = make_keys(count, cosine)
    values = torch.rand((count, 8), generator=generator, dtype=torch.float64) * 2.0 - 1.0
    replacement = torch.rand((8,), generator=generator, dtype=torch.float64) * 2.0 - 1.0
    if not 0.0 <= channel_gate_strength <= 1.0:
        raise ValueError("channel_gate_strength must be in [0,1]")
    outputs = _run_all(
        keys, values, replacement, integration=integration, read_fast=read_fast,
        channel_gate_strength=channel_gate_strength,
    )
    rows = {}
    for name, output in outputs.items():
        before = output[count:2 * count]
        after = output[2 * count + 1:3 * count + 1]
        before_mse = (before - values).square().mean(dim=-1)
        target_mse = (after[0] - replacement).square().mean()
        collateral = (
            (after[1:] - before[1:]).square().mean(dim=-1).mean()
            if count > 1 else torch.tensor(0.0)
        )
        rows[name] = {
            "pre_overwrite_mse": float(before_mse.mean()),
            "post_overwrite_target_mse": float(target_mse),
            "collateral_drift_mse": float(collateral),
        }
    return rows


def run_gate_sweep(
    key_counts: tuple[int, ...],
    cosines: tuple[float, ...],
    seeds: tuple[int, ...],
    integration_values: tuple[float, ...],
    read_fast_values: tuple[float, ...],
    channel_gate_strengths: tuple[float, ...],
) -> dict:
    """Sweep Integral lambda/gamma and GDN-2 gate dispersion at fixed mean beta."""
    records = []
    selected_models = (
        "delta_beta_0_75",
        "gdn2",
        "integral_delta_beta_0_75",
        "integral_gdn2",
    )
    for count in key_counts:
        for cosine in cosines:
            for integration in integration_values:
                for read_fast in read_fast_values:
                    for channel_gate_strength in channel_gate_strengths:
                        for seed in seeds:
                            episode = run_episode(
                                count, cosine, seed,
                                integration=integration, read_fast=read_fast,
                                channel_gate_strength=channel_gate_strength,
                            )
                            for model in selected_models:
                                records.append({
                                    "key_count": count,
                                    "key_cosine": cosine,
                                    "integration_gate": integration,
                                    "fast_read_gate": read_fast,
                                    "channel_gate_strength": channel_gate_strength,
                                    "mean_scalar_beta": MATCHED_CHANNEL_BETA,
                                    "seed": seed,
                                    "model": model,
                                    **episode[model],
                                })
    summary = {}
    for count in key_counts:
        summary[str(count)] = {}
        for cosine in cosines:
            summary[str(count)][str(cosine)] = {}
            for integration in integration_values:
                summary[str(count)][str(cosine)][str(integration)] = {}
                for read_fast in read_fast_values:
                    summary[str(count)][str(cosine)][str(integration)][str(read_fast)] = {}
                    for channel_gate_strength in channel_gate_strengths:
                        summary[str(count)][str(cosine)][str(integration)][str(read_fast)][str(channel_gate_strength)] = {}
                        for model in selected_models:
                            rows = [
                                row for row in records
                                if row["key_count"] == count
                                and row["key_cosine"] == cosine
                                and row["integration_gate"] == integration
                                and row["fast_read_gate"] == read_fast
                                and row["channel_gate_strength"] == channel_gate_strength
                                and row["model"] == model
                            ]
                            summary[str(count)][str(cosine)][str(integration)][str(read_fast)][str(channel_gate_strength)][model] = {
                                metric: {
                                    "mean": statistics.mean(row[metric] for row in rows),
                                    "stdev": statistics.stdev(row[metric] for row in rows) if len(rows) > 1 else 0.0,
                                }
                                for metric in (
                                    "pre_overwrite_mse",
                                    "post_overwrite_target_mse",
                                    "collateral_drift_mse",
                                )
                            }
    return {
        "protocol": "fixed-vector sweep over Integral lambda/gamma and independent GDN-2 erase/write channel dispersion, with mean scalar beta fixed",
        "key_counts": list(key_counts),
        "pairwise_key_cosines": list(cosines),
        "integration_gate_values": list(integration_values),
        "fast_read_gate_values": list(read_fast_values),
        "channel_gate_strength_values": list(channel_gate_strengths),
        "mean_scalar_beta": MATCHED_CHANNEL_BETA,
        "channel_gate_profiles": {
            "erase_key": "linear 0.5..1.0, mean 0.75",
            "write_value": "linear 0.5..1.0, mean 0.75",
            "interpolation": "beta + strength*(profile-beta)",
        },
        "seeds": list(seeds),
        "summary": summary,
        "runs": records,
    }


def run_benchmark(
    key_counts: tuple[int, ...],
    cosines: tuple[float, ...],
    seeds: tuple[int, ...],
) -> dict:
    records = []
    for count in key_counts:
        for cosine in cosines:
            for seed in seeds:
                episode = run_episode(count, cosine, seed)
                for model, metrics in episode.items():
                    records.append({
                        "key_count": count, "key_cosine": cosine,
                        "seed": seed, "model": model, **metrics,
                    })
    grouped = {}
    model_names = (
        "additive", "delta", "delta_beta_0_75", "dual_fixed_0_5",
        "integral_delta", "integral_delta_beta_0_75", "gdn2", "integral_gdn2",
    )
    for count in key_counts:
        grouped[str(count)] = {}
        for cosine in cosines:
            grouped[str(count)][str(cosine)] = {}
            for model in model_names:
                rows = [
                    r for r in records
                    if r["key_count"] == count and r["key_cosine"] == cosine and r["model"] == model
                ]
                grouped[str(count)][str(cosine)][model] = {
                    metric: {
                        "mean": statistics.mean(r[metric] for r in rows),
                        "stdev": statistics.stdev(r[metric] for r in rows) if len(rows) > 1 else 0.0,
                    }
                    for metric in (
                        "pre_overwrite_mse",
                        "post_overwrite_target_mse",
                        "collateral_drift_mse",
                    )
                }
    return {
        "schema": "zhouyi-ai.classiang-memory-collision-stress-v2",
        "protocol": "identical fixed keys/values; one overwrite after initial writes; all keys queried before and after; scalar-beta controls mean-matched to channel-wise gates",
        "key_counts": list(key_counts),
        "pairwise_key_cosines": list(cosines),
        "seeds": list(seeds),
        "mean_scalar_beta": MATCHED_CHANNEL_BETA,
        "integral_gates": {"integration": 1.0 / 1024.0, "read_fast": 1.0 - 1.0 / 1024.0},
        "state_elements": {
            "additive": "K*V+K",
            "delta": "K*V",
            "delta_beta_0_75": "K*V",
            "dual_fixed_0_5": "2*K*V+K",
            "integral_delta": "2*K*V",
            "integral_delta_beta_0_75": "2*K*V",
            "gdn2": "K*V",
            "integral_gdn2": "2*K*V",
        },
        "gdn2_channel_gate_profile": {
            "erase_key": "linear 0.5..1.0; mean beta=0.75",
            "write_value": "linear 0.5..1.0; mean beta=0.75",
            "strength": 1.0,
        },
        "summary": grouped,
        "runs": records,
        "gate_sensitivity": run_gate_sweep(
            key_counts=(16, 32),
            cosines=(0.25, 0.5, 0.75),
            seeds=seeds,
            integration_values=(1.0 / 1024.0, 0.01, 0.05, 0.1, 0.25, 0.5),
            read_fast_values=(0.5, 0.8, 0.95, 1.0 - 1.0 / 1024.0),
            channel_gate_strengths=(0.0, 0.5, 1.0),
        ),
        "interpretation_limit": "Mechanism-level diagnostic only. Fixed gates and synthetic vectors; not trained memory, semantic retrieval, language-model quality, or a compute-matched result.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-counts", default="8,16,32,64")
    parser.add_argument("--cosines", default="0,0.1,0.25,0.5,0.75")
    parser.add_argument("--seeds", default="17,29,43,59,71")
    parser.add_argument("--output", type=Path, default=Path("artifacts/classiang-memory-collision/report.json"))
    args = parser.parse_args()
    key_counts = tuple(int(x) for x in args.key_counts.split(","))
    cosines = tuple(float(x) for x in args.cosines.split(","))
    seeds = tuple(int(x) for x in args.seeds.split(","))
    if not key_counts or any(x < 2 for x in key_counts) or not cosines or any(not 0 <= x < 1 for x in cosines) or not seeds:
        parser.error("invalid key counts, cosines or seeds")
    torch.set_num_threads(1)
    report = run_benchmark(key_counts, cosines, seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"report_path={args.output}")


if __name__ == "__main__":
    main()
