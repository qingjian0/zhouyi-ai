"""Audit which native Classiang language parameters receive gradients from the current LM objective.

This is a connectivity diagnostic on a tiny deterministic synthetic batch. It does
not measure language quality, semantic competence, or model performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from prototype.classiang_native_language import (
    PAD_ID,
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
    causal_language_loss,
    encode_utf8_bytes,
    parallel_span_boundary_mask,
    parallel_span_loss,
)


def _collate(texts: tuple[str, ...], *, device: str = "cpu") -> torch.Tensor:
    if not texts or any(not isinstance(text, str) or not text for text in texts):
        raise ValueError("texts must be a non-empty tuple of non-empty strings")
    rows = [encode_utf8_bytes(text) for text in texts]
    width = max(len(row) for row in rows)
    batch = torch.full((len(rows), width), PAD_ID, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        batch[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return batch


def audit_parameter_gradients(
    *,
    seed: int = 17,
    dimension: int = 64,
    layers: int = 2,
    slots: int = 16,
    max_seq_len: int = 128,
    parallel_span_weight: float = 0.25,
) -> dict:
    """Run one LM-objective backward pass and report parameter gradient coverage."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not 0.0 <= parallel_span_weight or not torch.isfinite(
        torch.tensor(parallel_span_weight)
    ):
        raise ValueError("parallel_span_weight must be finite and non-negative")

    torch.manual_seed(seed)
    config = NativeLanguageConfig(
        d_model=dimension,
        n_layers=layers,
        num_classiang_slots=slots,
        max_seq_len=max_seq_len,
        parallel_prediction_horizon=4,
    )
    model = NativeClassiangLanguageModel(config)
    model.train()
    batch = _collate((
        "天地有道，万物有序。",
        "类象关系可以比较。",
        "变化需要观察条件。",
        "反例能够检验规则。",
    ))

    model.zero_grad(set_to_none=True)
    output = model(batch)
    next_byte_loss = causal_language_loss(output["logits"], batch)
    span_mask = parallel_span_boundary_mask(
        batch, model.config.parallel_prediction_horizon,
    )
    span_loss = parallel_span_loss(
        output["parallel_logits"], batch, target_mask=span_mask,
    )
    objective = next_byte_loss + parallel_span_weight * span_loss
    if not torch.isfinite(objective):
        raise FloatingPointError("gradient-audit objective is not finite")
    objective.backward()

    parameter_rows = []
    module_summary: dict[str, dict[str, int]] = {}
    for name, parameter in model.named_parameters():
        module = name.split(".", 1)[0]
        summary = module_summary.setdefault(
            module,
            {"parameter_count": 0, "with_grad": 0, "finite_grad": 0, "nonzero_grad": 0},
        )
        summary["parameter_count"] += parameter.numel()
        gradient = parameter.grad
        finite = gradient is not None and bool(torch.isfinite(gradient).all().item())
        nonzero = finite and bool(torch.count_nonzero(gradient).item() > 0)
        if gradient is not None:
            summary["with_grad"] += parameter.numel()
        if finite:
            summary["finite_grad"] += parameter.numel()
        if nonzero:
            summary["nonzero_grad"] += parameter.numel()
        parameter_rows.append({
            "name": name,
            "parameter_count": parameter.numel(),
            "gradient_present": gradient is not None,
            "gradient_finite": finite,
            "gradient_nonzero": nonzero,
        })

    unused = [row["name"] for row in parameter_rows if not row["gradient_present"]]
    nonfinite = [row["name"] for row in parameter_rows
                 if row["gradient_present"] and not row["gradient_finite"]]
    total_parameters = sum(row["parameter_count"] for row in parameter_rows)
    parameters_with_grad = sum(
        row["parameter_count"] for row in parameter_rows if row["gradient_present"]
    )
    parameters_with_nonzero_grad = sum(
        row["parameter_count"] for row in parameter_rows if row["gradient_nonzero"]
    )
    return {
        "format": "zhouyi-ai.native-language-parameter-gradient-audit",
        "schema_version": 1,
        "model_type": model.model_type,
        "architecture_label": model.architecture,
        "seed": seed,
        "config": {
            "dimension": dimension,
            "layers": layers,
            "slots": slots,
            "max_seq_len": max_seq_len,
            "parallel_span_weight": parallel_span_weight,
        },
        "objective": "next_byte_ce + parallel_span_weight * parallel_span_ce",
        "losses": {
            "next_byte_cross_entropy": float(next_byte_loss.detach().item()),
            "parallel_span_cross_entropy": float(span_loss.detach().item()),
            "total": float(objective.detach().item()),
        },
        "parameter_count": total_parameters,
        "parameters_with_gradient": parameters_with_grad,
        "parameters_with_nonzero_gradient": parameters_with_nonzero_grad,
        "unused_parameter_names": unused,
        "nonfinite_gradient_parameter_names": nonfinite,
        "module_summary": module_summary,
        "parameters": parameter_rows,
        "locked_test_loaded": False,
        "claim_boundary": (
            "One deterministic synthetic-batch gradient-connectivity audit only. "
            "A parameter receiving gradients does not prove useful learning; a parameter "
            "without gradients is disconnected from this objective. No language quality, "
            "semantic competence, or reasoning capability is measured."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    report = audit_parameter_gradients(seed=args.seed)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
