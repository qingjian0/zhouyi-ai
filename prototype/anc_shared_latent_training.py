"""Training primitives for jointly optimizing ANC language and graph latents.

This module intentionally consumes already-admitted, source-family-isolated
paired batches. It does not construct or certify corpus rights; callers must
use the M19/M2 admission pipeline before creating SymbolGraphs.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from prototype.anc_shared_latent import ANCSharedLatentBridge, anc_joint_structure_loss
from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_language import PAD_ID, causal_language_loss


def joint_training_step(
    model: nn.Module,
    bridge: ANCSharedLatentBridge,
    optimizer: torch.optim.Optimizer,
    input_ids: Tensor,
    graphs: Sequence[SymbolGraph],
    *,
    alignment_weight: float = 0.1,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Perform one LM + graph alignment update on an admitted paired batch."""
    if input_ids.ndim != 2 or input_ids.shape[0] < 2:
        raise ValueError("input_ids must be [batch,time] with batch >= 2")
    if len(graphs) != input_ids.shape[0]:
        raise ValueError("one reviewed graph is required for each text example")
    if not torch.isfinite(input_ids.float()).all():
        raise ValueError("input_ids contain non-finite values")
    if alignment_weight < 0 or not torch.isfinite(torch.tensor(alignment_weight)):
        raise ValueError("alignment_weight must be finite and non-negative")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")

    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    required_parameter_ids = {
        id(parameter)
        for parameter in list(model.parameters()) + list(bridge.parameters())
        if parameter.requires_grad
    }
    if not required_parameter_ids <= optimizer_parameter_ids:
        raise ValueError("optimizer must include every trainable language and bridge parameter")
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    bridge.to(device)
    model.train()
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(input_ids)
    lm_loss = causal_language_loss(output["logits"], input_ids)
    alignment_loss = anc_joint_structure_loss(model, output, graphs, bridge)
    total = lm_loss + alignment_weight * alignment_loss
    if not torch.isfinite(total):
        raise FloatingPointError("joint ANC objective is non-finite")
    total.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    optimizer.step()
    return {
        "total_loss": float(total.detach().item()),
        "causal_loss": float(lm_loss.detach().item()),
        "alignment_loss": float(alignment_loss.detach().item()),
        "gradient_norm": float(grad_norm.detach().item()),
        "target_bytes": float((input_ids[:, 1:] != PAD_ID).sum().item()),
    }


@torch.no_grad()
def evaluate_structure_retrieval(
    model: nn.Module,
    bridge: ANCSharedLatentBridge,
    text_batches: Sequence[Tensor],
    graph_batches: Sequence[Sequence[SymbolGraph]],
) -> dict[str, float]:
    """Measure paired retrieval Recall@1/5 on held-out batches."""
    if len(text_batches) != len(graph_batches) or not text_batches:
        raise ValueError("text and graph evaluation batches must be non-empty and aligned")
    was_training, bridge_training = model.training, bridge.training
    model.eval()
    bridge.eval()
    correct1 = correct5 = count = 0
    try:
        for tokens, graphs in zip(text_batches, graph_batches):
            if tokens.shape[0] < 2 or tokens.shape[0] != len(graphs):
                raise ValueError("each retrieval batch needs >=2 aligned text/graph pairs")
            tokens = tokens.to(next(model.parameters()).device)
            output = model(tokens)
            text = torch.nn.functional.normalize(
                model.structure_projection(output["pooled_text"]), dim=-1
            )
            structure = torch.nn.functional.normalize(bridge(graphs), dim=-1)
            scores = text @ structure.T
            labels = torch.arange(scores.shape[0], device=scores.device)
            ranking = scores.argsort(dim=-1, descending=True)
            correct1 += int((ranking[:, :1] == labels[:, None]).any(dim=1).sum().item())
            correct5 += int((ranking[:, :min(5, scores.shape[1])] == labels[:, None]).any(dim=1).sum().item())
            count += scores.shape[0]
    finally:
        model.train(was_training)
        bridge.train(bridge_training)
    return {"recall_at_1": correct1 / count, "recall_at_5": correct5 / count,
            "paired_examples": float(count)}
