"""Shared latent bridge between ANC language states and native Classiang graphs.

The bridge is deliberately separate from the base LM checkpoint so existing
GRU/ANC checkpoints remain loadable. It provides a differentiable graph encoder
and a symmetric cross-modal alignment objective; it is not a perception model.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_language import (
    BYTE_OFFSET,
    NativeClassiangLanguageModel,
)


class _ByteRecordEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(259, width, padding_idx=0)
        self.norm = nn.LayerNorm(width)

    def forward(self, records: Sequence[str], *, device: torch.device) -> Tensor:
        if not records:
            raise ValueError("record batch must not be empty")
        encoded = [list(item.encode("utf-8")) for item in records]
        width = max(1, max(map(len, encoded)))
        ids = torch.zeros((len(encoded), width), dtype=torch.long, device=device)
        for row, values in enumerate(encoded):
            if values:
                ids[row, :len(values)] = torch.tensor(
                    [value + BYTE_OFFSET for value in values],
                    dtype=torch.long, device=device,
                )
        mask = ids.ne(0).unsqueeze(-1).to(self.embedding.weight.dtype)
        pooled = (self.embedding(ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.norm(pooled)


class ANCSharedLatentBridge(nn.Module):
    """Encode evidence-reviewed SymbolGraphs into the LM's shared latent width."""

    def __init__(self, width: int) -> None:
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width < 8:
            raise ValueError("width must be an integer >= 8")
        self.width = width
        self.records = _ByteRecordEncoder(width)
        self.participant_projection = nn.Linear(width, width, bias=False)
        self.role_projection = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.Tanh(),
            nn.Linear(width, width, bias=False),
        )
        self.graph_fusion = nn.Sequential(
            nn.Linear(width * 2, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
        )
        self.empty_relations = nn.Parameter(torch.zeros(width))

    @staticmethod
    def _symbol_record(symbol) -> str:
        attributes = ";".join(f"{key}={value}" for key, value in sorted(symbol.attributes))
        context = ";".join(sorted(symbol.context))
        return f"symbol|{symbol.domain}|{symbol.symbol_type}|{attributes}|{context}"

    @staticmethod
    def _relation_record(relation) -> str:
        # Encode role semantics, not sample-specific symbol IDs; participant vectors
        # below carry the grounded entity information without an ID shortcut.
        roles = ";".join(f"role:{role}" for role, _symbol in relation.roles)
        conditions = ";".join(sorted(relation.conditions))
        context = ";".join(sorted(relation.context))
        return f"relation|{relation.relation_type}|{roles}|{conditions}|{context}"

    def forward(self, graphs: Sequence[SymbolGraph]) -> Tensor:
        if not isinstance(graphs, (tuple, list)) or not graphs:
            raise ValueError("graphs must be a non-empty sequence of SymbolGraph")
        device = self.records.embedding.weight.device
        outputs = []
        for graph in graphs:
            if not isinstance(graph, SymbolGraph):
                raise TypeError("every graph must be a SymbolGraph")
            graph.validate(require_reviewed=True)
            if not graph.symbols:
                raise ValueError("each graph must contain at least one symbol")

            symbol_records = [self._symbol_record(row) for row in graph.symbols]
            symbol_vectors = self.records(symbol_records, device=device)
            symbol_by_id = {
                row.symbol_id: symbol_vectors[index]
                for index, row in enumerate(graph.symbols)
            }
            symbol_pool = symbol_vectors.mean(dim=0)

            if graph.relations:
                relation_records = [self._relation_record(row) for row in graph.relations]
                relation_vectors = self.records(relation_records, device=device)
                grounded_relations = []
                for index, relation in enumerate(graph.relations):
                    role_records = [f"role|{role}" for role, _symbol_id in relation.roles]
                    role_vectors = self.records(role_records, device=device)
                    role_grounded = [
                        self.role_projection(torch.cat((
                            role_vectors[role_index],
                            symbol_by_id[symbol_id],
                        ), dim=-1))
                        for role_index, (_role, symbol_id) in enumerate(relation.roles)
                    ]
                    participant_pool = torch.stack(role_grounded, dim=0).mean(dim=0)
                    grounded_relations.append(
                        relation_vectors[index]
                        + self.participant_projection(participant_pool)
                    )
                relation_pool = torch.stack(grounded_relations, dim=0).mean(dim=0)
            else:
                relation_pool = self.empty_relations

            outputs.append(self.graph_fusion(torch.cat((symbol_pool, relation_pool), dim=-1)))
        return torch.stack(outputs, dim=0)


def anc_joint_structure_loss(
    model: NativeClassiangLanguageModel,
    model_output: dict[str, Tensor],
    graphs: Sequence[SymbolGraph],
    bridge: ANCSharedLatentBridge,
    *,
    temperature: float = 0.07,
) -> Tensor:
    """Jointly align pooled causal text states and evidence-bound graph latents.

    Include bridge.parameters() in the caller's optimizer. The language model's
    structure_projection and the bridge are both differentiable in this loss.
    """
    pooled_text = model_output.get("pooled_text")
    if not isinstance(pooled_text, Tensor):
        raise ValueError("model_output must contain pooled_text")
    structure_vectors = bridge(graphs)
    if pooled_text.shape != structure_vectors.shape:
        raise ValueError("text and graph batches must have matching [batch, width] shapes")
    return model.structure_alignment_loss(
        pooled_text, structure_vectors, temperature=temperature,
    )
