"""Packed sparse-supervision primitives for the native language frontier.

Unlike repeated-prefix sparse training, this module runs one causal sequence
per source window and applies loss only at selected target positions. It is a
research control: optimizer-update geometry differs from the historical arms.
"""
from __future__ import annotations

from collections import Counter
import torch

from prototype.classiang_native_language import PAD_ID
from prototype.classiang_unicode_prefix_next_token import _weighted_target_cross_entropy


def collate_packed_sparse_windows(rows, exposures, *, max_seq_len: int):
    """Pack selected full-window rows and mark exactly the exposed targets."""
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 1:
        raise ValueError("max_seq_len must be a positive integer")
    rows = [(list(map(int, x)), list(map(int, y))) for x, y in rows]
    exposures = list(exposures)
    if not rows:
        raise ValueError("cannot collate empty packed sparse rows")
    if not exposures:
        raise ValueError("exposures must not be empty")
    pending = Counter((tuple(map(int, prefix)), int(target)) for prefix, target in exposures)
    max_width = max(len(x) for x, _ in rows)
    if max_width < 1 or max_width > max_seq_len:
        raise ValueError("packed sequence width outside max_seq_len")
    if any(len(x) != len(y) for x, y in rows):
        raise ValueError("input and target lengths must match")

    inputs = torch.full((len(rows), max_width), PAD_ID, dtype=torch.long)
    targets = torch.full((len(rows), max_width), PAD_ID, dtype=torch.long)
    selected = torch.zeros((len(rows), max_width), dtype=torch.bool)
    for row_id, (tokens, labels) in enumerate(rows):
        if not tokens:
            raise ValueError("source window cannot be empty")
        inputs[row_id, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        targets[row_id, :len(labels)] = torch.tensor(labels, dtype=torch.long)
        for pos, target in enumerate(labels):
            key = (tuple(tokens[:pos + 1]), target)
            if pending[key] > 0:
                selected[row_id, pos] = True
                pending[key] -= 1
                if pending[key] == 0:
                    del pending[key]
    if pending:
        raise ValueError(f"{sum(pending.values())} exposures did not map to packed rows")
    if int(selected.sum().item()) != len(exposures):
        raise ValueError("exposure multiplicity does not match selected target positions")
    return inputs, targets, selected


def packed_sparse_loss(logits_by_depth, targets, selected_mask, *, unk_target_weight: float = 0.25):
    """Average the existing objective over selected positions only."""
    if not 0.0 <= unk_target_weight <= 1.0:
        raise ValueError("unk_target_weight must be in [0, 1]")
    if targets.shape != selected_mask.shape or selected_mask.dtype != torch.bool:
        raise ValueError("selected_mask must be boolean and match targets")
    if not bool(selected_mask.any()):
        raise ValueError("selected_mask must contain at least one target")
    logits_by_depth = tuple(logits_by_depth)
    if not logits_by_depth:
        raise ValueError("at least one depth of logits is required")
    losses = []
    for logits in logits_by_depth:
        if logits.shape[:2] != targets.shape:
            raise ValueError("logit sequence dimensions must match targets")
        chosen_logits = logits[selected_mask].float()
        chosen_targets = targets[selected_mask]
        losses.append(_weighted_target_cross_entropy(
            chosen_logits, chosen_targets, unk_target_weight=unk_target_weight,
        ))
    return torch.stack(losses).mean()
