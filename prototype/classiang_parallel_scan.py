"""Causal diagonal state-space recurrence with an associative parallel prefix scan.

The recurrence remains exactly causal:
    h_t = decay_t * h_(t-1) + drive_t
but all sequence positions are evaluated with a logarithmic-depth affine scan.
This is an independent architecture prototype; it does not replace the GRU
used by existing native Classiang checkpoints.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def causal_affine_parallel_scan(
    decay: Tensor,
    drive: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate a batched diagonal affine recurrence in parallel over sequence.

    Args:
        decay: Per-position retention factors [batch, time, width], in [0, 1].
        drive: Per-position additive input [batch, time, width].
        initial_state: Optional incoming state [batch, width].

    Returns:
        All recurrent states [batch, time, width] and final state [batch, width].

    Uses associative composition of affine maps. Work is O(T log T D), with
    O(log T) sequential scan stages and no Python loop over token positions.
    """
    if not torch.is_tensor(decay) or not torch.is_tensor(drive):
        raise TypeError("decay and drive must be tensors")
    if decay.ndim != 3 or drive.ndim != 3:
        raise ValueError("decay and drive must have [batch, time, width] shape")
    if decay.shape != drive.shape:
        raise ValueError("decay and drive shapes must match")
    if any(size < 1 for size in decay.shape):
        raise ValueError("batch, time and width dimensions must be positive")
    if decay.device != drive.device:
        raise ValueError("decay and drive must be on the same device")
    if not torch.is_floating_point(decay) or not torch.is_floating_point(drive):
        raise TypeError("decay and drive must use floating point dtypes")
    if decay.dtype != drive.dtype:
        raise ValueError("decay and drive dtypes must match")
    if not bool(torch.isfinite(decay).all()) or not bool(torch.isfinite(drive).all()):
        raise ValueError("decay and drive must contain only finite values")
    if bool(torch.any(decay < 0)) or bool(torch.any(decay > 1)):
        raise ValueError("decay values must be in [0, 1]")

    batch, time, width = decay.shape
    if initial_state is None:
        initial_state = drive.new_zeros((batch, width))
    elif not torch.is_tensor(initial_state):
        raise TypeError("initial_state must be a tensor or None")
    elif tuple(initial_state.shape) != (batch, width):
        raise ValueError("initial_state must have [batch, width] shape")
    elif initial_state.device != drive.device:
        raise ValueError("initial_state must be on the same device as drive")
    elif initial_state.dtype != drive.dtype:
        raise ValueError("initial_state dtype must match drive dtype")
    elif not bool(torch.isfinite(initial_state).all()):
        raise ValueError("initial_state must contain only finite values")

    # Accumulating products in fp32 avoids premature precision loss for
    # half-precision model weights and activations.
    compute_dtype = (
        torch.float32
        if drive.dtype in (torch.float16, torch.bfloat16)
        else drive.dtype
    )
    a = decay.to(dtype=compute_dtype)
    b = drive.to(dtype=compute_dtype)
    h0 = initial_state.to(dtype=compute_dtype)

    offset = 1
    while offset < time:
        # Each pair (a, b) represents h_out = a * h_in + b for a contiguous
        # segment ending at the current position. Compose the current segment
        # with the equally-sized segment immediately before it.
        previous_a = torch.cat(
            (torch.ones_like(a[:, :offset, :]), a[:, :-offset, :]),
            dim=1,
        )
        previous_b = torch.cat(
            (torch.zeros_like(b[:, :offset, :]), b[:, :-offset, :]),
            dim=1,
        )
        old_a = a
        b = b + old_a * previous_b
        a = old_a * previous_a
        offset <<= 1

    states = a * h0.unsqueeze(1) + b
    states = states.to(dtype=drive.dtype)
    final_state = states[:, -1, :]
    return states, final_state


class CausalParallelScanMixer(nn.Module):
    """Input-selective diagonal recurrence with parallel causal sequence scan.

    It is GRU-state-compatible: the incoming and outgoing states have shape
    [1, batch, width]. The module can therefore be inserted into a prototype
    Classiang block without changing the outer stream-state representation.
    """

    def __init__(
        self,
        d_model: int,
        *,
        decay_min: float = 0.90,
        decay_max: float = 0.999,
    ) -> None:
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 1:
            raise ValueError("d_model must be a positive integer")
        if (
            isinstance(decay_min, bool)
            or isinstance(decay_max, bool)
            or not isinstance(decay_min, (int, float))
            or not isinstance(decay_max, (int, float))
            or not math.isfinite(decay_min)
            or not math.isfinite(decay_max)
            or not 0.0 < decay_min < decay_max < 1.0
        ):
            raise ValueError("decay bounds must satisfy 0 < decay_min < decay_max < 1")

        self.d_model = d_model
        self.decay_min = float(decay_min)
        self.decay_max = float(decay_max)
        self.candidate_projection = nn.Linear(d_model, d_model)
        self.gate_projection = nn.Linear(d_model, d_model)
        self.decay_projection = nn.Linear(d_model, d_model)
        self.output_projection = nn.Linear(d_model, d_model)
        # Start with a long but finite memory horizon.
        initial_ratio = (0.97 - self.decay_min) / (self.decay_max - self.decay_min)
        initial_logit = math.log(initial_ratio / (1.0 - initial_ratio))
        nn.init.zeros_(self.decay_projection.weight)
        nn.init.constant_(self.decay_projection.bias, initial_logit)

    def forward(
        self,
        inputs: Tensor,
        state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if not torch.is_tensor(inputs) or inputs.ndim != 3:
            raise ValueError("inputs must have [batch, time, width] shape")
        if inputs.shape[-1] != self.d_model:
            raise ValueError("input width does not match d_model")
        if inputs.shape[0] < 1 or inputs.shape[1] < 1:
            raise ValueError("batch and time dimensions must be positive")
        if not torch.is_floating_point(inputs):
            raise TypeError("inputs must use a floating point dtype")

        batch = inputs.shape[0]
        if state is None:
            initial = inputs.new_zeros((batch, self.d_model))
        else:
            if not torch.is_tensor(state):
                raise TypeError("state must be a tensor or None")
            if tuple(state.shape) == (1, batch, self.d_model):
                initial = state[0]
            elif tuple(state.shape) == (batch, self.d_model):
                initial = state
            else:
                raise ValueError("state must have [1, batch, d_model] or [batch, d_model] shape")
            if state.device != inputs.device or state.dtype != inputs.dtype:
                raise ValueError("state device and dtype must match inputs")
            if not bool(torch.isfinite(state).all()):
                raise ValueError("state must contain only finite values")

        candidate = torch.tanh(self.candidate_projection(inputs))
        gate = torch.sigmoid(self.gate_projection(inputs))
        decay = self.decay_min + (
            self.decay_max - self.decay_min
        ) * torch.sigmoid(self.decay_projection(inputs))
        drive = (1.0 - decay) * gate * candidate
        hidden, final_state = causal_affine_parallel_scan(decay, drive, initial)
        outputs = self.output_projection(hidden)
        return outputs, final_state.unsqueeze(0)


def sequential_affine_reference(
    decay: Tensor,
    drive: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Slow token-loop reference used only for correctness comparisons."""
    if decay.ndim != 3 or drive.shape != decay.shape:
        raise ValueError("decay and drive must have matching [batch, time, width] shapes")
    batch, time, width = decay.shape
    state = (
        drive.new_zeros((batch, width))
        if initial_state is None
        else initial_state
    )
    states = []
    for position in range(time):
        state = decay[:, position, :] * state + drive[:, position, :]
        states.append(state)
    result = torch.stack(states, dim=1)
    return result, state
