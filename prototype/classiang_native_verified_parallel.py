"""Verified parallel draft decoding for the native Classiang byte language model.

The existing multi-offset heads draft a short block from one committed prefix.
This module verifies that draft against the causal language head before
committing it. It accepts only the longest correct prefix and corrects the
first rejected byte with the causal argmax, then restarts drafting from the
repaired state.

The first implementation is deterministic greedy decoding and batch-size 1.
Sampling and batched variable-length acceptance are intentionally excluded
until their probability and row-state contracts are separately validated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor

from prototype.classiang_native_language import (
    EOS_ID,
    PAD_ID,
    NativeClassiangLanguageModel,
    NativeLanguageStreamState,
    _advance_utf8_states,
    _effective_eos_finished_rows,
    _select_generation_tokens,
    _update_eos_finished_rows,
)


@dataclass(frozen=True)
class VerifiedParallelMetrics:
    """Auditable draft/verify counters; not a throughput claim."""

    block_count: int
    proposed_tokens: int
    verified_tokens: int
    accepted_draft_tokens: int
    correction_tokens: int
    committed_tokens: int
    prefill_passes: int
    verification_passes: int
    commit_passes: int

    @property
    def draft_acceptance_rate(self) -> float:
        return (
            self.accepted_draft_tokens / self.verified_tokens
            if self.verified_tokens else 0.0
        )

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "draft_acceptance_rate": self.draft_acceptance_rate,
            "claim_boundary": (
                "Deterministic speculative greedy decoding. Every committed "
                "token was verified against the causal head. This report "
                "does not claim lower latency; matched wall-clock and compute "
                "benchmarks are required."
            ),
        }


@torch.no_grad()
def generate_verified_parallel_stream(
    model: NativeClassiangLanguageModel,
    input_ids: Tensor,
    *,
    state: NativeLanguageStreamState | None = None,
    max_new_tokens: int = 64,
    block_size: int | None = None,
    eos_token_id: int = EOS_ID,
) -> tuple[Tensor, NativeLanguageStreamState, VerifiedParallelMetrics]:
    """Generate a serial-greedy-identical stream using parallel draft blocks.

    For each block, offset heads propose candidate bytes from the same
    committed state. The causal head then verifies each candidate conditioned
    on the preceding proposed bytes. If a mismatch occurs, only the correct
    prefix plus the causal replacement is committed. The discarded suffix is
    never allowed to contaminate recurrent state.

    The verifier computes the causal logits for the candidate block in one
    forward pass. Causal position-i logits are independent of future candidate
    positions, so they can verify all earlier proposals in that pass. When
    every proposal is accepted, the verification pass's final state is also
    the committed state, avoiding a second recurrent pass.
    """
    if not isinstance(model, NativeClassiangLanguageModel):
        raise TypeError("model must be NativeClassiangLanguageModel")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        raise ValueError("input_ids must be a Tensor with shape [batch, time]")
    if input_ids.shape[0] != 1:
        raise ValueError("verified parallel decoding v1 supports batch_size=1 only")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must use an integer token dtype")
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 0
    ):
        raise ValueError("max_new_tokens must be a non-negative integer")
    horizon = model.config.parallel_prediction_horizon
    max_block_size = min(horizon, model.config.max_seq_len)
    block_size = max_block_size if block_size is None else block_size
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or not 1 <= block_size <= max_block_size
    ):
        raise ValueError(
            f"block_size must be between 1 and min(parallel_prediction_horizon, max_seq_len)={max_block_size}"
        )
    if (
        isinstance(eos_token_id, bool)
        or not isinstance(eos_token_id, int)
        or not 0 <= eos_token_id < model.config.vocab_size
    ):
        raise ValueError("eos_token_id is outside the configured vocabulary")
    if torch.any(input_ids == PAD_ID):
        raise ValueError("generation input must not contain padding")
    if state is None and input_ids.shape[1] == 0:
        raise ValueError("an empty prompt requires a resumable stream state")
    if state is not None:
        state.validate_for(model)
        if state.batch_size != 1:
            raise ValueError("verified parallel decoding v1 supports batch_size=1 only")
        if state.next_token_logits.device != input_ids.device:
            raise ValueError("stream-state and input must be on the same device")
        if state.eos_finished and input_ids.shape[1] > 0:
            raise ValueError("cannot append input to an EOS-finished stream")

    was_training = model.training
    model.eval()
    try:
        current = state
        fresh_prompt = state is None
        prefill_passes = 0
        if input_ids.shape[1] > 0:
            current = model.prefill_stream(input_ids, state=current)
            prefill_passes = math.ceil(input_ids.shape[1] / model.config.max_seq_len)
        if current is None:
            raise ValueError("generation requires a prompt or a resumable stream state")
        if current.next_parallel_logits is None:
            raise ValueError(
                "stream state has no parallel proposal logits; prefill with this model version first"
            )
        if fresh_prompt:
            current = model._activate_utf8_for_fresh_prompt(
                current, input_ids, fresh_prompt=True,
            )
        if current.utf8_states is not None and eos_token_id != EOS_ID:
            raise ValueError("UTF-8 constrained generation requires the canonical EOS_ID")

        finished_rows = _effective_eos_finished_rows(current, current.batch_size)
        if current.eos_finished:
            return (
                input_ids.new_empty((1, 0)),
                current,
                VerifiedParallelMetrics(0, 0, 0, 0, 0, 0, prefill_passes, 0, 0),
            )

        remaining = max_new_tokens
        generated_segments: list[Tensor] = []
        blocks = proposed_total = verified_total = accepted_total = 0
        correction_total = committed_total = 0
        verification_passes = commit_passes = 0

        while remaining > 0:
            width = min(block_size, remaining)
            proposal_logits = current.next_parallel_logits[:, :width, :]
            proposal_utf8 = current.utf8_states
            proposals: list[Tensor] = []

            # Draft the block. If EOS is proposed, no later offsets are useful.
            for offset in range(width):
                token = _select_generation_tokens(
                    proposal_logits[:, offset, :],
                    temperature=1.0,
                    do_sample=False,
                    utf8_states=proposal_utf8,
                    remaining_steps_after=remaining - offset - 1,
                )
                proposals.append(token)
                if proposal_utf8 is not None:
                    proposal_utf8 = _advance_utf8_states(
                        proposal_utf8, token.unsqueeze(1),
                    )
                if int(token[0].item()) == eos_token_id:
                    break

            candidate = torch.stack(proposals, dim=1)
            candidate_width = candidate.shape[1]
            proposed_total += candidate_width
            blocks += 1

            accepted = 0
            mismatch = False
            correction: Tensor | None = None
            actual_utf8 = current.utf8_states
            verification_output: dict[str, Tensor] | None = None
            tentative_state: NativeLanguageStreamState | None = None

            for offset in range(candidate_width):
                if offset == 0:
                    causal_logits = current.next_token_logits
                else:
                    if verification_output is None:
                        # This is a speculative pass. Its recurrent state is
                        # committed only if every drafted token is accepted.
                        verification_output, tentative_state = model.forward_stream(
                            candidate, current,
                        )
                        verification_passes += 1
                    causal_logits = verification_output["logits"][:, offset - 1, :]

                expected = _select_generation_tokens(
                    causal_logits,
                    temperature=1.0,
                    do_sample=False,
                    utf8_states=actual_utf8,
                    remaining_steps_after=remaining - offset - 1,
                )
                verified_total += 1
                if not torch.equal(candidate[:, offset], expected):
                    mismatch = True
                    correction = expected
                    break

                accepted += 1
                if actual_utf8 is not None:
                    actual_utf8 = _advance_utf8_states(
                        actual_utf8, candidate[:, offset:offset + 1],
                    )
                if int(candidate[0, offset].item()) == eos_token_id:
                    break

            if mismatch:
                if correction is None:
                    raise RuntimeError("causal mismatch did not produce a correction token")
                prefix = candidate[:, :accepted]
                committed = torch.cat((prefix, correction.unsqueeze(1)), dim=1)
                _, current = model.forward_stream(committed, current)
                commit_passes += 1
                correction_total += 1
            else:
                committed = candidate[:, :accepted]
                if committed.shape[1] == 0:
                    raise RuntimeError("verified block did not commit any token")
                if tentative_state is not None and accepted == candidate_width:
                    # The causal verification pass already consumed the exact
                    # accepted block, so reuse its state and avoid replay.
                    current = tentative_state
                else:
                    # Single-token blocks require no speculative verification
                    # pass, so commit their sole accepted proposal here.
                    _, current = model.forward_stream(committed, current)
                    commit_passes += 1

            finished_rows = _update_eos_finished_rows(
                finished_rows, committed, eos_token_id,
            )
            current = type(current)(
                recurrent_states=current.recurrent_states,
                position_offset=current.position_offset,
                batch_size=current.batch_size,
                next_token_logits=current.next_token_logits,
                next_parallel_logits=current.next_parallel_logits,
                utf8_states=current.utf8_states,
                eos_finished=all(finished_rows),
                model_sha256=current.model_sha256,
                model_identity=current.model_identity,
                model_parameter_versions=current.model_parameter_versions,
                eos_finished_rows=finished_rows,
            )

            generated_segments.append(committed)
            accepted_total += accepted
            committed_total += committed.shape[1]
            remaining -= committed.shape[1]
            if current.eos_finished:
                break

        generated = (
            torch.cat(generated_segments, dim=1)
            if generated_segments
            else input_ids.new_empty((1, 0))
        )
        metrics = VerifiedParallelMetrics(
            block_count=blocks,
            proposed_tokens=proposed_total,
            verified_tokens=verified_total,
            accepted_draft_tokens=accepted_total,
            correction_tokens=correction_total,
            committed_tokens=committed_total,
            prefill_passes=prefill_passes,
            verification_passes=verification_passes,
            commit_passes=commit_passes,
        )
        return generated, current, metrics
    finally:
        model.train(was_training)
