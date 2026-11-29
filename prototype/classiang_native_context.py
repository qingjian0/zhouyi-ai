"""Typed context adapters for the native Classiang learner.

These adapters reuse the project's existing YiXiang and dynamic-analogy
representations. They only serialize explicit state facts into stable context
tokens; they do not infer semantics, authenticate evidence, or create Gold
annotations. Tokens must enter training only through independently admitted
M19/M1/M2 examples.
"""
from __future__ import annotations

from collections import Counter

from prototype.dynamic_analogy import StateTransition, TransitionSystem
from prototype.yixiang_context_revision_m22 import (
    ContextRevision,
    RevisionAssessment,
    assess_context_revision,
)
from prototype.yixiang_encoding import (
    HexagramState,
    HexagramTransition,
    encode_hexagram,
    transition_hexagram,
)


def yixiang_state_context(state: HexagramState) -> tuple[str, ...]:
    """Encode a validated six-line state as trainable, convention-stable tokens."""
    if not isinstance(state, HexagramState):
        raise TypeError("state must be a HexagramState")
    canonical = encode_hexagram(state.lines_bottom_to_top)
    if state != canonical:
        raise ValueError("hexagram state fields do not match the canonical encoding")
    tokens = [
        f"yixiang:v1:binary_id:{state.binary_id}",
        f"yixiang:v1:lower_trigram:{state.lower_trigram}",
        f"yixiang:v1:upper_trigram:{state.upper_trigram}",
    ]
    tokens.extend(
        f"yixiang:v1:line:{index}:{'yang' if value else 'yin'}"
        for index, value in enumerate(state.lines_bottom_to_top)
    )
    return tuple(sorted(tokens))


def yixiang_transition_context(transition: HexagramTransition) -> tuple[str, ...]:
    """Encode before/after states and exact moving-line positions."""
    if not isinstance(transition, HexagramTransition):
        raise TypeError("transition must be a HexagramTransition")
    canonical = transition_hexagram(
        transition.before.lines_bottom_to_top,
        transition.changing_indices_bottom_to_top,
    )
    if transition != canonical:
        raise ValueError("hexagram transition is not a canonical line-change result")
    before = yixiang_state_context(transition.before)
    after = yixiang_state_context(transition.after)
    tokens = {
        token.replace("yixiang:v1:", "yixiang:v1:before:", 1)
        for token in before
    }
    tokens.update(
        token.replace("yixiang:v1:", "yixiang:v1:after:", 1)
        for token in after
    )
    tokens.add("yixiang:v1:transition")
    tokens.add(f"yixiang:v1:changed_count:{len(transition.changing_indices_bottom_to_top)}")
    tokens.add(
        "yixiang:v1:xor_mask:"
        + str(transition.before.binary_id ^ transition.after.binary_id)
    )
    tokens.update(
        f"yixiang:v1:moving_line:{index}"
        for index in transition.changing_indices_bottom_to_top
    )
    return tuple(sorted(tokens))


def dynamic_transition_context(
    system: TransitionSystem, transition: StateTransition,
) -> tuple[str, ...]:
    """Encode explicit state deltas without treating entity IDs as semantics."""
    if not isinstance(system, TransitionSystem):
        raise TypeError("system must be a TransitionSystem")
    system.validate()
    if not isinstance(transition, StateTransition) or transition not in system.transitions:
        raise ValueError("transition must belong to the validated transition system")
    snapshots = {snapshot.state_id: snapshot for snapshot in system.snapshots}
    source = snapshots[transition.source_state]
    target = snapshots[transition.target_state]

    source_relations = Counter(item.kind for item in source.relations)
    target_relations = Counter(item.kind for item in target.relations)
    source_context = {(item.dimension, item.value) for item in source.context}
    target_context = {(item.dimension, item.value) for item in target.context}

    tokens = {
        "dynamic:v1:transition",
        f"dynamic:v1:domain:{system.domain}",
        f"dynamic:v1:event:{transition.event_kind}",
        f"dynamic:v1:step_delta:{target.step - source.step}",
    }
    for kind, count in source_relations.items():
        tokens.add(f"dynamic:v1:source_relation:{kind}:count:{count}")
    for kind, count in target_relations.items():
        tokens.add(f"dynamic:v1:target_relation:{kind}:count:{count}")
    for kind, count in (target_relations - source_relations).items():
        tokens.add(f"dynamic:v1:added_relation:{kind}:count:{count}")
    for kind, count in (source_relations - target_relations).items():
        tokens.add(f"dynamic:v1:removed_relation:{kind}:count:{count}")
    for dimension, value in source_context:
        tokens.add(f"dynamic:v1:source_context:{dimension}:{value}")
    for dimension, value in target_context:
        tokens.add(f"dynamic:v1:target_context:{dimension}:{value}")
    for dimension, value in target_context - source_context:
        tokens.add(f"dynamic:v1:added_context:{dimension}:{value}")
    for dimension, value in source_context - target_context:
        tokens.add(f"dynamic:v1:removed_context:{dimension}:{value}")
    return tuple(sorted(tokens))

def context_revision_context(
    revision: ContextRevision,
    *,
    claim_id: str | None = None,
) -> tuple[str, ...]:
    """Encode an explicit M22 context revision for the native Classiang context.

    This adapter reuses M22's revision ledger and stale-claim assessment. It
    emits only declared state changes and review status; it does not infer
    semantic validity or turn an unreviewed revision into trusted evidence.
    Claim IDs are used only to select a per-claim status and are never emitted
    as model tokens, preventing identifier memorization.
    """
    if not isinstance(revision, ContextRevision):
        raise TypeError("revision must be a ContextRevision")
    if claim_id is not None and (not isinstance(claim_id, str) or not claim_id.strip()):
        raise ValueError("claim_id must be non-empty text when provided")

    assessment: RevisionAssessment = assess_context_revision(revision)
    before, after = revision.before, revision.after
    tokens = {
        "context:v1:revision",
        f"context:v1:kind:{revision.kind.value}",
        f"context:v1:status:{assessment.status.value}",
        f"context:v1:reviewed:{str(revision.reviewed).lower()}",
        f"context:v1:version_delta:{after.version - before.version}",
        f"context:v1:trigger_evidence_count:{len(revision.trigger_evidence_refs)}",
        f"context:v1:affected_claim_count:{len(revision.affected_claim_ids)}",
        f"context:v1:revalidated_claim_count:{len(revision.revalidated_claim_ids)}",
        f"context:v1:stale_claim_count:{len(assessment.stale_claim_ids)}",
        f"context:v1:semantic_validity_established:{str(assessment.semantic_validity_established).lower()}",
    }
    for axis, old_value, new_value in (
        ("domain", before.domain, after.domain),
        ("goal", before.goal, after.goal),
    ):
        tokens.add(f"context:v1:before:{axis}:{old_value}")
        tokens.add(f"context:v1:after:{axis}:{new_value}")
        if old_value != new_value:
            tokens.add(f"context:v1:changed_axis:{axis}")
    for label, values in (
        ("before_active_dimension", before.active_dimensions),
        ("after_active_dimension", after.active_dimensions),
        ("before_excluded_dimension", before.excluded_dimensions),
        ("after_excluded_dimension", after.excluded_dimensions),
        ("before_assumption", before.assumptions),
        ("after_assumption", after.assumptions),
        ("added_dimension", assessment.added_dimensions),
        ("retired_dimension", assessment.retired_dimensions),
        ("added_excluded_dimension", assessment.added_excluded_dimensions),
        ("retired_excluded_dimension", assessment.retired_excluded_dimensions),
        ("added_assumption", revision.added_assumptions),
        ("retired_assumption", revision.retired_assumptions),
        ("undeclared_change", assessment.undeclared_changes),
    ):
        tokens.update(f"context:v1:{label}:{value}" for value in values)

    if claim_id is not None:
        if claim_id in assessment.stale_claim_ids:
            state = "stale"
        elif claim_id in revision.revalidated_claim_ids:
            state = "revalidated"
        elif claim_id in revision.affected_claim_ids:
            state = "affected_pending"
        else:
            state = "unaffected"
        tokens.add(f"context:v1:claim_status:{state}")

    return tuple(sorted(tokens))

def validate_context_revision_pair_context(
    base_context: tuple[str, ...],
    intervened_context: tuple[str, ...],
    revision: ContextRevision,
    *,
    claim_id: str,
) -> tuple[str, ...]:
    """Require M22 revision tokens to appear only on the revised pair member."""
    if not isinstance(base_context, tuple) or not isinstance(intervened_context, tuple):
        raise ValueError("paired contexts must be tuples")
    tokens = context_revision_context(revision, claim_id=claim_id)
    if not set(tokens) <= set(intervened_context):
        raise ValueError("intervened context must include every M22 revision token")
    if set(tokens) & set(base_context):
        raise ValueError("base context must not contain tokens from the later M22 revision")
    return tokens

def validate_context_revision_evidence(
    revision: ContextRevision,
    admitted_evidence_ids: tuple[str, ...],
) -> tuple[str, ...]:
    """Require M22 trigger references to resolve inside the paired M1/M2 receipt set."""
    if not isinstance(revision, ContextRevision):
        raise TypeError("revision must be a ContextRevision")
    if not isinstance(admitted_evidence_ids, tuple) or any(
        not isinstance(item, str) or not item.strip()
        for item in admitted_evidence_ids
    ):
        raise ValueError("admitted_evidence_ids must be a tuple of non-empty strings")
    if len(set(admitted_evidence_ids)) != len(admitted_evidence_ids):
        raise ValueError("admitted_evidence_ids must be unique")
    missing = set(revision.trigger_evidence_refs) - set(admitted_evidence_ids)
    if missing:
        raise ValueError("M22 trigger evidence must be covered by the paired M1/M2 admission receipts")
    return tuple(sorted(set(revision.trigger_evidence_refs)))

