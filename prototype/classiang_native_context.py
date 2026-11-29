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
