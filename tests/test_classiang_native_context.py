import unittest

from prototype.classiang_native_context import (
    dynamic_transition_context,
    context_revision_context,
    validate_context_revision_pair_context,
    validate_context_revision_evidence,
    yixiang_state_context,
    yixiang_transition_context,
)
from prototype.dynamic_analogy import (
    ContextAtom, RelationAtom, StateSnapshot, StateTransition, TransitionSystem,
)
from prototype.yixiang_encoding import encode_hexagram, transition_hexagram
from prototype.yixiang_context_revision_m22 import (
    ContextRevision, ContextSnapshot, RevisionKind,
)


class NativeClassiangContextTests(unittest.TestCase):
    def test_yixiang_state_context_preserves_bottom_to_top_convention(self):
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        tokens = yixiang_state_context(state)
        self.assertIn("yixiang:v1:line:0:yang", tokens)
        self.assertIn("yixiang:v1:line:1:yin", tokens)
        self.assertIn(f"yixiang:v1:binary_id:{state.binary_id}", tokens)
        self.assertEqual(tokens, tuple(sorted(set(tokens))))

    def test_yixiang_transition_context_preserves_exact_moving_lines(self):
        transition = transition_hexagram((1, 0, 1, 0, 1, 0), (0, 4))
        tokens = yixiang_transition_context(transition)
        self.assertIn("yixiang:v1:transition", tokens)
        self.assertIn(
            f"yixiang:v1:before:binary_id:{transition.before.binary_id}", tokens,
        )
        self.assertIn(
            f"yixiang:v1:after:binary_id:{transition.after.binary_id}", tokens,
        )
        self.assertIn("yixiang:v1:moving_line:0", tokens)
        self.assertIn("yixiang:v1:moving_line:4", tokens)
        self.assertIn("yixiang:v1:changed_count:2", tokens)
        self.assertIn(
            f"yixiang:v1:xor_mask:{transition.before.binary_id ^ transition.after.binary_id}",
            tokens,
        )

    def test_dynamic_transition_context_encodes_directional_deltas_not_entity_ids(self):
        system = TransitionSystem(
            domain="ecology",
            entities=("organism-a", "resource-b"),
            snapshots=(
                StateSnapshot(
                    "s0", 0,
                    (RelationAtom("organism-a", "resource-b", "seeks"),),
                    (ContextAtom("organism-a", "environment", "dry"),),
                ),
                StateSnapshot(
                    "s1", 2,
                    (RelationAtom("organism-a", "resource-b", "consumes"),),
                    (ContextAtom("organism-a", "environment", "wet"),),
                ),
            ),
            transitions=(StateTransition("s0", "s1", "rainfall"),),
        )
        tokens = dynamic_transition_context(system, system.transitions[0])
        self.assertIn("dynamic:v1:event:rainfall", tokens)
        self.assertIn("dynamic:v1:added_relation:consumes:count:1", tokens)
        self.assertIn("dynamic:v1:removed_relation:seeks:count:1", tokens)
        self.assertIn("dynamic:v1:added_context:environment:wet", tokens)
        self.assertIn("dynamic:v1:removed_context:environment:dry", tokens)
        self.assertIn("dynamic:v1:step_delta:2", tokens)
        self.assertFalse(any("organism-a" in token for token in tokens))

    def test_dynamic_transition_rejects_unregistered_or_invalid_transition(self):
        system = TransitionSystem(
            domain="test",
            entities=("a", "b"),
            snapshots=(
                StateSnapshot("s0", 0, (RelationAtom("a", "b", "x"),)),
                StateSnapshot("s1", 1, (RelationAtom("a", "b", "y"),)),
            ),
            transitions=(StateTransition("s0", "s1", "change"),),
        )
        with self.assertRaisesRegex(ValueError, "belong"):
            dynamic_transition_context(
                system, StateTransition("s1", "s0", "reverse"),
            )


    def _context_revision(self, **overrides):
        before = ContextSnapshot(
            "ctx-1", 4, "ecology", "identify", ("shape",),
            ("mechanism",), ("same_scale",),
        )
        after = ContextSnapshot(
            "ctx-1", 5, "ecology", "predict", ("shape", "function"),
            ("mechanism",), ("same_scale", "same_actor"),
        )
        values = dict(
            revision_id="rev-1", before=before, after=after,
            kind=RevisionKind.REVISE,
            trigger_evidence_refs=("evidence-private-123",),
            rationale="The task changed from identification to prediction.",
            affected_claim_ids=("claim-private-456", "claim-2"),
            revalidated_claim_ids=("claim-2",),
            added_dimensions=("function",), retired_dimensions=(),
            added_excluded_dimensions=(), retired_excluded_dimensions=(),
            added_assumptions=("same_actor",), retired_assumptions=(),
            changed_axes=("goal",), reviewed=True,
        )
        values.update(overrides)
        return ContextRevision(**values)

    def test_context_revision_tokens_reuse_m22_and_expose_stale_claim_state(self):
        revision = self._context_revision()
        tokens = context_revision_context(revision, claim_id="claim-private-456")
        self.assertIn("context:v1:status:stale_claims", tokens)
        self.assertIn("context:v1:kind:revise", tokens)
        self.assertIn("context:v1:changed_axis:goal", tokens)
        self.assertIn("context:v1:added_dimension:function", tokens)
        self.assertIn("context:v1:added_assumption:same_actor", tokens)
        self.assertIn("context:v1:claim_status:stale", tokens)
        self.assertIn("context:v1:stale_claim_count:1", tokens)
        self.assertNotIn("claim-private-456", " ".join(tokens))
        self.assertNotIn("evidence-private-123", " ".join(tokens))
        self.assertEqual(tokens, tuple(sorted(set(tokens))))

    def test_context_revision_tokens_are_deterministic_and_claim_specific(self):
        revision = self._context_revision()
        stale = context_revision_context(revision, claim_id="claim-private-456")
        revalidated = context_revision_context(revision, claim_id="claim-2")
        unaffected = context_revision_context(revision, claim_id="claim-3")
        self.assertEqual(stale, context_revision_context(revision, claim_id="claim-private-456"))
        self.assertIn("context:v1:claim_status:stale", stale)
        self.assertIn("context:v1:claim_status:revalidated", revalidated)
        self.assertIn("context:v1:claim_status:unaffected", unaffected)
        self.assertNotEqual(stale, revalidated)

    def test_unreviewed_context_revision_is_explicit_not_silently_trusted(self):
        tokens = context_revision_context(
            self._context_revision(reviewed=False),
            claim_id="claim-private-456",
        )
        self.assertIn("context:v1:status:unreviewed", tokens)
        self.assertIn("context:v1:reviewed:false", tokens)
        self.assertIn("context:v1:claim_status:stale", tokens)
        self.assertIn("context:v1:semantic_validity_established:false", tokens)

    def test_invalid_m22_revision_is_rejected_by_native_adapter(self):
        with self.assertRaisesRegex(ValueError, "must be tuple"):
            context_revision_context(
                self._context_revision(trigger_evidence_refs=["not-a-tuple"])
            )

    def test_claim_selector_must_be_non_empty_text(self):
        with self.assertRaisesRegex(ValueError, "claim_id"):
            context_revision_context(self._context_revision(), claim_id=" ")


    def test_m22_revision_tokens_must_be_present_only_in_intervened_context(self):
        revision = self._context_revision()
        tokens = context_revision_context(revision, claim_id="claim-private-456")
        base = ("task:identify",)
        intervened = tuple(sorted(set(base) | set(tokens) | {"task:predict"}))
        self.assertEqual(
            validate_context_revision_pair_context(
                base, intervened, revision, claim_id="claim-private-456",
            ),
            tokens,
        )
        with self.assertRaisesRegex(ValueError, "must include every M22 revision token"):
            validate_context_revision_pair_context(
                base, ("task:predict",), revision, claim_id="claim-private-456",
            )
        with self.assertRaisesRegex(ValueError, "must not contain tokens"):
            validate_context_revision_pair_context(
                tuple(sorted(set(base) | set(tokens))),
                intervened, revision, claim_id="claim-private-456",
            )


    def test_m22_trigger_evidence_must_resolve_in_admission_receipts(self):
        revision = self._context_revision()
        self.assertEqual(
            validate_context_revision_evidence(
                revision, ("evidence-private-123", "other-admitted-evidence"),
            ),
            ("evidence-private-123",),
        )
        with self.assertRaisesRegex(ValueError, "covered by the paired M1/M2"):
            validate_context_revision_evidence(
                revision, ("other-admitted-evidence",),
            )

    def test_context_adapters_reject_forged_yixiang_values(self):
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        forged = type(state)(
            lines_bottom_to_top=state.lines_bottom_to_top,
            binary_id=state.binary_id + 1,
            lower_trigram=state.lower_trigram,
            upper_trigram=state.upper_trigram,
        )
        with self.assertRaisesRegex(ValueError, "canonical"):
            yixiang_state_context(forged)


if __name__ == "__main__":
    unittest.main()
