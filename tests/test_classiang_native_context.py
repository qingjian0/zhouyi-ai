import unittest

from prototype.classiang_native_context import (
    dynamic_transition_context,
    yixiang_state_context,
    yixiang_transition_context,
)
from prototype.dynamic_analogy import (
    ContextAtom, RelationAtom, StateSnapshot, StateTransition, TransitionSystem,
)
from prototype.yixiang_encoding import encode_hexagram, transition_hexagram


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
