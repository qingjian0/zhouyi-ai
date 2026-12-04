import hashlib
import json
import unittest

from dataclasses import replace

from prototype.cpg_interop import (
    ConsumerRole, EvidenceSplit, InferenceStatus, digest_json, evidence_visible_to,
    validate_reveal_binding,
)
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_native_parallel import MODEL_TYPE as PARALLEL_MODEL_TYPE, ParallelSparseHyperedgeModel
from prototype.classiang_native_interop import (
    bind_native_evidence_reveal,
    build_native_interop_exchange,
)


class FakeNativeModel:
    def __init__(
        self, *, predicted_class=1, abstain=False, evidence_ids=None,
        parameter_marker="weights-a",
    ):
        self.predicted_class = predicted_class
        self.abstain = abstain
        self.evidence_ids = evidence_ids
        self.parameter_marker = parameter_marker

    def to_dict(self):
        return {
            "model_type": "fake-native-model-v1",
            "parameter_marker": self.parameter_marker,
        }

    def predict_query(self, graph, query):
        if self.abstain:
            return {
                "decision": None,
                "decision_status": "abstained",
                "predicted_class": self.predicted_class,
                "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
                "abstention_reason": "LOW_CONFIDENCE",
                "ordered_relation_ids": list(query.ordered_relation_ids),
                "evidence_ids": list(self.evidence_ids or ("e1", "e2")),
            }
        return {
            "decision": self.predicted_class,
            "decision_status": "classified",
            "predicted_class": self.predicted_class,
            "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
            "abstention_reason": None,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "evidence_ids": list(self.evidence_ids or ("e1", "e2")),
        }


def _graph():
    evidence = (
        EvidenceRef("e1", "source-1", "family-1", "book#1", "public_domain", True),
        EvidenceRef("e2", "source-2", "family-2", "book#2", "public_domain", True),
    )
    symbols = (
        Symbol("s1", "natural", "object", (("kind", "source"),), ("e1",)),
        Symbol("s2", "natural", "object", (("kind", "target"),), ("e2",)),
        Symbol("s3", "natural", "object", (("kind", "shared"),), ("e1", "e2")),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "s3"), ("patient", "s1")), ("e1",)),
        Relation("r2", "transforms", (("source", "s3"), ("target", "s2")), ("e2",)),
    )
    graph = SymbolGraph(evidence, symbols, relations)
    graph.validate()
    return graph


def _exchange(model=None, query=None, **kwargs):
    values = {
        "query_id": "query-1",
        "scope": "worldline:classiang-test",
        "episode_id": "episode-1",
        "learner_track": "classiang-native",
        "split": EvidenceSplit.SUPPORT,
        "budget_used": {"relation_evaluations": 2, "token_lookups": 14},
    }
    values.update(kwargs)
    return build_native_interop_exchange(
        model or FakeNativeModel(),
        _graph(),
        query or NativeCompositionQuery(("r1", "r2"), ("winter",)),
        **values,
    )


class NativeCpgInteropTests(unittest.TestCase):
    def test_positive_prediction_maps_to_candidate_commit_and_identified_result(self):
        exchange = _exchange()
        self.assertEqual(exchange.candidate.candidate_ref, exchange.commit.candidate_ref)
        self.assertEqual(exchange.candidate.evidence_refs, ("e1", "e2"))
        self.assertTrue(exchange.commit.identifiable)
        self.assertEqual(exchange.inference.status, InferenceStatus.IDENTIFIED)
        self.assertEqual(exchange.inference.ranked_hypothesis_refs, (exchange.candidate.candidate_ref,))
        self.assertEqual(exchange.inference.budget_used, (
            ("relation_evaluations", 2), ("token_lookups", 14),
        ))
        self.assertEqual(exchange.commit.split, EvidenceSplit.SUPPORT)
        self.assertTrue(exchange.commit.model_version.startswith("fake-native-model-v1@sha256:"))
        self.assertEqual(
            exchange.commit.model_version.rsplit("@sha256:", 1)[1],
            hashlib.sha256(
                json.dumps(
                    FakeNativeModel().to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        )

    def test_parallel_hyperedge_model_uses_its_own_grammar_identity(self):
        graph = _graph()
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=4, seed=31)
        exchange = _exchange(model=model)
        self.assertEqual(exchange.candidate.grammar_version, PARALLEL_MODEL_TYPE)
        self.assertTrue(exchange.commit.model_version.startswith(PARALLEL_MODEL_TYPE + "@sha256:"))
        self.assertEqual(exchange.prediction["model_type"], PARALLEL_MODEL_TYPE)

    def test_reversed_order_creates_a_different_immutable_candidate_identity(self):
        forward = _exchange()
        reverse = _exchange(query=NativeCompositionQuery(("r2", "r1"), ("winter",)))
        self.assertNotEqual(forward.candidate.definition_digest, reverse.candidate.definition_digest)
        self.assertNotEqual(forward.candidate.candidate_ref, reverse.candidate.candidate_ref)
        self.assertNotEqual(forward.commit.input_digest, reverse.commit.input_digest)

    def test_candidate_identity_is_bound_to_exact_model_parameter_snapshot(self):
        first = _exchange(model=FakeNativeModel(parameter_marker="weights-a"))
        second = _exchange(model=FakeNativeModel(parameter_marker="weights-b"))
        self.assertNotEqual(first.commit.model_version, second.commit.model_version)
        self.assertNotEqual(first.candidate.definition_digest, second.candidate.definition_digest)
        self.assertNotEqual(first.candidate.candidate_ref, second.candidate.candidate_ref)
        self.assertIn("@sha256:", first.commit.model_version)

    def test_abstention_is_not_collapsed_into_adjudicated_unknown(self):
        exchange = _exchange(model=FakeNativeModel(abstain=True))
        self.assertFalse(exchange.commit.identifiable)
        self.assertIsNone(exchange.commit.prediction_json)
        self.assertEqual(exchange.commit.abstention_reason, "LOW_CONFIDENCE")
        self.assertEqual(exchange.inference.status, InferenceStatus.ABSTAINED)
        self.assertEqual(exchange.inference.ranked_hypothesis_refs, ())

    def test_unknown_and_inconsistent_are_distinct_from_abstention(self):
        unknown = _exchange(model=FakeNativeModel(predicted_class=2))
        negative = _exchange(model=FakeNativeModel(predicted_class=0))
        self.assertTrue(unknown.commit.identifiable)
        self.assertEqual(unknown.inference.status, InferenceStatus.UNKNOWN)
        self.assertEqual(unknown.inference.ranked_hypothesis_refs, ())
        self.assertEqual(negative.inference.status, InferenceStatus.INCONSISTENT)
        self.assertEqual(negative.inference.ranked_hypothesis_refs, ())

    def test_input_payload_is_canonical_and_exactly_bound_to_commit_digest(self):
        exchange = _exchange()
        payload = json.loads(exchange.input_payload_json)
        self.assertEqual(digest_json(payload), exchange.commit.input_digest)
        self.assertEqual(payload["query_id"], exchange.commit.query_id)
        self.assertEqual(payload["scope"], exchange.commit.scope)
        self.assertEqual(payload["candidate_ref"], exchange.candidate.candidate_ref)
        self.assertEqual(
            tuple(payload["graph_slice"]["ordered_relation_ids"]),
            tuple(exchange.prediction["ordered_relation_ids"]),
        )

    def test_prediction_and_evidence_reveal_share_the_interop_binding(self):
        exchange = _exchange()
        reveal = bind_native_evidence_reveal(
            exchange, evidence_id="e1",
            outcome={"adjudicated": "supports", "score": 1},
            source_ref="m19://review-packet/1",
        )
        validate_reveal_binding(exchange.commit, reveal, require_context=True)
        self.assertEqual(reveal.split, exchange.commit.split)
        self.assertEqual(reveal.episode_id, exchange.commit.episode_id)

    def test_reveal_cannot_inject_unrelated_evidence(self):
        exchange = _exchange()
        with self.assertRaisesRegex(ValueError, "attached to the native candidate"):
            bind_native_evidence_reveal(
                exchange, evidence_id="unrelated",
                outcome={"adjudicated": "supports"}, source_ref="source://elsewhere",
            )

    def test_native_model_cannot_claim_evidence_outside_the_graph_slice(self):
        with self.assertRaisesRegex(ValueError, "evidence references do not match"):
            _exchange(model=FakeNativeModel(evidence_ids=("e1", "foreign")))

    def test_caller_supplied_candidate_reference_must_be_immutable(self):
        with self.assertRaisesRegex(ValueError, "immutable version"):
            _exchange(candidate_ref="mutable-candidate")

    def test_budget_contract_rejects_duplicate_resources(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            _exchange(budget_used=[("cpu", 1), ("cpu", 2)])


    def test_locked_test_reveal_is_hidden_from_learner_and_selector_metadata(self):
        exchange = _exchange(split=EvidenceSplit.LOCKED_TEST)
        reveal = bind_native_evidence_reveal(
            exchange, evidence_id="e1",
            outcome={"adjudicated": "supports"},
            source_ref="m19://locked-test-review/1",
        )
        self.assertFalse(evidence_visible_to(reveal, ConsumerRole.LEARNER))
        self.assertFalse(evidence_visible_to(reveal, ConsumerRole.SELECTOR))
        self.assertTrue(evidence_visible_to(reveal, ConsumerRole.EVALUATOR))

    def test_reveal_split_cannot_be_changed_after_prediction_commit(self):
        exchange = _exchange(split=EvidenceSplit.SUPPORT)
        reveal = bind_native_evidence_reveal(
            exchange, evidence_id="e1",
            outcome={"adjudicated": "supports"},
            source_ref="m19://review-packet/2",
        )
        tampered = replace(reveal, split=EvidenceSplit.LOCKED_TEST)
        with self.assertRaisesRegex(ValueError, "split does not match"):
            validate_reveal_binding(exchange.commit, tampered, require_context=True)


if __name__ == "__main__":
    unittest.main()
