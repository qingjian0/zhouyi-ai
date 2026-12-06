import unittest
from unittest.mock import patch

from prototype.classiang_native import EvidenceRef, Relation as NativeRelation, Symbol, SymbolGraph
from prototype.classiang_native_parallel import MODEL_TYPE, ParallelSparseHyperedgeModel
from prototype.classiang_native_context import yixiang_state_context, yixiang_transition_context
from prototype.cpg_ei_native_cycle import run_cpg_ei_native_cycle
from prototype.cpg_ei_native_lifecycle import NativeLifecycleServices
from prototype.cpg_interop import EvidenceSplit
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.srok0_kernel import Node as SrokNode
from prototype.yixiang_analogy import Relation as YixiangRelation
from prototype.yixiang_role_transform import RoleTransform
from prototype.yixiang_encoding import encode_hexagram, transition_hexagram


class FakeNativeModel:
    def to_dict(self):
        return {"model_type": "fake-cpg-ei-native-cycle-v1", "weights": [0.1, 0.2]}

    def predict_query(self, graph, query):
        query.validate(graph)
        relation_map = {row.relation_id: row for row in graph.relations}
        symbol_map = {row.symbol_id: row for row in graph.symbols}
        evidence_ids = set()
        for relation_id in query.ordered_relation_ids:
            relation = relation_map[relation_id]
            evidence_ids.update(relation.evidence_ids)
            for _role, symbol_id in relation.roles:
                evidence_ids.update(symbol_map[symbol_id].evidence_ids)
        return {
            "decision": 1,
            "decision_status": "classified",
            "predicted_class": 1,
            "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
            "abstention_reason": None,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "evidence_ids": sorted(evidence_ids),
            "evidence_reviewed": all(row.reviewed for row in graph.evidence if row.evidence_id in evidence_ids),
            "context": list(query.context),
        }


def fixture():
    evidence_ids = ("obs:actor-a", "obs:actor-b", "obs:state-a", "obs:state-b")
    evidence = tuple(
        EvidenceRef(item, f"source:{item}", "fixture-family", item, "CC0-1.0", True)
        for item in evidence_ids
    )
    symbols = (
        Symbol("actor-a", "test", "actor", (), ("obs:actor-a",)),
        Symbol("actor-b", "test", "actor", (), ("obs:actor-b",)),
        Symbol("state-a", "test", "state", (), ("obs:state-a",)),
        Symbol("state-b", "test", "state", (), ("obs:state-b",)),
    )
    base_relation = NativeRelation(
        "context:causal",
        "causes",
        (("actor", "actor-a"), ("effect", "state-a")),
        ("obs:actor-a", "obs:state-a"),
    )
    graph = SymbolGraph(evidence, symbols, (base_relation,))
    nodes = (
        SrokNode("actor-a", "actor", evidence_ids=("obs:actor-a",)),
        SrokNode("actor-b", "actor", evidence_ids=("obs:actor-b",)),
        SrokNode("state-a", "state", evidence_ids=("obs:state-a",)),
        SrokNode("state-b", "state", evidence_ids=("obs:state-b",)),
    )
    relation = YixiangRelation("causes", ("actor-a", "state-a"))
    transform = RoleTransform(
        "cause-effect-role-view", "1.0.0", "causes", "effect_of", (1, 0),
        scope_conditions=("domain:causal-relations",),
        evidence_refs=("prior:transform-v1",),
    )
    return graph, nodes, relation, transform


class CpgEiNativeCycleTests(unittest.TestCase):
    def test_yixiang_proposals_reach_native_classiang_and_shared_interop(self):
        graph, nodes, relation, transform = fixture()
        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, graph, FakeNativeModel(),
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0",
            branch_id="branch:yx",
            query_id="query:cycle",
            scope="worldline:cycle-test",
            episode_id="episode:cycle",
            learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            constraints=GlobalConstraints(result_limit=4),
            srok_limit=4,
        )
        self.assertGreaterEqual(len(result.candidates), 1)
        self.assertEqual(result.semantic_status, "HYPOTHESIS_ONLY")
        self.assertEqual(result.lifecycle_status, "NOT_PERSISTED")
        for item in result.candidates:
            self.assertEqual(item.semantic_status, "HYPOTHESIS_ONLY")
            self.assertEqual(item.exchange.inference.status.value, "identified")
            self.assertEqual(item.exchange.commit.split, EvidenceSplit.SUPPORT)
            self.assertIn(item.relation_id, item.exchange.prediction["ordered_relation_ids"])
            self.assertNotIn("prior:transform-v1", item.exchange.candidate.evidence_refs)
            self.assertEqual(
                item.exchange.candidate.evidence_refs,
                item.exchange.inference.evidence_refs,
            )

    @patch("prototype.cpg_ei_native_cycle.persist_native_interop_exchange")
    def test_cycle_automatically_persists_each_candidate_when_services_are_supplied(self, persist):
        graph, nodes, relation, transform = fixture()
        services = NativeLifecycleServices(
            authority=object(), e09_store=object(), ledger=object(),
            domain_registry=object(), observer_credential=object(),
            learner_credential=object(), evaluator_credential=object(),
            feedback_by_evidence_id={
                row.evidence_id: {"reviewed": True}
                for row in graph.evidence
            },
        )
        persist.side_effect = lambda exchange, **kwargs: {
            "commit_id": exchange.commit.commit_id,
            "feedback_refs": tuple(sorted(kwargs["feedback_by_evidence_id"])),
        }
        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, graph, FakeNativeModel(),
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0", branch_id="branch:yx",
            query_id="query:cycle-persist", scope="worldline:cycle-test",
            episode_id="episode:cycle", learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            lifecycle_services=services,
            constraints=GlobalConstraints(result_limit=3), srok_limit=3,
        )
        self.assertEqual(result.lifecycle_status, "PERSISTED")
        self.assertEqual(len(result.lifecycle_ingestions), len(result.candidates))
        self.assertEqual(persist.call_count, len(result.candidates))
        for call, candidate in zip(persist.call_args_list, result.candidates):
            self.assertIs(call.args[0], candidate.exchange)
            self.assertEqual(
                set(call.kwargs["feedback_by_evidence_id"]),
                set(candidate.exchange.candidate.evidence_refs),
            )

    def test_cycle_rejects_incomplete_evaluator_feedback_before_any_persistence(self):
        graph, nodes, relation, transform = fixture()
        services = NativeLifecycleServices(
            authority=object(), e09_store=object(), ledger=object(),
            domain_registry=object(), observer_credential=object(),
            learner_credential=object(), evaluator_credential=object(),
            feedback_by_evidence_id={},
        )
        with patch("prototype.cpg_ei_native_cycle.persist_native_interop_exchange") as persist:
            with self.assertRaisesRegex(ValueError, "cover exactly the cycle evidence"):
                run_cpg_ei_native_cycle(
                    relation, transform, nodes, graph, FakeNativeModel(),
                    context_relation_ids=("context:causal",),
                    parent_state_ref="world:0", branch_id="branch:yx",
                    query_id="query:cycle-feedback-gap", scope="worldline:cycle-test",
                    episode_id="episode:cycle", learner_track="classiang-native",
                    split=EvidenceSplit.SUPPORT,
                    lifecycle_services=services,
                    constraints=GlobalConstraints(result_limit=2), srok_limit=2,
                )
            persist.assert_not_called()

    def test_cycle_rejects_evaluator_feedback_outside_cycle_evidence_before_persistence(self):
        graph, nodes, relation, transform = fixture()
        services = NativeLifecycleServices(
            authority=object(), e09_store=object(), ledger=object(),
            domain_registry=object(), observer_credential=object(),
            learner_credential=object(), evaluator_credential=object(),
            feedback_by_evidence_id={
                **{row.evidence_id: {"reviewed": True} for row in graph.evidence},
                "unrelated:evidence": {"reviewed": True},
            },
        )
        with patch("prototype.cpg_ei_native_cycle.persist_native_interop_exchange") as persist:
            with self.assertRaisesRegex(ValueError, "unexpected=.*unrelated:evidence"):
                run_cpg_ei_native_cycle(
                    relation, transform, nodes, graph, FakeNativeModel(),
                    context_relation_ids=("context:causal",),
                    parent_state_ref="world:0", branch_id="branch:yx",
                    query_id="query:cycle-feedback-extra", scope="worldline:cycle-test",
                    episode_id="episode:cycle", learner_track="classiang-native",
                    split=EvidenceSplit.SUPPORT,
                    lifecycle_services=services,
                    constraints=GlobalConstraints(result_limit=2), srok_limit=2,
                )
            persist.assert_not_called()

    def test_real_native_parallel_model_runs_through_the_cycle(self):
        graph, nodes, relation, transform = fixture()
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        transition = transition_hexagram(state.lines_bottom_to_top, (0, 4))
        context_values = yixiang_state_context(state) + yixiang_transition_context(transition)
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=4, seed=29, context_values=context_values,
        )
        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, graph, model,
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0", branch_id="branch:yx",
            query_id="query:real-model", scope="worldline:cycle-test",
            episode_id="episode:cycle", learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            yixiang_state=state,
            yixiang_transition=transition,
            constraints=GlobalConstraints(result_limit=2), srok_limit=2,
        )
        self.assertGreaterEqual(len(result.candidates), 1)
        self.assertTrue(all(
            item.exchange.prediction["model_type"] == MODEL_TYPE
            and item.exchange.prediction["gold_status"] == "not_gold"
            for item in result.candidates
        ))

    def test_explicit_yixiang_state_and_transition_enter_native_context(self):
        graph, nodes, relation, transform = fixture()
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        transition = transition_hexagram(state.lines_bottom_to_top, (0, 4))
        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, graph, FakeNativeModel(),
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0", branch_id="branch:yx",
            query_id="query:yixiang-context", scope="worldline:cycle-test",
            episode_id="episode:cycle", learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            query_context=("domain:causal-relations",),
            yixiang_state=state,
            yixiang_transition=transition,
            constraints=GlobalConstraints(result_limit=2), srok_limit=2,
        )
        self.assertGreaterEqual(len(result.candidates), 1)
        for item in result.candidates:
            context = item.exchange.prediction["context"]
            self.assertIn("domain:causal-relations", context)
            self.assertIn(f"yixiang:v1:binary_id:{state.binary_id}", context)
            self.assertIn("yixiang:v1:transition", context)
            self.assertIn("yixiang:v1:moving_line:0", context)
            self.assertIn("yixiang:v1:moving_line:4", context)

    def test_duplicate_explicit_and_encoded_context_is_rejected(self):
        graph, nodes, relation, transform = fixture()
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        token = yixiang_state_context(state)[0]
        with self.assertRaisesRegex(ValueError, "must be unique"):
            run_cpg_ei_native_cycle(
                relation, transform, nodes, graph, FakeNativeModel(),
                context_relation_ids=("context:causal",),
                parent_state_ref="world:0", branch_id="branch:yx",
                query_id="query:duplicate-context", scope="worldline:cycle-test",
                episode_id="episode:cycle", learner_track="classiang-native",
                split=EvidenceSplit.SUPPORT,
                query_context=(token,),
                yixiang_state=state,
            )

    def test_context_order_is_explicit_and_never_guessed(self):
        graph, nodes, relation, transform = fixture()
        with self.assertRaisesRegex(ValueError, "unknown base relation"):
            run_cpg_ei_native_cycle(
                relation, transform, nodes, graph, FakeNativeModel(),
                context_relation_ids=("missing",),
                parent_state_ref="world:0", branch_id="branch:yx",
                query_id="query:cycle", scope="worldline:cycle-test",
                episode_id="episode:cycle", learner_track="classiang-native",
                split=EvidenceSplit.SUPPORT,
            )

    def test_missing_source_member_is_rejected_before_native_inference(self):
        graph, nodes, relation, transform = fixture()
        incomplete = tuple(node for node in nodes if node.node_id != "actor-a")
        with self.assertRaisesRegex(ValueError, "missing from workspace"):
            run_cpg_ei_native_cycle(
                relation, transform, incomplete, graph, FakeNativeModel(),
                context_relation_ids=("context:causal",),
                parent_state_ref="world:0", branch_id="branch:yx",
                query_id="query:cycle", scope="worldline:cycle-test",
                episode_id="episode:cycle", learner_track="classiang-native",
                split=EvidenceSplit.SUPPORT,
            )

    def test_hypothesis_evidence_must_already_exist_in_native_graph(self):
        graph, nodes, relation, transform = fixture()
        foreign_nodes = tuple(
            SrokNode(node.node_id, node.node_type, tags=node.tags,
                     score=node.score, evidence_ids=("foreign-evidence",))
            for node in nodes
        )
        with self.assertRaisesRegex(ValueError, "evidence must already exist"):
            run_cpg_ei_native_cycle(
                relation, transform, foreign_nodes, graph, FakeNativeModel(),
                context_relation_ids=("context:causal",),
                parent_state_ref="world:0", branch_id="branch:yx",
                query_id="query:cycle", scope="worldline:cycle-test",
                episode_id="episode:cycle", learner_track="classiang-native",
                split=EvidenceSplit.SUPPORT,
            )

    def test_non_reviewed_evidence_is_not_silently_promoted(self):
        graph, nodes, relation, transform = fixture()
        unreviewed = SymbolGraph(
            tuple(
                EvidenceRef(row.evidence_id, row.source_id, row.source_family,
                            row.locator, row.license_id, False)
                if row.evidence_id == "obs:actor-b" else row
                for row in graph.evidence
            ),
            graph.symbols, graph.relations,
        )
        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, unreviewed, FakeNativeModel(),
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0", branch_id="branch:yx",
            query_id="query:cycle", scope="worldline:cycle-test",
            episode_id="episode:cycle", learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            constraints=GlobalConstraints(result_limit=8),
            srok_limit=8,
        )
        self.assertGreaterEqual(len(result.candidates), 1)
        self.assertTrue(any(
            item.exchange.prediction.get("evidence_reviewed") is False
            for item in result.candidates
        ))


    def test_cycle_surfaces_rejected_and_budget_exhausted_coordination_outcomes(self):
        graph, nodes, relation, transform = fixture()
        common = dict(
            relation=relation,
            transform=transform,
            workspace_nodes=nodes,
            base_graph=graph,
            model=FakeNativeModel(),
            context_relation_ids=("context:causal",),
            parent_state_ref="world:0",
            branch_id="branch:yx",
            query_id="query:cycle-outcomes",
            scope="worldline:cycle-test",
            episode_id="episode:cycle",
            learner_track="classiang-native",
            split=EvidenceSplit.SUPPORT,
            srok_limit=4,
        )

        rejected = run_cpg_ei_native_cycle(
            **common,
            constraints=GlobalConstraints(max_cost=1, result_limit=4),
        )
        self.assertEqual(rejected.coordination.coordination.status, "NO_FEASIBLE_SET")
        self.assertEqual(rejected.candidates, ())

        exhausted = run_cpg_ei_native_cycle(
            **{**common, "query_id": "query:cycle-budget"},
            constraints=GlobalConstraints(max_states=1, result_limit=4),
        )
        self.assertEqual(exhausted.coordination.coordination.status, "BUDGET_EXHAUSTED")
        self.assertEqual(exhausted.candidates, ())
        self.assertEqual(exhausted.lifecycle_status, "NOT_PERSISTED")

if __name__ == "__main__":
    unittest.main()


class CpgEiNativeJointCycleTests(unittest.TestCase):
    def test_shared_native_joint_model_runs_through_the_complete_yixiang_cycle(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional PyTorch model extra is not installed")

        from prototype.classiang_native_foundation import NativeStructureEncoder
        from prototype.classiang_native_language import (
            NativeClassiangLanguageModel, NativeLanguageConfig,
        )
        from prototype.classiang_native_joint import (
            NativeClassiangJointInferenceAdapter, TorchNativeStructureEncoder,
        )

        torch.manual_seed(211)
        graph, nodes, relation, transform = fixture()
        state = encode_hexagram((1, 0, 1, 0, 1, 0))
        transition = transition_hexagram(state.lines_bottom_to_top, (0, 4))
        context_values = (
            yixiang_state_context(state) + yixiang_transition_context(transition)
        )
        encoder = NativeStructureEncoder.initialize(
            graph, dimension=8, max_order=8, seed=223,
            context_values=context_values,
        )
        structure_model = TorchNativeStructureEncoder(encoder, output_dimension=8)
        language_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1,
                num_classiang_slots=2, max_seq_len=24, dropout=0.0,
            )
        )
        adapter = NativeClassiangJointInferenceAdapter(
            language_model, structure_model, confidence_threshold=0.0,
        )

        result = run_cpg_ei_native_cycle(
            relation, transform, nodes, graph, adapter,
            context_relation_ids=("context:causal",),
            parent_state_ref="world:joint-native",
            branch_id="branch:joint-native",
            query_id="query:joint-native-cycle",
            scope="worldline:joint-native-cycle",
            episode_id="episode:joint-native-cycle",
            learner_track="classiang-native-joint",
            split=EvidenceSplit.SUPPORT,
            yixiang_state=state,
            yixiang_transition=transition,
            constraints=GlobalConstraints(result_limit=3),
            srok_limit=3,
        )

        self.assertGreaterEqual(len(result.candidates), 1)
        self.assertEqual(result.semantic_status, "HYPOTHESIS_ONLY")
        for candidate in result.candidates:
            self.assertEqual(
                candidate.exchange.prediction["model_type"], adapter.model_type,
            )
            self.assertTrue(
                candidate.exchange.prediction["shared_core_used_for_structure_prediction"],
            )
            self.assertEqual(
                candidate.exchange.prediction["ordered_relation_ids"][0],
                "context:causal",
            )
            self.assertEqual(
                candidate.exchange.commit.split, EvidenceSplit.SUPPORT,
            )
            self.assertEqual(
                candidate.exchange.inference.evidence_refs,
                candidate.exchange.candidate.evidence_refs,
            )
