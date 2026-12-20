import tempfile
import unittest
from pathlib import Path

from prototype.anc_native_cognition import (
    ANCCognitionConfig,
    run_anc_native_cognition,
)
from prototype.classiang_engine import (
    ClassExample, FeatureAtom, FeatureCandidate, Observation, select_aspects,
)
from prototype.classiang_native import EvidenceRef
from prototype.classiang_pipeline import ClassiangCycleRequest
from prototype.classiang_native_learning import FEATURE_NAMES, NativeCompositionScorer
from prototype.zpcm_memory import ZPCMMemory


def observation(name, atoms):
    evidence = (f"evidence:{name}",)
    features = tuple(
        FeatureCandidate(
            f"{name}:{index}", atom, evidence,
            (("recognition", 0.9),),
        )
        for index, atom in enumerate(atoms)
    )
    return Observation(name, f"subject:{name}", "mechanics", evidence, features)


def example(name, atoms):
    item = observation(name, atoms)
    return ClassExample(
        item, "recognition",
        select_aspects(item, purpose="recognition").selected,
    )


def fixture():
    common = FeatureAtom("function", "transfers-load")
    extra_a = FeatureAtom("attribute", "metal")
    extra_b = FeatureAtom("attribute", "wood")
    query = observation("query", (common, extra_a))
    request = ClassiangCycleRequest(
        class_id="load-transfer",
        purpose="recognition",
        validity_scope="fixture-only",
        query_observation=query,
        positive_examples=(
            example("positive-a", (common, extra_a)),
            example("positive-b", (common, extra_b)),
        ),
        negative_examples=(example("negative", (extra_a,)),),
    )
    catalog = {}
    for name in ("query", "positive-a", "positive-b", "negative"):
        evidence_id = f"evidence:{name}"
        catalog[evidence_id] = EvidenceRef(
            evidence_id, f"source:{name}", f"family:{name}",
            "section:1", "CC-BY-4.0", True,
        )
    return request, catalog


class ANCNativeCognitionTests(unittest.TestCase):
    def test_end_to_end_native_cognition_and_parallel_critics(self):
        request, catalog = fixture()
        result = run_anc_native_cognition(
            request, catalog, task_id="fixture-task", scope="test-scope",
            config=ANCCognitionConfig(
                max_depth=2, max_candidates=64, max_states=1000,
                max_workers=3, max_refinements=16,
            ),
        )
        self.assertGreater(len(result.cognition.graph.symbols), 0)
        self.assertGreater(result.search_states, 0)
        self.assertGreater(len(result.candidate_assessments), 0)
        for candidate in result.candidate_assessments:
            self.assertEqual(
                {item.agent for item in candidate.agent_verdicts},
                {"provenance", "role_structure", "constraint_consistency"},
            )
            self.assertIn(candidate.decision, {"accept", "abstain", "reject"})
        self.assertEqual(
            result.accepted_count + result.abstained_count + result.rejected_count,
            len(result.candidate_assessments),
        )

        self.assertFalse(result.parallel_agents_used)  # 4 candidates: serial is cheaper

    def test_parallel_critics_activate_above_adaptive_threshold(self):
        request, catalog = fixture()
        result = run_anc_native_cognition(
            request, catalog, task_id="parallel-task", scope="test-scope",
            config=ANCCognitionConfig(
                max_depth=2, max_candidates=64, max_states=1000,
                max_workers=3, parallel_min_candidates=1,
            ),
        )
        self.assertEqual(len(result.candidate_assessments), 4)
        self.assertTrue(result.parallel_agents_used)

    def test_trained_structural_model_joins_parallel_critic_ensemble(self):
        request, catalog = fixture()
        model = NativeCompositionScorer.initialize()
        model.fit([
            (tuple(0.0 for _ in FEATURE_NAMES), 0),
            (tuple(1.0 for _ in FEATURE_NAMES), 1),
        ], epochs=3, seed=777)
        result = run_anc_native_cognition(
            request, catalog, task_id="learned-critic-task", scope="test-scope",
            structural_model=model,
            config=ANCCognitionConfig(max_depth=2, max_candidates=64),
        )
        self.assertGreater(model.trained_examples, 0)
        self.assertTrue(result.candidate_assessments)
        self.assertTrue(all(
            "learned_structure" in {row.agent for row in candidate.agent_verdicts}
            for candidate in result.candidate_assessments
        ))

    def test_zpcm_event_and_report_are_durable_and_idempotent(self):
        request, catalog = fixture()
        with tempfile.TemporaryDirectory() as directory:
            memory = ZPCMMemory(Path(directory) / "anc-memory.sqlite")
            try:
                kwargs = dict(
                    task_id="durable-task", scope="durable-scope", memory=memory,
                    config=ANCCognitionConfig(max_depth=2, max_candidates=64),
                )
                first = run_anc_native_cognition(request, catalog, **kwargs)
                second = run_anc_native_cognition(request, catalog, **kwargs)
                self.assertEqual(first.memory_event_id, second.memory_event_id)
                self.assertEqual(first.memory_item_id, second.memory_item_id)
                self.assertEqual(first.memory_digest, second.memory_digest)
                stored = memory.retrieve(
                    scope="durable-scope",
                    item_types=("anc_cognition_report",),
                    max_items=10,
                )
                self.assertEqual(stored["item_count"], 1)
                self.assertTrue(memory.verify_integrity()["ok"])
            finally:
                memory.close()

    def test_untrained_structural_model_is_not_used_as_a_critic(self):
        request, catalog = fixture()
        with self.assertRaisesRegex(ValueError, "must be trained"):
            run_anc_native_cognition(
                request, catalog, task_id="untrained-critic", scope="test-scope",
                structural_model=NativeCompositionScorer.initialize(),
                config=ANCCognitionConfig(max_depth=2, max_candidates=64),
            )

    def test_prior_experience_is_retrieved_for_a_new_task_in_same_domain(self):
        request, catalog = fixture()
        with tempfile.TemporaryDirectory() as directory:
            memory = ZPCMMemory(Path(directory) / "experience.sqlite")
            try:
                first = run_anc_native_cognition(
                    request, catalog, task_id="experience-1", scope="shared-domain",
                    memory=memory,
                    config=ANCCognitionConfig(max_depth=2, max_candidates=64),
                )
                second = run_anc_native_cognition(
                    request, catalog, task_id="experience-2", scope="shared-domain",
                    memory=memory,
                    config=ANCCognitionConfig(max_depth=2, max_candidates=64),
                )
                self.assertEqual(first.memory_retrieved_count, 0)
                self.assertEqual(second.memory_retrieved_count, 1)
                self.assertEqual(first.task_signature, second.task_signature)
                self.assertTrue(all(
                    candidate.prior_decisions
                    and candidate.prior_decisions[0] in {"accept", "abstain", "reject"}
                    for candidate in second.candidate_assessments
                ))
            finally:
                memory.close()

    def test_prior_uncertainty_triggers_extra_counterexample_refinement(self):
        request, catalog = fixture()
        first = run_anc_native_cognition(
            request, catalog, task_id="seed-task", scope="memory-trigger-scope",
            config=ANCCognitionConfig(max_depth=2, max_candidates=64),
        )
        self.assertTrue(first.candidate_assessments)
        with tempfile.TemporaryDirectory() as directory:
            memory = ZPCMMemory(Path(directory) / "trigger.sqlite")
            try:
                prior_report = {
                    "task_signature": first.task_signature,
                    "task_id": "prior-task",
                    "graph_digest": first.graph_digest,
                    "candidates": [{
                        "candidate_id": first.candidate_assessments[0].candidate_id,
                        "decision": "abstain",
                    }],
                }
                memory.append_item(
                    item_id="prior-uncertain-report",
                    item_type="anc_cognition_report",
                    scope="memory-trigger-scope",
                    content={"report": prior_report},
                    source_event_id="prior-uncertain-report-event",
                )
                second = run_anc_native_cognition(
                    request, catalog, task_id="next-task",
                    scope="memory-trigger-scope", memory=memory,
                    config=ANCCognitionConfig(max_depth=2, max_candidates=64),
                )
                prior_candidate = next(
                    item for item in second.candidate_assessments
                    if item.candidate_id == first.candidate_assessments[0].candidate_id
                )
                self.assertEqual(prior_candidate.prior_decisions, ("abstain",))
                self.assertTrue(prior_candidate.refined)
                self.assertGreaterEqual(second.memory_guided_refinements, 1)
            finally:
                memory.close()

    def test_config_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            ANCCognitionConfig(max_workers=0).validate()
        with self.assertRaises(ValueError):
            ANCCognitionConfig(accept_threshold=0).validate()


if __name__ == "__main__":
    unittest.main()
