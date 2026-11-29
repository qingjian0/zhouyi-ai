import unittest

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.cpg_interop import CandidateProposal, InferenceStatus
from prototype.classiang_native_nonpath_mapping import (
    search_native_nonpath_mappings,
    to_cpg_candidate_proposal,
    to_cpg_inference_result,
)


def _search_with_projection(pattern, target, **kwargs):
    """Use an explicit cross-domain object-to-entity type projection."""
    kwargs.setdefault("source_type_projection", {"object": "entity"})
    return search_native_nonpath_mappings(pattern, target, **kwargs)


def _evidence(prefix: str, count: int, *, reviewed: bool = True):
    return tuple(
        EvidenceRef(
            f"{prefix}-e{index}",
            f"{prefix}-source-{index}",
            f"{prefix}-family",
            f"fixture:{prefix}:{index}",
            "public_domain",
            reviewed,
        )
        for index in range(1, count + 1)
    )


def _pattern_graph():
    evidence = _evidence("pattern", 3)
    symbols = tuple(
        Symbol(
            symbol_id=f"s{index}",
            domain="source-domain",
            symbol_type="object",
            attributes=(),
            evidence_ids=(f"pattern-e{min(index, 3)}",),
        )
        for index in range(1, 5)
    )
    relations = (
        Relation(
            "p-supports",
            "supports",
            (("source", "s1"), ("target", "s2")),
            ("pattern-e1",),
        ),
        Relation(
            "p-contains",
            "contains",
            (("container", "s3"), ("contained", "s4")),
            ("pattern-e2",),
        ),
        Relation(
            "p-joint",
            "jointly_controls",
            (("controller", "s1"), ("mechanism", "s3"), ("outcome", "s4")),
            ("pattern-e3",),
        ),
    )
    return SymbolGraph(evidence, symbols, relations)


def _target_graph(*, include_hyperedge=True, duplicate_solution=False, reviewed=True):
    evidence_count = 5 if include_hyperedge else 4
    if duplicate_solution:
        evidence_count = 8 if include_hyperedge else 6
    evidence = _evidence("target", evidence_count, reviewed=reviewed)
    node_ids = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"]
    symbols = tuple(
        Symbol(
            symbol_id=node_id,
            domain="target-domain",
            symbol_type="entity",
            attributes=(),
            evidence_ids=(f"target-e{(index % evidence_count) + 1}",),
        )
        for index, node_id in enumerate(node_ids)
    )
    relations = [
        Relation("t-supports-a", "supports", (("source", "t1"), ("target", "t2")), ("target-e1",)),
        Relation("t-supports-b", "supports", (("source", "t5"), ("target", "t6")), ("target-e2",)),
        Relation("t-contains-a", "contains", (("container", "t3"), ("contained", "t4")), ("target-e3",)),
        Relation("t-contains-b", "contains", (("container", "t7"), ("contained", "t8")), ("target-e4",)),
    ]
    if include_hyperedge:
        relations.append(Relation(
            "t-joint-a", "jointly_controls",
            (("controller", "t1"), ("mechanism", "t3"), ("outcome", "t4")),
            ("target-e5",),
        ))
        if duplicate_solution:
            relations.append(Relation(
                "t-joint-b", "jointly_controls",
                (("controller", "t5"), ("mechanism", "t7"), ("outcome", "t8")),
                ("target-e6",),
            ))
    return SymbolGraph(evidence, symbols, tuple(relations))


class NativeNonpathMappingTests(unittest.TestCase):
    def test_reuses_m58_to_find_unique_disconnected_binary_plus_hyperedge_mapping(self):
        result = _search_with_projection(
            _pattern_graph(), _target_graph(),
        )
        self.assertEqual(result.status, "unique")
        self.assertEqual(len(result.candidates), 1)
        mapping = dict(result.candidates[0].role_bindings)
        self.assertEqual(mapping, {
            "s1": "t1", "s2": "t2", "s3": "t3", "s4": "t4",
        })
        self.assertEqual(set(result.candidates[0].matched_target_relation_ids), {
            "t-supports-a", "t-contains-a", "t-joint-a",
        })
        self.assertEqual(result.solution_count_lower_bound, 1)
        self.assertFalse(result.more_solutions_may_exist)
        self.assertTrue(result.evidence_reviewed)
        self.assertEqual(result.gold_status, "not_gold")

    def test_m58_pattern_and_target_hyperedge_schemas_are_distinct(self):
        from unittest.mock import patch

        captured = {}
        def fake_search(case, *, mode, max_states, max_solutions):
            captured["case"] = case
            return {
                "status": "unique",
                "solutions": [{"s1": "t1", "s2": "t2", "s3": "t3", "s4": "t4"}],
                "states": 7,
                "mode": mode,
            }

        with patch(
            "prototype.classiang_native_nonpath_mapping.enumerate_mappings",
            side_effect=fake_search,
        ):
            _search_with_projection(_pattern_graph(), _target_graph())

        pattern_edge = captured["case"]["pattern"]["hyperedges"][0]
        target_edge = captured["case"]["target_graph"]["hyperedges"][0]
        self.assertEqual(pattern_edge["roles"], ["s1", "s3", "s4"])
        self.assertNotIn("nodes", pattern_edge)
        self.assertEqual(target_edge["nodes"], ["t1", "t3", "t4"])
        self.assertNotIn("roles", target_edge)

    def test_nary_hyperedge_breaks_binary_path_ambiguity(self):
        result = _search_with_projection(
            _pattern_graph(), _target_graph(include_hyperedge=False),
        )
        self.assertEqual(result.status, "no_solution")
        self.assertEqual(result.candidates, ())

    def test_two_valid_nonpath_mappings_are_reported_ambiguous(self):
        result = _search_with_projection(
            _pattern_graph(),
            _target_graph(include_hyperedge=True, duplicate_solution=True),
        )
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(result.solution_count_lower_bound, 2)
        self.assertTrue(result.more_solutions_may_exist)

    def test_type_projection_is_explicit_and_versioned(self):
        pattern = _pattern_graph()
        target = _target_graph()
        unmatched = search_native_nonpath_mappings(pattern, target)
        self.assertEqual(unmatched.status, "no_solution")
        projected = search_native_nonpath_mappings(
            pattern,
            target,
            source_type_projection={"object": "physical-entity"},
            target_type_projection={"entity": "physical-entity"},
        )
        self.assertEqual(projected.status, "unique")
        self.assertNotEqual(
            unmatched.type_projection_sha256,
            projected.type_projection_sha256,
        )

    def test_unreviewed_evidence_is_retained_but_never_promoted(self):
        result = _search_with_projection(
            _pattern_graph(),
            _target_graph(reviewed=False),
        )
        self.assertEqual(result.status, "unique")
        self.assertFalse(result.evidence_reviewed)
        self.assertFalse(result.candidates[0].evidence_reviewed)
        self.assertEqual(result.candidates[0].gold_status, "not_gold")

    def test_search_budget_exhaustion_is_not_mislabeled_as_no_solution(self):
        result = _search_with_projection(
            _pattern_graph(), _target_graph(), max_states=1,
        )
        self.assertEqual(result.status, "budget_exhausted")
        self.assertTrue(result.more_solutions_may_exist)
        self.assertEqual(result.candidates, ())

    def test_relation_selector_rejects_duplicates_and_unknown_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            _search_with_projection(
                _pattern_graph(), _target_graph(),
                pattern_relation_ids=("p-supports", "p-supports"),
            )
        with self.assertRaisesRegex(ValueError, "unknown relation IDs"):
            _search_with_projection(
                _pattern_graph(), _target_graph(),
                pattern_relation_ids=("does-not-exist",),
            )

    def test_nonpath_candidates_and_results_use_shared_cpg_interop_dtos(self):
        result = _search_with_projection(_pattern_graph(), _target_graph())
        proposal = to_cpg_candidate_proposal(
            result.candidates[0],
            scope="domain-transfer:source-to-target",
        )
        self.assertIsInstance(proposal, CandidateProposal)
        self.assertEqual(proposal.candidate_ref, result.candidates[0].mapping_ref)
        self.assertEqual(proposal.evidence_refs, result.evidence_ids)
        self.assertEqual(proposal.definition_digest, result.candidates[0].definition_digest)

        inference = to_cpg_inference_result(
            result,
            query_id="nonpath-query-1",
            scope="domain-transfer:source-to-target",
        )
        self.assertEqual(inference.status, InferenceStatus.IDENTIFIED)
        self.assertEqual(inference.ranked_hypothesis_refs, (proposal.candidate_ref,))
        self.assertEqual(inference.evidence_refs, proposal.evidence_refs)
        self.assertEqual(dict(inference.budget_used)["m58_search_states"], result.evaluated_states)

    def test_ambiguous_and_budget_exhausted_states_survive_shared_interop(self):
        ambiguous = _search_with_projection(
            _pattern_graph(),
            _target_graph(include_hyperedge=True, duplicate_solution=True),
        )
        ambiguous_result = to_cpg_inference_result(
            ambiguous, query_id="ambiguous", scope="worldline:test",
        )
        self.assertEqual(ambiguous_result.status, InferenceStatus.AMBIGUOUS)
        self.assertEqual(len(ambiguous_result.ranked_hypothesis_refs), 2)

        exhausted = _search_with_projection(
            _pattern_graph(), _target_graph(), max_states=1,
        )
        exhausted_result = to_cpg_inference_result(
            exhausted, query_id="budget", scope="worldline:test",
        )
        self.assertEqual(exhausted_result.status, InferenceStatus.BUDGET_EXHAUSTED)
        self.assertEqual(exhausted_result.ranked_hypothesis_refs, ())

    def test_open_world_no_solution_maps_to_unknown_not_inconsistent(self):
        no_match = _search_with_projection(
            _pattern_graph(), _target_graph(include_hyperedge=False),
        )
        inference = to_cpg_inference_result(
            no_match, query_id="no-match", scope="worldline:test",
        )
        self.assertEqual(inference.status, InferenceStatus.UNKNOWN)
        self.assertEqual(inference.ranked_hypothesis_refs, ())

    def test_invalid_type_projection_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            _search_with_projection(
                _pattern_graph(), _target_graph(),
                source_type_projection={"object": ""},
            )


if __name__ == "__main__":
    unittest.main()
