"""Deterministic, synthetic clean-checkout demo for the CPG-EI native cycle.

Run with: python -m prototype.cpg_ei_native_demo

The fixture is deliberately synthetic and CC0-labelled. It demonstrates wiring,
not semantic truth, classical Gold, training admission, or lifecycle persistence.
"""
from __future__ import annotations

import json

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel
from prototype.cpg_ei_native_cycle import run_cpg_ei_native_cycle
from prototype.cpg_interop import EvidenceSplit
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.srok0_kernel import Node
from prototype.yixiang_analogy import Relation as YixiangRelation
from prototype.yixiang_encoding import encode_hexagram, transition_hexagram
from prototype.yixiang_role_transform import RoleTransform


def build_demo_result() -> dict:
    """Run one reproducible Yixiang → SROK → CSG-GCR → Classiang inference."""
    evidence_ids = (
        "demo:actor-a", "demo:actor-b", "demo:effect-a", "demo:effect-b",
    )
    evidence = tuple(
        EvidenceRef(
            evidence_id=item,
            source_id=f"synthetic:{item}",
            source_family="cpg-ei-native-demo",
            locator="fixture:1",
            license_id="CC0-1.0",
            reviewed=True,
        )
        for item in evidence_ids
    )
    symbols = (
        Symbol("actor-a", "demo", "actor", (), ("demo:actor-a",)),
        Symbol("actor-b", "demo", "actor", (), ("demo:actor-b",)),
        Symbol("effect-a", "demo", "effect", (), ("demo:effect-a",)),
        Symbol("effect-b", "demo", "effect", (), ("demo:effect-b",)),
    )
    base_relation = Relation(
        "context:causal",
        "causes",
        (("actor", "actor-a"), ("effect", "effect-a")),
        ("demo:actor-a", "demo:effect-a"),
    )
    graph = SymbolGraph(evidence, symbols, (base_relation,))
    workspace = (
        Node("actor-a", "actor", evidence_ids=("demo:actor-a",)),
        Node("actor-b", "actor", evidence_ids=("demo:actor-b",)),
        Node("effect-a", "effect", evidence_ids=("demo:effect-a",)),
        Node("effect-b", "effect", evidence_ids=("demo:effect-b",)),
    )
    source_relation = YixiangRelation("causes", ("actor-a", "effect-a"))
    transform = RoleTransform(
        "demo-cause-effect-role-view",
        "1.0.0",
        "causes",
        "effect_of",
        (1, 0),
        scope_conditions=("domain:demo-causal-relations",),
        evidence_refs=("prior:demo-transform-v1",),
    )
    state = encode_hexagram((1, 0, 1, 0, 1, 0))
    transition = transition_hexagram(state.lines_bottom_to_top, (0, 4))
    context = (
        "domain:demo-causal-relations",
    )
    model = ParallelSparseHyperedgeModel.initialize(
        graph,
        dimension=8,
        seed=17,
        context_values=context,
    )
    result = run_cpg_ei_native_cycle(
        source_relation,
        transform,
        workspace,
        graph,
        model,
        context_relation_ids=("context:causal",),
        parent_state_ref="demo:world-v1",
        branch_id="demo:yixiang-branch",
        query_id="demo:query-1",
        scope="demo:synthetic-only",
        episode_id="demo:episode-1",
        learner_track="classiang-native-demo",
        split=EvidenceSplit.SUPPORT,
        query_context=context,
        yixiang_state=state,
        yixiang_transition=transition,
        constraints=GlobalConstraints(result_limit=4),
        srok_limit=4,
    )
    candidates = []
    for item in result.candidates:
        exchange = item.exchange
        candidates.append({
            "proposal_id": item.proposal_id,
            "relation_id": item.relation_id,
            "semantic_status": item.semantic_status,
            "inference_status": exchange.inference.status.value,
            "prediction": exchange.prediction,
            "context": json.loads(exchange.input_payload_json)["graph_slice"]["context"],
            "abstention_reason": exchange.prediction.get("abstention_reason"),
            "budget_used": dict(exchange.inference.budget_used),
            "evidence_refs": list(exchange.candidate.evidence_refs),
            "commit_digest": exchange.commit.commit_digest,
        })
    return {
        "demo": "cpg-ei-native-cycle",
        "fixture": "synthetic-only",
        "semantic_status": result.semantic_status,
        "lifecycle_status": result.lifecycle_status,
        "candidate_count": len(candidates),
        "coordination_status": result.coordination.coordination.status,
        "coordination_expanded_states": result.coordination.coordination.expanded_states,
        "candidates": candidates,
        "limitations": [
            "Synthetic fixture; not classical Gold or a semantic-quality result.",
            "Lifecycle persistence is not enabled in this demo.",
            "The demo does not claim measured parallel speedup.",
        ],
    }


def main() -> None:
    print(json.dumps(build_demo_result(), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
