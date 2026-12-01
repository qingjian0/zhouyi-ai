"""M8 benchmark contracts and deterministic evaluation utilities."""
from __future__ import annotations
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
import hashlib
import json
RELATIONS={"morphological","structural","functional","process_mechanism","temporal","situated","symbolic_normative","empirical_correlation","causal_analogy"}
DECISIONS={"accept","reject","conditional","abstain"}
CAUSAL={"symbolic","normative","co_occurrence","correlational","mechanistic_hypothesis","intervention_supported","unknown"}
CLAIM_KINDS={"taxonomic_similarity","argumentative_analogy","action_outcome","practical_utility","symbolic_correspondence","correlative_causation"}
SOURCE_STATUS={"verified_primary","critical_edition","unverified_transcription","secondary_quotation","research_hypothesis","synthetic_fixture"}
OPTIONAL={"ai_review_provenance"}
REQUIRED={"claim_kind","case_id","source_lineage","source_status","target_claim","relation_families","shared_basis","non_shared_basis","scope_conditions","required_invariants","known_counterexamples","causal_status","evidence_refs","independence_group","gold_decision","gold_rationale","label_status","reviewers","split_group"}
def _strings(v,f,nonempty=True):
    if not isinstance(v,list) or (nonempty and not v): raise ValueError(f"{f} must be a {'non-empty ' if nonempty else ''}list")
    if any(not isinstance(x,str) or not x.strip() for x in v): raise ValueError(f"{f} entries must be non-empty strings")
    if len(v)!=len(set(v)): raise ValueError(f"{f} entries must be unique")
    return v
AI_REVIEW_RECORD_KEYS = {
    "reviewer_id", "provider", "model_id", "model_version", "invocation_id",
    "prompt_sha256", "input_sha256", "output_sha256", "reviewed_at",
    "prior_reviews_visible", "result",
}
AI_RESULT_KEYS = {
    "decision", "claim", "text_layer", "shared_basis", "non_shared_basis",
    "scope_conditions", "required_invariants", "known_counterexamples",
    "causal_status", "evidence_refs", "rationale",
}
AI_ADJUDICATION_RESULT_KEYS = AI_RESULT_KEYS | {
    "relation_families", "ordered_relation_ids", "order_evidence_refs",
    "annotation_schema_version",
}


def _canonical_sha256(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_ai_review_record(row, *, adjudicator=False):
    if not isinstance(row, Mapping) or set(row) != AI_REVIEW_RECORD_KEYS:
        raise ValueError("AI review provenance record has an invalid schema")
    for field in ("reviewer_id", "provider", "model_id", "model_version", "invocation_id"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"AI review provenance {field} must be non-empty")
    for field in ("prompt_sha256", "input_sha256", "output_sha256"):
        digest = row[field]
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError(f"AI review provenance {field} must be lowercase SHA-256")
    if not isinstance(row["prior_reviews_visible"], bool):
        raise ValueError("AI review provenance prior_reviews_visible must be boolean")
    if row["prior_reviews_visible"] is not adjudicator:
        raise ValueError("primary AI reviews must be blind; adjudication must see prior reviews")
    timestamp = row["reviewed_at"]
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("AI review provenance reviewed_at must be non-empty ISO-8601")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("AI review provenance reviewed_at must be ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("AI review provenance reviewed_at must include a timezone")
    result = row["result"]
    expected_result_keys = AI_ADJUDICATION_RESULT_KEYS if adjudicator else AI_RESULT_KEYS
    if not isinstance(result, Mapping) or set(result) != expected_result_keys:
        raise ValueError("AI review provenance result has an invalid schema")
    if not isinstance(result["decision"], str) or result["decision"] not in DECISIONS:
        raise ValueError("AI review provenance result decision is unsupported")
    if not isinstance(result["causal_status"], str) or result["causal_status"] not in CAUSAL:
        raise ValueError("AI review provenance result causal_status is unsupported")
    for field in ("claim", "text_layer", "rationale"):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ValueError(f"AI review provenance result {field} must be non-empty")
    for field in (
        "shared_basis", "non_shared_basis", "scope_conditions",
        "required_invariants", "known_counterexamples", "evidence_refs",
    ):
        _strings(result[field], f"AI result {field}", nonempty=False)
    if adjudicator:
        _strings(result["relation_families"], "AI adjudication relation_families")
        if not set(result["relation_families"]) <= RELATIONS:
            raise ValueError("AI adjudication contains an unknown relation family")
        _strings(result["ordered_relation_ids"], "AI adjudication ordered_relation_ids", nonempty=False)
        _strings(result["order_evidence_refs"], "AI adjudication order_evidence_refs", nonempty=False)
        if (isinstance(result["annotation_schema_version"], bool)
                or result["annotation_schema_version"] not in (1, 2)):
            raise ValueError("AI adjudication annotation_schema_version is unsupported")
        has_order = bool(result["ordered_relation_ids"] or result["order_evidence_refs"])
        if result["annotation_schema_version"] == 1 and has_order:
            raise ValueError("AI adjudication schema v1 cannot include composition order")
        if result["annotation_schema_version"] == 2:
            if len(result["ordered_relation_ids"]) < 2 or not result["order_evidence_refs"]:
                raise ValueError("AI adjudication schema v2 requires order IDs and evidence")
            if not set(result["order_evidence_refs"]) <= set(result["evidence_refs"]):
                raise ValueError("AI adjudication order evidence must be in evidence_refs")
    if result["decision"] == "accept" and not result["shared_basis"]:
        raise ValueError("AI accept result requires shared_basis")
    if result["decision"] == "conditional" and not result["scope_conditions"]:
        raise ValueError("AI conditional result requires scope_conditions")
    if result["decision"] == "abstain" and len(result["rationale"].strip()) < 20:
        raise ValueError("AI abstain result requires an uncertainty rationale")
    if _canonical_sha256(result) != row["output_sha256"]:
        raise ValueError("AI review provenance output_sha256 does not match result")


def _validate_ai_review_provenance(value, case):
    if not isinstance(value, Mapping) or set(value) != {"schema_version", "reviewers", "adjudicator"}:
        raise ValueError("ai_review_provenance has an invalid schema")
    if value["schema_version"] != 1:
        raise ValueError("unsupported ai_review_provenance schema_version")
    reviewers = value["reviewers"]
    if not isinstance(reviewers, list) or len(reviewers) != 2:
        raise ValueError("M19 AI provenance requires exactly two primary reviewers")
    for row in reviewers:
        _validate_ai_review_record(row, adjudicator=False)
    reviewer_ids = [row["reviewer_id"] for row in reviewers]
    invocation_ids = [row["invocation_id"] for row in reviewers]
    if len(set(reviewer_ids)) != 2 or len(set(invocation_ids)) != 2:
        raise ValueError("M19 AI reviewers require distinct identities and invocations")
    adjudicator = value["adjudicator"]
    _validate_ai_review_record(adjudicator, adjudicator=True)
    if adjudicator["reviewer_id"] in reviewer_ids:
        raise ValueError("AI adjudicator must be distinct from the primary reviewers")
    if adjudicator["invocation_id"] in invocation_ids:
        raise ValueError("AI adjudicator requires a separate invocation")
    if sorted(reviewer_ids) != sorted(case["reviewers"]):
        raise ValueError("case reviewers do not match AI provenance reviewer IDs")
    if reviewers[0]["input_sha256"] != reviewers[1]["input_sha256"]:
        raise ValueError("primary AI reviewers must be bound to the same exact M8 source input")
    expected_adjudication_input = _canonical_sha256({
        "review_input_sha256": reviewers[0]["input_sha256"],
        "primary_review_output_sha256s": [
            row["output_sha256"] for row in reviewers
        ],
    })
    if adjudicator["input_sha256"] != expected_adjudication_input:
        raise ValueError("AI adjudicator input digest does not bind both primary review outputs")
    result = adjudicator["result"]
    bindings = {
        "decision": case["gold_decision"],
        "claim": case["target_claim"],
        "relation_families": case["relation_families"],
        "shared_basis": case["shared_basis"],
        "non_shared_basis": case["non_shared_basis"],
        "scope_conditions": case["scope_conditions"],
        "required_invariants": case["required_invariants"],
        "known_counterexamples": case["known_counterexamples"],
        "causal_status": case["causal_status"],
        "rationale": case["gold_rationale"],
    }
    for field, value in bindings.items():
        if result[field] != value:
            raise ValueError(f"AI adjudication provenance does not match M8 case field {field}")
    if not set(result["evidence_refs"]) <= set(case["evidence_refs"]):
        raise ValueError("AI adjudication evidence refs are absent from the M8 case")


def validate_case(c:Mapping)->None:
    if not isinstance(c,Mapping): raise ValueError("benchmark case must be an object")
    if any(not isinstance(k,str) for k in c): raise ValueError("benchmark case keys must be strings")
    missing,extra=REQUIRED-set(c),set(c)-REQUIRED-OPTIONAL
    if missing: raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if extra: raise ValueError(f"unknown fields: {', '.join(sorted(extra))}")
    if not isinstance(c["claim_kind"],str) or c["claim_kind"] not in CLAIM_KINDS: raise ValueError("unknown claim_kind")
    for f in ("case_id","target_claim","independence_group","gold_rationale","split_group"):
        if not isinstance(c[f],str) or not c[f].strip(): raise ValueError(f"{f} must be non-empty")
    _strings(c["source_lineage"],"source_lineage"); _strings(c["relation_families"],"relation_families")
    if not set(c["relation_families"])<=RELATIONS: raise ValueError("unknown relation family")
    for f in ("shared_basis","non_shared_basis","scope_conditions","required_invariants","known_counterexamples"): _strings(c[f],f,False)
    _strings(c["evidence_refs"],"evidence_refs")
    _strings(c["reviewers"],"reviewers",False)
    if not isinstance(c["label_status"],str) or c["label_status"] not in {"fixture_expected","pending_review","adjudicated"}:
        raise ValueError("unknown label_status")
    if c["source_status"] == "synthetic_fixture":
        if c["label_status"] != "fixture_expected" or c["reviewers"]:
            raise ValueError("synthetic fixtures cannot claim reviewer identities or adjudication")
    elif c["label_status"] == "fixture_expected":
        raise ValueError("fixture_expected labels require synthetic_fixture source_status")
    if c["label_status"] == "adjudicated" and len(c["reviewers"]) < 2:
        raise ValueError("adjudicated labels require at least two distinct reviewer IDs")
    if not isinstance(c["source_status"],str) or c["source_status"] not in SOURCE_STATUS: raise ValueError("unknown source_status")
    if not isinstance(c["causal_status"],str) or c["causal_status"] not in CAUSAL: raise ValueError("unknown causal_status")
    if not isinstance(c["gold_decision"],str) or c["gold_decision"] not in DECISIONS: raise ValueError("unknown gold_decision")
    if c["gold_decision"]=="accept" and not c["shared_basis"]: raise ValueError("accept decision requires explicit shared_basis")
    if c["gold_decision"]=="conditional" and not c["scope_conditions"]: raise ValueError("conditional decision requires explicit scope_conditions")
    if c["gold_decision"]=="abstain" and len(c["gold_rationale"].strip())<20: raise ValueError("abstain rationale must explain unresolved uncertainty")
    if c["source_status"]=="synthetic_fixture" and not any(x.startswith("fixture:") for x in c["evidence_refs"]): raise ValueError("synthetic fixtures require fixture: evidence refs")
    if "ai_review_provenance" in c:
        if c["label_status"] != "adjudicated":
            raise ValueError("AI review provenance requires an adjudicated M8 case")
        _validate_ai_review_provenance(c["ai_review_provenance"], c)
def validate_dataset(cases:Sequence[Mapping])->None:
    if not isinstance(cases,Sequence) or isinstance(cases,(str,bytes)) or not cases: raise ValueError("benchmark dataset must be a non-empty sequence")
    ids=set()
    for c in cases:
        validate_case(c)
        if c["split_group"] not in {"train","dev","test","exploratory","holdout"}: raise ValueError("split_group must be train/dev/test/exploratory/holdout")
        if c["case_id"] in ids: raise ValueError("case_id values must be globally unique")
        ids.add(c["case_id"])
def validate_prediction(p:Mapping)->None:
    if not isinstance(p,Mapping) or set(p)!={"case_id","decision"}: raise ValueError("prediction requires exactly case_id and decision")
    if not isinstance(p["case_id"],str) or not p["case_id"].strip(): raise ValueError("prediction case_id must be non-empty")
    if not isinstance(p["decision"],str) or p["decision"] not in DECISIONS: raise ValueError("unknown prediction decision")
def evaluate_predictions(cases:Sequence[Mapping],predictions:Sequence[Mapping],*,allow_fixture_expected=False)->dict:
    """Score adjudicated gold; fixture labels require explicit opt-in; pending labels are never scoreable."""
    validate_dataset(cases)
    statuses={c["label_status"] for c in cases}
    if "pending_review" in statuses: raise ValueError("pending_review cases cannot be scored as gold")
    if "fixture_expected" in statuses and not allow_fixture_expected:
        raise ValueError("fixture_expected labels require allow_fixture_expected=True and are not human gold")
    if len(statuses)>1: raise ValueError("do not mix fixture and adjudicated label populations in one score")
    evaluation_basis=next(iter(statuses))
    if evaluation_basis not in {"fixture_expected","adjudicated"}: raise ValueError("unsupported evaluation basis")
    pred={}
    for p in predictions:
        validate_prediction(p)
        if p["case_id"] in pred: raise ValueError("duplicate prediction case_id")
        pred[p["case_id"]]=p["decision"]
    known={c["case_id"] for c in cases}
    if set(pred)-known: raise ValueError("prediction references unknown case_id")
    labels=sorted(DECISIONS); matrix={g:{p:0 for p in labels} for g in labels}; correct=0
    for c in cases:
        g=c["gold_decision"]; p=pred.get(c["case_id"],"abstain"); matrix[g][p]+=1; correct+=g==p
    metrics={}
    for label in labels:
        tp=matrix[label][label]; fp=sum(matrix[g][label] for g in labels if g!=label); fn=sum(matrix[label][p] for p in labels if p!=label)
        precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        metrics[label]={"precision":precision,"recall":recall,"f1":f1,"support":sum(matrix[label].values())}
    n=len(cases)
    def stratify(field, values):
        result={}
        for value in sorted(values):
            subset=[c for c in cases if value in (c[field] if field=="relation_families" else [c[field]])]
            if not subset: continue
            submatrix={g:{p:0 for p in labels} for g in labels}
            for c in subset: submatrix[c["gold_decision"]][pred.get(c["case_id"],"abstain")]+=1
            sub_f1={}
            for label in labels:
                tp=submatrix[label][label]
                fp=sum(submatrix[g][label] for g in labels if g!=label)
                fn=sum(submatrix[label][p] for p in labels if p!=label)
                precision=tp/(tp+fp) if tp+fp else 0.0
                recall=tp/(tp+fn) if tp+fn else 0.0
                sub_f1[label]=2*precision*recall/(precision+recall) if precision+recall else 0.0
            hit=sum(pred.get(c["case_id"],"abstain")==c["gold_decision"] for c in subset)
            result[value]={"n":len(subset),"accuracy":hit/len(subset),
                           "macro_f1":sum(sub_f1.values())/len(labels),
                           "per_class_f1":sub_f1,"confusion_matrix":submatrix}
        return result
    answered=sum(pred.get(c["case_id"],"abstain")!="abstain" for c in cases)
    selective_errors=sum(pred.get(c["case_id"],"abstain")!=c["gold_decision"] and pred.get(c["case_id"],"abstain")!="abstain" for c in cases)
    return {"n":n,"evaluation_basis":evaluation_basis,"accuracy":correct/n,"macro_f1":sum(x["f1"] for x in metrics.values())/len(labels),
            "per_class":metrics,"confusion_matrix":matrix,
            "missing_predictions":sum(c["case_id"] not in pred for c in cases),
            "abstention_coverage":1-answered/n,
            "selective_coverage":answered/n,
            "selective_risk":selective_errors/answered if answered else None,
            "by_relation_family":stratify("relation_families",set(v for c in cases for v in c["relation_families"])),
            "by_source_status":stratify("source_status",set(c["source_status"] for c in cases)),
            "by_claim_kind":stratify("claim_kind",set(c["claim_kind"] for c in cases))}
def group_leakage(cases:Sequence[Mapping],*,group_field="source_lineage")->dict:
    """Report source groups spanning splits; never silently repair leakage."""
    if group_field not in {"source_lineage","independence_group"}: raise ValueError("unsupported grouping field")
    validate_dataset(cases); memberships=defaultdict(set)
    for c in cases:
        values=c[group_field] if group_field=="source_lineage" else [c[group_field]]
        for value in values: memberships[value].add(c["split_group"])
    leaks=sorted(k for k,v in memberships.items() if len(v)>1)
    return {"group_field":group_field,"leakage_groups":leaks,"leakage_count":len(leaks),"group_count":len(memberships)}
