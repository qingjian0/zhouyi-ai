import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ai_candidate_m19_membership_audit_matches_existing_queue_artifact():
    audit = json.loads((ROOT / "data/classical_ai_candidate_m19_membership_audit_v1.json").read_text(encoding="utf-8"))
    assert audit["source_queue_artifact"]["workflow_run_id"] == 46331513894
    assert audit["source_queue_artifact"]["artifact_id"] == 15338166999
    assert audit["source_queue_artifact"]["artifact_sha256"] == "5fc053aaa20c60b8326c41eb2d308993d6968cbc5274e021f6f8c0b52ab0896c"
    assert audit["counts"] == {
        "candidate_claims": 141,
        "verified_queue_membership": 45,
        "outside_current_16_work_queue": 96,
        "unique_verified_case_ids": 39,
        "independent_reviews": 0,
        "adjudications": 0,
        "m2_gold_spans": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
    }
    assert set(audit["verified_candidate_case_ids"]) == {
        "laozi", "xunzi", "zhuangzi", "mozi", "hanfeizi", "guan_zi", "lvshi_chunqiu"
    }
    assert sum(len(ids) for ids in audit["verified_candidate_case_ids"].values()) == 39
