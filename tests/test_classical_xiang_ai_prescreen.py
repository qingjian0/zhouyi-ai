import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_ai_prescreen_covers_every_existing_claim_without_gold_promotion():
    source = json.loads((ROOT / "data/classical_xiang_corpus.v0.1.json").read_text(encoding="utf-8"))
    screen = json.loads((ROOT / "data/classical_xiang_ai_prescreen_v1.json").read_text(encoding="utf-8"))
    expected = {
        (record["record_id"], claim["claim_id"], record["source_type"])
        for record in source
        for claim in record.get("claims", [])
    }
    entries = screen["entries"]
    actual = {
        (entry["record_id"], entry["claim_id"], entry["source_type"])
        for entry in entries
    }
    assert len(entries) == len(expected) == 52
    assert actual == expected
    assert screen["source_dataset"]["record_count"] == 43
    assert screen["source_dataset"]["claim_count"] == 52
    assert all(entry["gold_admitted"] is False for entry in entries)
    assert all(entry["training_eligible"] is False for entry in entries)
    assert all(entry["m19_independent_reviews"] == 0 for entry in entries)
    assert all(entry["m19_adjudication"] == "not_performed" for entry in entries)
    assert all(entry["m2_gold_evidence_spans"] == 0 for entry in entries)
    assert all(entry["rights_receipt"] == "not_present" for entry in entries)
    assert screen["global_admission"]["gold_admitted"] is False


def test_ai_prescreen_keeps_commentary_and_modern_scholarship_separate():
    screen = json.loads((ROOT / "data/classical_xiang_ai_prescreen_v1.json").read_text(encoding="utf-8"))
    by_id = {entry["claim_id"]: entry for entry in screen["entries"]}
    assert by_id["zhouyi-yaoyi-nixingxiang-001"]["ai_screen_status"] == "separate_commentary_layer"
    assert by_id["zhouyi-zhengyi-near-far-001"]["ai_screen_status"] == "separate_commentary_layer"
    assert by_id["yihai-zhaiyao-fang-lei-001"]["ai_screen_status"] == "separate_commentary_layer"
    assert by_id["lixinqiu-lushi-lei-multiple-functions-001"]["ai_screen_status"] == "separate_modern_literature"
    assert by_id["lushi-bielei-dose-extrapolation-limit-001"]["ai_screen_status"] == "hold_evidence_gap"
    assert by_id["shuogua-guanbian-001"]["ai_screen_status"] == "hold_source_witness"
