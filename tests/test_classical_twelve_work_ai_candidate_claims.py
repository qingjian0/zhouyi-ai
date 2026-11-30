import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/classical_twelve_work_ai_candidate_claims_v1.json"


def test_twelve_work_batch_is_pinned_and_fail_closed():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["source_snapshot"]["repository"] == "direct-phonology/ect-krp"
    assert data["source_snapshot"]["commit"] == "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
    assert data["derived_dataset_license"]["license_id"] == "CC BY-SA 4.0"
    assert data["counts"]["works"] == 12
    assert data["counts"]["source_records"] == 18
    assert data["counts"]["candidate_claims"] == 48
    assert data["counts"]["gold_admitted"] == 0
    assert data["counts"]["training_eligible"] == 0
    assert data["counts"]["m19_independent_reviews"] == 0
    assert data["counts"]["m19_adjudications"] == 0
    assert data["counts"]["m2_gold_spans"] == 0
    assert len({w["work_id"] for w in data["work_notes"]}) == 12


def test_all_quotes_and_utf8_offsets_bind_to_exact_upstream_record_text():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    source_by_id = {r["source_record_id"]: r["source_record_text"] for r in data["source_records"]}
    assert len(data["entries"]) == 48
    assert len({e["candidate_id"] for e in data["entries"]}) == 48
    for entry in data["entries"]:
        source = source_by_id[entry["source_record_id"]]
        start, end = entry["quote_codepoint_start"], entry["quote_codepoint_end"]
        assert source[start:end] == entry["quote_text"]
        assert len(source[:start].encode("utf-8")) == entry["quote_utf8_byte_start"]
        assert len(source[:end].encode("utf-8")) == entry["quote_utf8_byte_end"]
        assert entry["m19_queue_membership"]["status"] == "outside_current_16_work_m19_queue"
        assert entry["m19_queue_membership"]["case_id"] is None
        assert entry["review_state"]["gold_admitted"] is False
        assert entry["review_state"]["training_eligible"] is False
        assert entry["review_state"]["m19_independent_reviews"] == 0
        assert entry["review_state"]["m2_gold_evidence_spans"] == 0


def test_commentarial_and_compiled_layers_are_explicitly_held():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    work = {w["work_id"]: w for w in data["work_notes"]}
    assert "hold_bao_biao" in work["zhanguoce"]["source_layer_status"]
    assert "hold_zheng_luan" in work["zhoubi_suanjing"]["source_layer_status"]
    assert "hold_fan_wang" in work["taixuanjing"]["source_layer_status"]
