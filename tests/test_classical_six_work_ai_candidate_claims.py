import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/classical_six_work_ai_candidate_claims_v1.json"


def test_six_work_candidate_batch_is_pinned_and_never_gold():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["source_snapshot"]["repository"] == "direct-phonology/ect-krp"
    assert data["source_snapshot"]["commit"] == "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
    assert data["derived_dataset_license"]["license_id"] == "CC BY-SA 4.0"
    assert data["counts"]["works"] == 6
    assert data["counts"]["source_records"] == 24
    assert data["counts"]["candidate_claims"] == 30
    assert data["counts"]["gold_admitted"] == 0
    assert data["counts"]["training_eligible"] == 0
    assert data["counts"]["m19_independent_reviews"] == 0
    assert data["counts"]["m19_adjudications"] == 0
    assert data["counts"]["m2_gold_spans"] == 0
    assert {item["work_id"] for item in data["work_notes"]} == {
        "xunzi", "zhuangzi", "mozi", "hanfeizi", "guan_zi", "lvshi_chunqiu"
    }


def test_candidate_quotes_are_exact_substrings_with_character_and_byte_offsets():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    source_by_id = {item["source_record_id"]: item for item in data["source_records"]}
    assert len(data["entries"]) == 30
    assert len({item["candidate_id"] for item in data["entries"]}) == 30
    for entry in data["entries"]:
        source = source_by_id[entry["source_record_id"]]["source_record_text"]
        start = entry["quote_codepoint_start"]
        end = entry["quote_codepoint_end"]
        quote = entry["quote_text"]
        assert source[start:end] == quote
        assert len(source[:start].encode("utf-8")) == entry["quote_utf8_byte_start"]
        assert len(source[:end].encode("utf-8")) == entry["quote_utf8_byte_end"]
        assert len(quote.encode("utf-8")) == entry["quote_utf8_byte_end"] - entry["quote_utf8_byte_start"]
        assert entry["task_id_by_existing_generator_convention"] == (
            "classical16:" + entry["work_id"] + ":" + entry["source_record_id"]
        )
        assert entry["m19_queue_membership"]["status"] == "verified_in_existing_16_work_m19_queue_artifact"
        assert entry["m19_queue_membership"]["case_id"] == f"classical16:{entry['work_id']}:{entry['source_record_id']}"
        assert entry["review_state"]["m19_status"] == "not_submitted_queue_membership_unverified"
        assert entry["review_state"]["gold_admitted"] is False
        assert entry["review_state"]["training_eligible"] is False
        assert entry["review_state"]["m19_independent_reviews"] == 0
        assert entry["review_state"]["m2_gold_evidence_spans"] == 0


def test_commentary_and_composite_source_warnings_are_preserved():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    notes = {item["work_id"]: item for item in data["work_notes"]}
    assert "hold_yang_liang" in notes["xunzi"]["source_layer_status"]
    assert "hold_gao_you" in notes["lvshi_chunqiu"]["source_layer_status"]
    assert "composite" in notes["guan_zi"]["source_layer_status"]
    assert all(
        entry["review_state"]["source_verification"] == "not_performed"
        for entry in data["entries"]
        if entry["work_id"] in {"xunzi", "lvshi_chunqiu", "guan_zi"}
    )
