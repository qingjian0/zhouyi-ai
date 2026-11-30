import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/classical_twelve_work_ai_candidate_claims_b_v1.json"


def test_third_twelve_work_batch_is_pinned_and_fail_closed():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert data["source_snapshot"]["repository"] == "direct-phonology/ect-krp"
    assert data["source_snapshot"]["commit"] == "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
    assert data["derived_dataset_license"]["license_id"] == "CC BY-SA 4.0"
    assert data["counts"]["works"] == 12
    assert data["counts"]["source_records"] == 18
    assert data["counts"]["candidate_claims"] == 48
    assert data["counts"]["m19_queue_membership_verified"] == 0
    assert data["counts"]["m19_independent_reviews"] == 0
    assert data["counts"]["m19_adjudications"] == 0
    assert data["counts"]["m2_gold_spans"] == 0
    assert data["counts"]["gold_admitted"] == 0
    assert data["counts"]["training_eligible"] == 0


def test_candidate_quotes_bind_exact_upstream_text_and_offsets():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    sources = {r["source_record_id"]: r["source_record_text"] for r in data["source_records"]}
    assert len(data["entries"]) == 48
    assert len({e["candidate_id"] for e in data["entries"]}) == 48
    for entry in data["entries"]:
        source = sources[entry["source_record_id"]]
        start, end = entry["quote_codepoint_start"], entry["quote_codepoint_end"]
        assert source[start:end] == entry["quote_text"]
        assert len(source[:start].encode("utf-8")) == entry["quote_utf8_byte_start"]
        assert len(source[:end].encode("utf-8")) == entry["quote_utf8_byte_end"]
        assert entry["task_id_by_existing_generator_convention"] == (
            "classical16:" + entry["work_id"] + ":" + entry["source_record_id"]
        )
        assert entry["m19_queue_membership"]["status"] == "outside_current_16_work_m19_queue"
        assert entry["m19_queue_membership"]["case_id"] is None
        assert entry["review_state"]["gold_admitted"] is False
        assert entry["review_state"]["training_eligible"] is False
        assert entry["review_state"]["m19_independent_reviews"] == 0
        assert entry["review_state"]["m2_gold_evidence_spans"] == 0


def test_editorial_layers_and_mythic_claims_are_not_promoted():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    works = {w["work_id"]: w for w in data["work_notes"]}
    assert "hold_li_gui" in works["fayan"]["source_layer_status"]
    assert "hold_zhang_zhan" in works["liezi"]["source_layer_status"]
    assert "mythic" in works["zhushu_jinian"]["source_layer_status"]
    assert all(entry["review_state"]["source_verification"] == "not_performed" for entry in data["entries"])
