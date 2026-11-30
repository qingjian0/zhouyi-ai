import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/laozi_ai_candidate_claims_v1.json"


def test_laozi_candidate_claims_are_pinned_and_fully_non_gold():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    assert dataset["dataset_id"] == "zhouyi-ai.laozi-ai-candidate-claims-v1"
    assert dataset["source_snapshot"]["repository"] == "direct-phonology/ect-krp"
    assert dataset["source_snapshot"]["commit"] == "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
    assert dataset["source_snapshot"]["git_blob_sha1"] == "14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5"
    assert dataset["source_snapshot"]["declared_license"] == "CC BY-SA 4.0"
    assert dataset["counts"] == {
        "candidate_claims": 15,
        "chapters_covered": 15,
        "gold_admitted": 0,
        "training_eligible": 0,
        "m19_reviews": 0,
        "m19_adjudications": 0,
        "m2_gold_spans": 0,
        "m19_queue_membership_verified": 15,
        "m19_queue_membership_outside_current_queue": 0,
    }
    entries = dataset["entries"]
    assert len(entries) == 15
    assert len({entry["candidate_id"] for entry in entries}) == 15
    assert len({entry["source_record_id"] for entry in entries}) == 15
    assert all(entry["work_id"] == "laozi" for entry in entries)
    assert all(entry["textual_layer"] == "transmitted_received_text_candidate" for entry in entries)
    assert all(entry["review_state"]["gold_admitted"] is False for entry in entries)
    assert all(entry["review_state"]["training_eligible"] is False for entry in entries)
    assert all(entry["review_state"]["m19_independent_reviews"] == 0 for entry in entries)
    assert all(entry["review_state"]["m19_adjudication"] == "not_performed" for entry in entries)
    assert all(entry["review_state"]["source_specific_rights_receipt"] == "not_present" for entry in entries)
    assert all(entry["review_state"]["split"] == "unassigned" for entry in entries)


def test_laozi_candidate_quotes_are_exact_source_substrings_with_utf8_offsets():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for entry in dataset["entries"]:
        source_text = entry["source_record_text"]
        quote = entry["quote_text"]
        char_start = entry["quote_char_start"]
        char_end = entry["quote_char_end"]
        byte_start = entry["quote_utf8_byte_start"]
        byte_end = entry["quote_utf8_byte_end"]
        assert source_text[char_start:char_end] == quote
        raw = source_text.encode("utf-8")
        quote_raw = quote.encode("utf-8")
        assert raw[byte_start:byte_end] == quote_raw
        assert byte_end - byte_start == len(quote_raw)
        assert entry["source_record_id"].endswith(f"{entry['chapter_number']:03d}")
        assert entry["proposed_annotation"]["claim_kind"] == "AI_proposed_textual_observation"
        assert entry["proposed_annotation"]["scope_limit"]
        assert entry["proposed_annotation"]["review_caveat"]


def test_laozi_candidates_reuse_existing_m19_source_tasks():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for entry in dataset["entries"]:
        assert entry["existing_m19_source_task_case_id"] == (
            "classical16:laozi:" + entry["source_record_id"]
        )


def test_laozi_candidate_sidecar_declares_attribution_and_share_alike():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    license_data = dataset["derived_dataset_license"]
    assert license_data["license_id"] == "CC BY-SA 4.0"
    assert license_data["license_uri"] == "https://creativecommons.org/licenses/by-sa/4.0/"
    assert "Early Chinese Texts / Kanseki Repository" in license_data["attribution"]
    assert "CC BY-SA 4.0" in license_data["share_alike_note"]


def test_laozi_candidates_link_the_tls_source_audit_without_promoting_it():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    source = dataset["related_tls_source"]
    assert source["repository"] == "tls-kr/tls-texts"
    assert source["commit"] == "98f1486497029b79b6407294b7165b6e3851d52c"
    assert source["manifest_base_edition_id"] == "KR5c0057_tls"
    assert source["manifest_edition_type"] == "interpretative"
    assert source["audit_path"] == "data/laozi_tls_source_audit_v1.json"
    assert "A" in source["source_composition"]
    assert "B" in source["source_composition"]
    assert "C" in source["source_composition"]
    assert source["role"] == "Digital provenance and comparison source only; not a single authenticated print witness."
    assert all(entry["review_state"]["gold_admitted"] is False for entry in dataset["entries"])
    assert all(entry["review_state"]["training_eligible"] is False for entry in dataset["entries"])


def test_laozi_candidates_resolve_to_existing_m19_cases_without_becoming_gold():
    dataset = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    for entry in dataset["entries"]:
        membership = entry["m19_queue_membership"]
        expected = f"classical16:laozi:{entry['source_record_id']}"
        assert membership["status"] == "verified_in_existing_16_work_m19_queue_artifact"
        assert membership["case_id"] == expected
        assert entry["existing_m19_source_task_case_id"] == expected
        assert entry["review_state"]["gold_admitted"] is False
        assert entry["review_state"]["training_eligible"] is False
