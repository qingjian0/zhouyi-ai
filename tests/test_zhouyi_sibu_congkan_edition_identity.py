import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/m67/zhouyi_sibu_congkan_edition_identity_v1.json"


def test_zhouyi_sibu_congkan_witness_chain_is_layered_and_not_overclaimed():
    audit = json.loads(DATA.read_text(encoding="utf-8"))
    source = audit["selected_source"]
    assert source["catalog_uri"] == "https://ctext.org/library.pl?if=gb&remap=gb&res=77330"
    assert source["cataloged_underlying_exemplar"].startswith("上海涵芬楼藏宋刊本")
    assert source["facsimile_edition"] == "《四部丛刊初编》第一编第1～2册"
    scan = source["selected_scan"]
    assert scan["sha1"] == "fc08090cca7b480ca657a82c6697ce7cd1f055f0"
    assert scan["page_count"] == 146
    assert scan["dimensions_px"] == [2591, 4217]
    assert source["page_locator_scheme"]["original_leaf_locators_verified"] is False
    assert source["page_locator_scheme"]["scan_pixel_payload_downloaded_for_project_in_this_audit"] is False
    assert audit["current_project_state"]["project_owned_utf8_transcription"] is False
    assert audit["current_project_state"]["gold_admitted"] is False
    assert audit["current_project_state"]["training_eligible"] is False


def test_sibu_congkan_different_works_do_not_share_one_inferred_exemplar():
    audit = json.loads(DATA.read_text(encoding="utf-8"))
    distinctions = audit["edition_distinctions"]
    assert "Hanfenlou-held Song" in distinctions["zhouyi"]
    assert "Ming reprint" in distinctions["zhouli"]
    assert "not the same source statement" in distinctions["zhouli"]
    assert "not imply that every work" in distinctions["general_collection_history"]
