import json
import tempfile
import unittest
from pathlib import Path

from prototype.upstream_classical_corpus import (
    WORK_SOURCES,
    HEXAGRAM_NAMES,
    extract_ten_wings_records,
    audit_zhouyi_source_records,
    build_candidate_manifest,
    parse_gujilab_records,
    parse_ect_krp_jsonl,
    stage_cinaclassics_work,
    stage_ect_krp_work,
    stage_derived_ten_wings_work,
    stage_gujilab_work,
)


class RecordingIngestor:
    def __init__(self):
        self.calls = []

    def ingest(self, document_id, source_name, stream):
        self.calls.append((document_id, source_name, stream.read()))


class UpstreamClassicalCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_first_tranche_has_sixteen_candidates_and_ten_wings_is_quarantined(self):
        self.assertEqual(len(WORK_SOURCES), 16)
        self.assertEqual(WORK_SOURCES["zhouyi_shiyi"]["kind"], "derived_ten_wings")
        self.assertEqual(sum(spec["kind"] == "gujilab_json" for spec in WORK_SOURCES.values()), 8)
        self.assertEqual(sum(spec["kind"] == "ect_krp_jsonl" for spec in WORK_SOURCES.values()), 7)
        self.assertEqual(sum(spec["kind"] == "derived_ten_wings" for spec in WORK_SOURCES.values()), 1)
        self.assertIn("standalone_ten_wings_json", WORK_SOURCES["zhouyi_shiyi"]["layer_status"])


    def _zhouyi_ten_wings_fixture(self):
        records = []
        for index, name in enumerate(HEXAGRAM_NAMES, 1):
            content = (
                f"《{name}》：卦辞正文\\n"
                f"《彖》曰：{name}彖传候选文本。\\n"
                f"《象》曰：{name}象传候选文本。"
            )
            if name in ("乾", "坤"):
                content += f"\\n《文言》曰：{name}文言候选文本。"
            records.append({
                "id": f"zhouyi#{index}",
                "source": "周易",
                "chapter": f"{index:02d}. {name}（卦{index}）",
                "content": content,
            })
        for index, chapter in enumerate(("系辞上", "系辞下", "说卦", "序卦", "杂卦"), 65):
            records.append({
                "id": f"zhouyi#{index}",
                "source": "周易",
                "chapter": chapter,
                "content": f"{chapter}候选正文。",
            })
        return records

    def test_ten_wings_are_extracted_as_ten_distinct_candidate_layers(self):
        wings = extract_ten_wings_records(self._zhouyi_ten_wings_fixture())
        keys = {
            "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
            "wenyan", "xici_upper", "xici_lower", "shuogua", "xugua", "zagua",
        }
        self.assertEqual(set(wings) - {"_audit"}, keys)
        self.assertEqual(wings["_audit"]["unique_hexagrams"], 64)
        self.assertEqual(wings["_audit"]["tuan_upper_blocks"], 30)
        self.assertEqual(wings["_audit"]["tuan_lower_blocks"], 34)
        self.assertEqual(wings["_audit"]["xiang_upper_blocks"], 30)
        self.assertEqual(wings["_audit"]["xiang_lower_blocks"], 34)
        self.assertEqual(wings["_audit"]["wenyan_fragments"], 2)
        self.assertTrue(all(wings[key]["content"] for key in keys))

    def test_derived_ten_wings_are_ingested_as_ten_m1_candidates(self):
        raw = json.dumps(self._zhouyi_ten_wings_fixture(), ensure_ascii=False).encode("utf-8")
        ingestor = RecordingIngestor()
        result = stage_derived_ten_wings_work(
            "zhouyi_shiyi", WORK_SOURCES["zhouyi_shiyi"], self.root, ingestor,
            fetcher=lambda url: raw,
        )
        self.assertEqual(result["source_family"], "gujilab_ten_wings")
        self.assertEqual(len(result["records"]), 10)
        self.assertEqual(len(ingestor.calls), 10)
        self.assertEqual(result["source_quality_audit"]["total_wings"], 10)
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_gujilab_records_preserve_exact_utf8_text_and_ingest_to_m1(self):
        text = "天行健，君子以自强不息。\n龍"
        raw = json.dumps([{
            "id": "zhouyi#1",
            "source": "周易",
            "author": "佚名",
            "era": "周",
            "category": "经",
            "chapter": "乾",
            "section": 1,
            "content": text,
        }], ensure_ascii=False).encode("utf-8")
        ingestor = RecordingIngestor()
        result = stage_gujilab_work(
            "zhouyi_jing",
            WORK_SOURCES["zhouyi_jing"],
            self.root,
            ingestor,
            fetcher=lambda url: raw,
        )
        self.assertEqual(len(result["records"]), 1)
        record = result["records"][0]
        self.assertEqual(Path(record["text_path"]).read_bytes(), text.encode("utf-8"))
        self.assertEqual(ingestor.calls[0][2], text.encode("utf-8"))
        self.assertEqual(record["text_sha256"], result["records"][0]["text_sha256"])
        self.assertEqual(
            record["upstream_metadata"],
            {
                "author": "佚名",
                "era": "周",
                "category": "经",
                "chapter": "乾",
                "section": 1,
            },
        )
        self.assertNotIn("content", record["upstream_metadata"])
        self.assertFalse(record["gold_admitted"])
        self.assertIn("source_quality_audit", result)
        self.assertEqual(
            result["source_quality_audit"]["status"],
            "requires_record_repair_and_witness_review",
        )
        self.assertFalse(result["training_eligible"])

    def test_ect_krp_jsonl_preserves_exact_text_and_ingests_cc_by_sa_candidate_to_m1(self):
        raw = (
            '{"id":"KR5c0057_001","series":"KR5c0057","text":"道可道非恒道"}\n'
            '{"id":"KR5c0057_002","series":"KR5c0057","text":"天下皆知美之為美"}\n'
        ).encode("utf-8")
        ingestor = RecordingIngestor()
        result = stage_ect_krp_work(
            "laozi", WORK_SOURCES["laozi"], self.root, ingestor,
            fetcher=lambda url: raw,
        )
        self.assertEqual(result["source_family"], "ect_krp")
        self.assertEqual(result["upstream_license_declaration"], "CC BY-SA 4.0 (ECT-KRP README and LICENSE)")
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(ingestor.calls[0][2], "道可道非恒道".encode("utf-8"))
        self.assertEqual(Path(result["records"][0]["text_path"]).read_bytes(), "道可道非恒道".encode("utf-8"))
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_ect_krp_parser_rejects_wrong_series_and_duplicate_ids(self):
        wrong = b'{"id":"KR3a0002_001","series":"KR5c0057","text":"x"}\n'
        with self.assertRaisesRegex(ValueError, "unexpected series"):
            parse_ect_krp_jsonl(wrong, "KR3a0002")
        duplicate = (
            '{"id":"KR3a0002_001","series":"KR3a0002","text":"x"}\n'
            '{"id":"KR3a0002_001","series":"KR3a0002","text":"y"}\n'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate ECT-KRP record id"):
            parse_ect_krp_jsonl(duplicate, "KR3a0002")

    def test_zhouyi_audit_detects_merged_and_duplicate_hexagram_records(self):
        records = [
            {
                "id": "zhouyi#2",
                "chapter": "02. 坤（卦二）",
                "content": "《坤》：元亨。\n《屯》：元亨。\n《彖》曰：至哉坤元。",
            },
            {
                "id": "zhouyi#68",
                "chapter": "03. 屯（卦三）",
                "content": "屯：元亨，利贞。",
            },
            {
                "id": "zhouyi#33",
                "chapter": "33. 遯（卦三十三）",
                "content": "《遯》：亨。小利贞。",
            },
            {
                "id": "zhouyi#64",
                "chapter": "系辞下",
                "content": "天尊地卑，乾坤定矣。",
            },
        ]
        report = audit_zhouyi_source_records(records)
        self.assertEqual(report["status"], "requires_record_repair_and_witness_review")
        self.assertEqual(report["merged_records"][0]["record_id"], "zhouyi#2")
        self.assertEqual(report["merged_records"][0]["embedded_hexagrams"], ["坤", "屯"])
        self.assertEqual(report["duplicate_hexagrams"]["屯"], ["zhouyi#2", "zhouyi#68"])
        self.assertEqual(report["explicit_ten_wing_chapters"], ["系辞下"])
        self.assertNotIn("遁", report["missing_hexagrams"])
        self.assertEqual(report["embedded_wing_markers"]["彖"], 1)
        self.assertIn("edition", report["missing_edition_witness_fields"])
        self.assertFalse(report["gold_admitted"])
        self.assertFalse(report["training_eligible"])

    def test_cinaclassics_is_quarantined_and_never_sent_to_m1(self):
        raw = "# 荀子\n\n天论。\n".encode("utf-8")
        spec = WORK_SOURCES["xunzi"]
        result = stage_cinaclassics_work(
            "xunzi", spec, self.root, fetcher=lambda url: raw
        )
        target = Path(result["upstream_raw_path"])
        self.assertEqual(target.read_bytes(), raw)
        self.assertEqual(result["status"], "quarantined_rights_pending")
        self.assertEqual(
            result["rights_action"],
            "quarantined_only_not_ingested_not_training_eligible",
        )
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_manifest_keeps_all_records_out_of_gold(self):
        raw = json.dumps([{
            "id": "lunyu#1",
            "source": "论语",
            "content": "学而时习之。",
        }], ensure_ascii=False).encode("utf-8")
        wing_keys = {
            "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
            "xici_upper", "xici_lower", "wenyan", "shuogua", "xugua", "zagua",
        }
        ten_wings = json.dumps({
            "title": "十翼", "source": "gushiwen.cn", "total_wings": 10,
            "wings": {key: {"title": key, "content": "原文"} for key in wing_keys},
        }, ensure_ascii=False).encode("utf-8")

        zhouyi_raw = json.dumps(self._zhouyi_ten_wings_fixture(), ensure_ascii=False).encode("utf-8")

        def fetcher(url):
            if "zhouyi.json" in url:
                return zhouyi_raw
            if "gujilab" in url:
                return raw
            if "muyen" in url:
                return ten_wings
            if "ect-krp" in url:
                return b'{"id":"KR3a0002_001","series":"KR3a0002","text":"荀子原文"}\n'
            return b"# Xunzi\n"

        manifest = build_candidate_manifest(
            self.root,
            include_work_ids={"lunyu", "xunzi", "zhouyi_shiyi"},
            fetcher=fetcher,
        )
        self.assertEqual(len(manifest["works"]), 3)
        self.assertTrue(all(not work["gold_admitted"] for work in manifest["works"]))
        self.assertTrue(all(not work["training_eligible"] for work in manifest["works"]))
        statuses = {work["work_id"]: work["status"] for work in manifest["works"]}
        self.assertEqual(statuses["zhouyi_shiyi"], "upstream_candidate_requires_review")
        self.assertEqual(statuses["xunzi"], "upstream_candidate_requires_review")
        xunzi_work = next(work for work in manifest["works"] if work["work_id"] == "xunzi")
        self.assertEqual(xunzi_work["source_family"], "ect_krp")
        ten_wings_work = next(work for work in manifest["works"] if work["work_id"] == "zhouyi_shiyi")
        self.assertEqual(ten_wings_work["source_family"], "gujilab_ten_wings")


    def test_ten_wings_are_separately_keyed_but_quarantined_under_nc_sa(self):
        keys = {
            "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
            "xici_upper", "xici_lower", "wenyan", "shuogua", "xugua", "zagua",
        }
        raw = json.dumps({
            "title": "十翼",
            "source": "gushiwen.cn",
            "total_wings": 10,
            "wings": {key: {"title": key, "content": "原文"} for key in keys},
        }, ensure_ascii=False).encode("utf-8")
        result = build_candidate_manifest(
            self.root,
            include_work_ids={"zhouyi_shiyi"},
            fetcher=lambda url: raw,
        )["works"][0]
        self.assertEqual(result["status"], "quarantined_license_restricted")
        self.assertEqual(result["upstream_license_declaration"], "CC BY-NC-SA 4.0")
        self.assertEqual(set(result["separately_keyed_wings"]), keys)
        self.assertEqual(Path(result["upstream_raw_path"]).read_bytes(), raw)
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])


    def test_invalid_json_records_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate upstream record id"):
            parse_gujilab_records(json.dumps([
                {"id": "same", "source": "甲", "content": "甲"},
                {"id": "same", "source": "甲", "content": "乙"},
            ], ensure_ascii=False).encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "no source content"):
            parse_gujilab_records(b'[{"id":"x#1","source":"x","content":""}]')

    def test_pinned_zhouyi_quality_audit_stays_quarantined(self):
        repo_root = Path(__file__).resolve().parents[1]
        audit = json.loads(
            (repo_root / "data" / "zhouyi_upstream_source_quality_audit_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(audit["source"]["commit"],
                         "09a6873e46760f20027e20bf48814f5c5cc05d66")
        self.assertEqual(audit["metrics"]["record_count"], 69)
        self.assertEqual(audit["metrics"]["unique_hexagrams"], 64)
        self.assertEqual(audit["metrics"]["duplicate_hexagrams"]["屯"],
                         ["zhouyi#2", "zhouyi#68"])
        self.assertEqual(audit["metrics"]["merged_records"][0]["record_id"], "zhouyi#2")
        self.assertEqual(audit["status"], "requires_record_repair_and_witness_review")
        self.assertFalse(audit["boundaries"]["gold_admitted"])
        self.assertFalse(audit["boundaries"]["training_eligible"])
        witnesses = {item["id"]: item for item in audit["witness_candidates"]}
        self.assertIn("bnf_pelliot_chinois_2530", witnesses)
        self.assertIn("bnf_pelliot_chinois_2532", witnesses)
        self.assertIn("nlc_rare_book_00191_2024_facsimile", witnesses)
        self.assertFalse(any(item["training_eligible"] for item in witnesses.values()))
        self.assertIn(
            "pre_Qing_primary_witnesses_first",
            audit["witness_hierarchy"]["rule"],
        )

    def test_all_sixteen_work_ids_are_in_authoritative_source_catalog(self):
        repo_root = Path(__file__).resolve().parents[1]
        catalog = json.loads(
            (repo_root / "data" / "classical_yixiang_source_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        catalog_ids = {item["work_id"] for item in catalog["works"]}
        self.assertTrue(set(WORK_SOURCES).issubset(catalog_ids))
        source_map = json.loads(
            (repo_root / "data" / "upstream_classical_gold_reuse_v1.json").read_text(
                encoding="utf-8"
            )
        )
        zhouyi = next(item for item in source_map["works"] if item["work_id"] == "zhouyi_jing")
        self.assertEqual(
            zhouyi["source_quality_audit"]["artifact"],
            "data/zhouyi_upstream_source_quality_audit_v1.json",
        )
        laozi = next(item for item in catalog["works"] if item["work_id"] == "laozi")
        self.assertEqual(laozi["ingestion_status"], "candidate_not_ingested")
        self.assertIsNone(laozi["edition"])


if __name__ == "__main__":
    unittest.main()
