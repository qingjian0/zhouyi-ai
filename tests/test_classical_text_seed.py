import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classical_text_seed import build_source_text_seed


class ClassicalTextSeedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.candidate_dir = self.root / "candidate"
        self.candidate_dir.mkdir()

    def _record(self, work_id, record_id, text, offset=0):
        raw = text.encode("utf-8")
        path = self.candidate_dir / f"{work_id}-{record_id}.txt"
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        return {
            "upstream_record_id": record_id,
            "source_title": work_id,
            "chapter": record_id,
            "section": 1,
            "text_path": str(path),
            "text_sha256": digest,
            "utf8_bytes": len(raw),
            "m1_document_id": f"m1:{work_id}",
            "m1_byte_start": offset,
            "m1_byte_end": offset + len(raw),
            "m1_span_sha256": digest,
            "upstream_metadata": {},
        }

    def _work(self, work_id, title, *, source_family="gujilab", records=None):
        return {
            "work_id": work_id,
            "title": title,
            "source_family": source_family,
            "status": "upstream_candidate_requires_review",
            "upstream_license_declaration": ("CC BY-SA 4.0 (ECT-KRP README and LICENSE)" if source_family == "ect_krp" else "CC0-1.0 (upstream dataset declaration)"),
            "upstream_attribution": (["Early Chinese Texts from the Kanseki Repository (direct-phonology/ect-krp)", "Kanseki Repository (kanripo)"] if source_family == "ect_krp" else []),
            "upstream_commit": ("b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f" if source_family == "ect_krp" else "09a6873e46760f20027e20bf48814f5c5cc05d66"),
            "upstream_url": f"https://example.invalid/{work_id}.json",
            "records": records or [],
        }

    def _write_manifest(self, works):
        (self.candidate_dir / "candidate_manifest.json").write_text(
            json.dumps({"works": works}, ensure_ascii=False),
            encoding="utf-8",
        )

    def test_seed_is_exact_m1_anchored_and_source_family_disjoint(self):
        lunyu = self._record("lunyu", "lunyu#1", "学而时习之。")
        liji = self._record("liji", "liji#1", "大学之道，在明明德。")
        daxue = self._record("daxue", "daxue#1", "在明明德，在亲民。")
        shijing = self._record("shijing", "shijing#1", "关关雎鸠，在河之洲。")
        shangshu = self._record("shangshu", "shangshu#1", "允执厥中。")
        zhouyi = self._record("zhouyi_jing", "zhouyi#1", "乾：元亨利贞。")
        guliang = self._record("guliangzhuan", "guliang#1", "春王正月。")
        works = [
            self._work("lunyu", "论语", records=[lunyu]),
            self._work("liji", "礼记", records=[liji]),
            self._work("daxue", "大学", records=[daxue]),
            self._work("shijing", "诗经", records=[shijing]),
            self._work("shangshu", "尚书", records=[shangshu]),
            self._work("zhouyi_jing", "周易经", records=[zhouyi]),
            self._work("guliangzhuan", "春秋穀梁传", records=[guliang]),
        ]
        self._write_manifest(works)
        output = self.root / "seed"
        manifest = build_source_text_seed(self.candidate_dir, output)

        self.assertEqual(manifest["release_tier"], "provisional_source_text_seed")
        self.assertFalse(manifest["formal_semantic_gold_admitted"])
        self.assertFalse(manifest["training_eligible"])
        self.assertEqual(manifest["unsupervised_pretraining_admission"]["policy"], "deny_by_default")
        self.assertFalse(manifest["unsupervised_pretraining_admission"]["permitted_by_default"])
        self.assertEqual(manifest["work_count"], 5)
        self.assertEqual(manifest["exclusions"]["shuowen_placeholder_record"], 0)
        self.assertNotIn("zhouyi_jing", manifest["included_works"])
        self.assertNotIn("guliangzhuan", manifest["included_works"])

        seen_families = {}
        for split, spec in manifest["splits"].items():
            payload = (output / spec["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), spec["sha256"])
            rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
            self.assertEqual(len(rows), spec["record_count"])
            for row in rows:
                self.assertEqual(hashlib.sha256(row["text"].encode("utf-8")).hexdigest(), row["text_sha256"])
                self.assertEqual(row["source_byte_end"] - row["source_byte_start"], row["utf8_bytes"])
                self.assertEqual(row["source_span_sha256"], row["text_sha256"])
                self.assertIs(row["unsupervised_pretraining_permitted"], False)
                self.assertIsNone(row["unsupervised_pretraining_review_id"])
                self.assertEqual(row["unsupervised_pretraining_review_source_text_sha256"], None)
                self.assertEqual(row["unsupervised_pretraining_review_license_id"], None)
                self.assertEqual(row["unsupervised_pretraining_review_source_uri"], None)
                self.assertEqual(row["unsupervised_pretraining_review_upstream_commit"], None)
                previous = seen_families.setdefault(row["source_family_id"], split)
                self.assertEqual(previous, split)
        self.assertEqual(set(seen_families), set(manifest["source_family_assignments"]))

    def test_ect_krp_cc_by_sa_texts_are_kept_in_separate_attributed_license_cohort(self):
        ect_works = []
        for work_id, title, text in (
            ("xunzi", "荀子", "天行有常。"),
            ("laozi", "老子", "道可道非恒道。"),
            ("zhuangzi", "庄子", "北冥有鱼。"),
        ):
            record = self._record(work_id, f"{work_id}#1", text)
            record["upstream_series_id"] = f"KR-series-{work_id}"
            ect_works.append(self._work(
                work_id, title, source_family="ect_krp", records=[record]
            ))
        self._write_manifest([
            self._work("lunyu", "论语", records=[self._record("lunyu", "lunyu#1", "学而时习之。")]),
            self._work("shijing", "诗经", records=[self._record("shijing", "shijing#1", "关关雎鸠。")]),
            self._work("shangshu", "尚书", records=[self._record("shangshu", "shangshu#1", "允执厥中。")]),
            *ect_works,
        ])
        output = self.root / "seed"
        manifest = build_source_text_seed(self.candidate_dir, output)
        licensed = manifest["licensed_sets"]["CC-BY-SA-4.0"]
        self.assertEqual(licensed["record_count"], 3)
        self.assertEqual(licensed["work_count"], 3)
        self.assertTrue(licensed["attribution_required"])
        self.assertTrue(licensed["share_alike_required"])
        rows = []
        for split, spec in licensed["splits"].items():
            payload = (output / "cc_by_sa_4.0" / spec["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), spec["sha256"])
            rows.extend(json.loads(line) for line in payload.decode("utf-8").splitlines())
        self.assertEqual({row["license_id"] for row in rows}, {"CC-BY-SA-4.0"})
        self.assertTrue(all(row["upstream_attribution"] for row in rows))
        self.assertTrue(all(row["upstream_series_id"] for row in rows))
        self.assertTrue(all(row["upstream_commit"] == "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f" for row in rows))
        self.assertFalse(any(row["semantic_gold_admitted"] for row in rows))
        self.assertFalse(any(row["training_eligible"] for row in rows))
        self.assertFalse(any(row["unsupervised_pretraining_permitted"] for row in rows))
        self.assertTrue(all(row["unsupervised_pretraining_review_id"] is None for row in rows))
        self.assertEqual(manifest["total_record_count_across_license_sets"], 6)

    def test_shuowen_placeholder_records_are_excluded_but_clean_records_remain(self):
        clean = self._record("shuowen_jiezi", "shuowen#1", "一，惟初太始。")
        placeholder = self._record("shuowen_jiezi", "shuowen#2", "□，字不可识。", offset=len("一，惟初太始。".encode("utf-8")) + 1)
        self._write_manifest([
            self._work("lunyu", "论语", records=[self._record("lunyu", "lunyu#1", "学而时习之。")]),
            self._work("shijing", "诗经", records=[self._record("shijing", "shijing#1", "关关雎鸠。")]),
            self._work("shangshu", "尚书", records=[self._record("shangshu", "shangshu#1", "允执厥中。")]),
            self._work("shuowen_jiezi", "说文解字", records=[clean, placeholder]),
        ])
        manifest = build_source_text_seed(self.candidate_dir, self.root / "seed")
        rows = []
        for spec in manifest["splits"].values():
            rows.extend(json.loads(line) for line in (self.root / "seed" / spec["path"]).read_text(encoding="utf-8").splitlines())
        shuowen_rows = [row for row in rows if row["work_id"] == "shuowen_jiezi"]
        self.assertEqual(len(shuowen_rows), 1)
        self.assertEqual(shuowen_rows[0]["text"], "一，惟初太始。")
        self.assertEqual(manifest["exclusions"]["shuowen_placeholder_record"], 1)

    def test_byte_span_digest_mismatch_fails_closed(self):
        row = self._record("lunyu", "lunyu#1", "学而时习之。")
        row["m1_span_sha256"] = "0" * 64
        self._write_manifest([
            self._work("lunyu", "论语", records=[row]),
            self._work("shijing", "诗经", records=[self._record("shijing", "shijing#1", "关关雎鸠。")]),
            self._work("shangshu", "尚书", records=[self._record("shangshu", "shangshu#1", "允执厥中。")]),
        ])
        with self.assertRaisesRegex(ValueError, "M1 span digest mismatch"):
            build_source_text_seed(self.candidate_dir, self.root / "seed")


    def test_all_witness_families_of_one_canonical_work_share_one_split(self):
        works = [
            self._work("lunyu", "论语", records=[self._record("lunyu", "lunyu#1", "学而时习之。")]),
            self._work("shijing", "诗经", records=[self._record("shijing", "shijing#1", "关关雎鸠。")]),
            self._work("shangshu", "尚书", records=[self._record("shangshu", "shangshu#1", "允执厥中。")]),
        ]
        for work_id, family_id in (
            ("laozi", "laozi_received_text"),
            ("laozi", "laozi_commentary_text"),
            ("xunzi", "xunzi_family"),
            ("zhuangzi", "zhuangzi_family"),
        ):
            record = self._record(work_id, f"{family_id}#1", "道法自然。")
            work = self._work(work_id, work_id, source_family="ect_krp", records=[record])
            work["source_family_id"] = family_id
            work["canonical_work_id"] = work_id
            works.append(work)
        self._write_manifest(works)
        manifest = build_source_text_seed(self.candidate_dir, self.root / "seed")
        assignments = manifest["licensed_sets"]["CC-BY-SA-4.0"]["source_family_assignments"]
        self.assertEqual(assignments["laozi_received_text"], assignments["laozi_commentary_text"])
        self.assertEqual(
            manifest["split_policy"],
            "deterministic_canonical_work_and_source_family_disjoint_v2",
        )

    def test_m1_verified_nopuzzle_zhouyi_layers_enter_cc_by_sa_seed(self):
        works = [
            self._work("lunyu", "论语", records=[self._record("lunyu", "lunyu#1", "学而时习之。")]),
            self._work("shijing", "诗经", records=[self._record("shijing", "shijing#1", "关关雎鸠。")]),
            self._work("shangshu", "尚书", records=[self._record("shangshu", "shangshu#1", "允执厥中。")]),
        ]
        for work_id in ("xunzi", "laozi", "zhuangzi"):
            work = self._work(work_id, work_id, source_family="ect_krp",
                              records=[self._record(work_id, f"{work_id}#1", "道法自然。")])
            work["source_family_id"] = work_id
            works.append(work)
        self._write_manifest(works)

        witness_root = self.root / "nopuzzle"
        witness_root.mkdir()
        layers = []
        for layer_id, record_id, text in (
            ("zhouyi_jing_base", "1", "元亨利贞。"),
            ("zhouyi_daxiang", "1", "天行健，君子以自强不息。"),
        ):
            raw = text.encode("utf-8")
            text_path = witness_root / f"{layer_id}.txt"
            text_path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            layers.append({
                "layer_id": layer_id, "title": layer_id,
                "m1_manifest_verified": True,
                "records": [{
                    "upstream_record_id": record_id,
                    "locator": f"layer:{layer_id}",
                    "text_path": str(text_path),
                    "text_sha256": digest,
                    "utf8_bytes": len(raw),
                    "m1_document_id": f"m1:{layer_id}",
                    "m1_byte_start": 0,
                    "m1_byte_end": len(raw),
                    "m1_span_sha256": digest,
                }],
            })
        witness = {
            "status": "m1_candidate_evidence_only", "m1_ingested": True,
            "license_id": "CC-BY-SA-4.0",
            "source_family_id": "nopuzzle_zhiyi_wikisource",
            "source_repository": "https://github.com/NoPuzzle/zhiyi",
            "source_commit": "9c88a30a2f625286fa8bae5127d16765199cf917",
            "attribution": ["NoPuzzle/zhiyi", "Wikisource contributors"],
            "ocr_used": False, "normalization_performed": False,
            "layer_count": 2, "record_count": 2, "layers": layers,
        }
        witness_path = witness_root / "manifest.json"
        witness_path.write_text(json.dumps(witness, ensure_ascii=False), encoding="utf-8")
        manifest = build_source_text_seed(
            self.candidate_dir, self.root / "seed",
            nopuzzle_witness_manifest=witness_path,
        )
        licensed = manifest["licensed_sets"]["CC-BY-SA-4.0"]
        self.assertEqual(licensed["record_count"], 5)
        self.assertEqual(licensed["work_count"], 4)
        self.assertIn("zhouyi", licensed["included_works"])
        self.assertEqual(
            licensed["source_family_assignments"]["nopuzzle_zhiyi_wikisource"],
            "dev",
        )
        rows = []
        for split, spec in licensed["splits"].items():
            payload = (self.root / "seed" / "cc_by_sa_4.0" / spec["path"]).read_text(encoding="utf-8")
            rows.extend(json.loads(line) for line in payload.splitlines())
        zhouyi_rows = [row for row in rows if row["canonical_work_id"] == "zhouyi"]
        self.assertEqual(len(zhouyi_rows), 2)
        self.assertEqual({row["source_family_id"] for row in zhouyi_rows}, {"nopuzzle_zhiyi_wikisource"})
        self.assertTrue(all(row["license_id"] == "CC-BY-SA-4.0" for row in zhouyi_rows))
        self.assertTrue(all(row["training_eligible"] is False for row in zhouyi_rows))
        self.assertTrue(all(row["semantic_gold_admitted"] is False for row in zhouyi_rows))


if __name__ == "__main__":
    unittest.main()
