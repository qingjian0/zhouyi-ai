from __future__ import annotations

from dataclasses import asdict, replace
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_review_queue import build_native_relation_review_queue
from prototype.classiang_native_annotation_import import (
    NativeAnnotationImportError, _canonical_digest, import_adjudicated_rows,
)
from prototype.yixiang_annotation_adjudication import (
    FinalAdjudication, IndependentAnnotation, ReviewPacket, SourceVerification,
    annotation_result_sha256, adjudication_result_sha256,
    m19_review_input_sha256, m19_adjudication_input_sha256,
)


class NativeAnnotationImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        evidence = (
            EvidenceRef("e1", "source", "family", "loc:1", "license", True),
            EvidenceRef("e2", "source", "family", "loc:2", "license", True),
        )
        symbols = (
            Symbol("s1", "classical", "entity", (), ("e1",)),
            Symbol("s2", "classical", "entity", (), ("e1",)),
            Symbol("s3", "classical", "entity", (), ("e2",)),
        )
        relations = (
            Relation("r1", "structural", (("left", "s1"), ("right", "s2")), ("e1",)),
            Relation("r2", "functional", (("agent", "s2"), ("patient", "s3")), ("e2",)),
        )
        self.graph = SymbolGraph(evidence, symbols, relations)
        self.queue = build_native_relation_review_queue(self.graph)
        self.queue_path = self.root / "queue.json"
        self.queue_path.write_text(json.dumps(self.queue), encoding="utf-8")
        self.item = self.queue["items"][0]

    def packet(self):
        source = SourceVerification(
            "critical_edition", "work", "edition", "witness", "卷一/段一",
            "经核验的原文", ("scan:1",), ("collator",), "已逐字核验",
        )
        base = ReviewPacket("case", "structural_similarity", "group:work", source, (), None)
        input_digest = m19_review_input_sha256(base)

        def annotation(reviewer, index):
            value = IndependentAnnotation(
                reviewer, "accept", "两项关系在指定范围内可组合。", "main_text",
                ("shared invariant",), (), (), ("role preservation",), (),
                "unknown", ("passage:1",), "AI 独立评议并记录依据。",
                "ai_system", "openai", f"gpt-6-review-{index}", "v1",
                f"native-import-review-{index}", "a" * 64, input_digest,
                "0" * 64, "2026-12-01T06:00:00Z", False,
            )
            return replace(value, output_sha256=annotation_result_sha256(value))

        annotations = (annotation("reviewer-a", 1), annotation("reviewer-b", 2))
        reviewed = ReviewPacket("case", "structural_similarity", "group:work", source, annotations, None)
        adjudication_input = m19_adjudication_input_sha256(reviewed)
        final = FinalAdjudication(
            "accept", "adjudicator", "经复核原文、异文与两份 AI 盲审，形成最终裁决。",
            ("decision:1",), "两项关系在指定范围内可组合。", "main_text",
            ("structural",), ("shared invariant",), (), ("specified domain",),
            ("role preservation",), (), "unknown",
            "ai_system", "openai", "gpt-6-adjudicator", "v1",
            "native-import-adjudication", "b" * 64, adjudication_input,
            "0" * 64, "2026-12-01T06:05:00Z", True,
        )
        final = replace(final, output_sha256=adjudication_result_sha256(final))
        return replace(reviewed, adjudication=final)

    def row(self, packet=None):
        return {
            "review_item_id": self.item["review_item_id"],
            "m19": asdict(packet or self.packet()),
            "m19_reference_map": {
                "scan:1": {"ref": "scan"}, "passage:1": {"ref": "passage"},
                "decision:1": {"ref": "decision"},
            },
            "native_evidence_map": {
                "e1": [{"ref": "scan"}], "e2": [{"ref": "passage"}],
            },
            "m2": {"case": {}, "split": "train"},
        }

    def write_rows(self, rows):
        path = self.root / "adjudications.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_imports_adjudicated_pair_and_preserves_admission_bundle(self):
        path = self.write_rows([self.row()])
        labels, admissions = import_adjudicated_rows(
            graph=self.graph, queue_path=self.queue_path, adjudications_path=path,
        )
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["label"], 1)
        self.assertEqual(labels[0]["label_basis"], "ai_reviewed_pair")
        self.assertEqual(labels[0]["reviewer_id"], "reviewer-a")
        self.assertEqual(labels[0]["reviewer_ids"], ["reviewer-a", "reviewer-b"])
        self.assertEqual(len(labels[0]["ai_review_provenance_sha256"]), 64)
        self.assertEqual(labels[0]["adjudication_id"], "adjudicator")
        self.assertEqual(admissions[0]["m2"], self.row()["m2"])

    def test_imports_explicit_m19_composition_order_and_native_evidence(self):
        packet = self.packet()
        final = replace(
            packet.adjudication,
            evidence_refs=("decision:1", "passage:1"),
            ordered_relation_ids=tuple(reversed(self.item["relation_ids"])),
            order_evidence_refs=("passage:1",),
            annotation_schema_version=2,
        )
        final = replace(final, output_sha256=adjudication_result_sha256(final))
        ordered_packet = replace(packet, adjudication=final)
        path = self.write_rows([self.row(ordered_packet)])
        labels, _ = import_adjudicated_rows(
            graph=self.graph, queue_path=self.queue_path, adjudications_path=path,
        )
        self.assertEqual(labels[0]["annotation_schema_version"], 2)
        self.assertEqual(labels[0]["composition_order"], list(reversed(self.item["relation_ids"])))
        self.assertEqual(labels[0]["composition_order_evidence_ids"], ["e2"])

    def test_rejects_non_adjudicated_packet(self):
        packet = replace(self.packet(), adjudication=None)
        path = self.write_rows([self.row(packet)])
        with self.assertRaisesRegex(NativeAnnotationImportError, "not Gold-eligible"):
            import_adjudicated_rows(
                graph=self.graph, queue_path=self.queue_path, adjudications_path=path,
            )

    def test_rejects_unknown_queue_item(self):
        row = self.row()
        row["review_item_id"] = "not-in-queue"
        path = self.write_rows([row])
        with self.assertRaisesRegex(NativeAnnotationImportError, "unknown queue item"):
            import_adjudicated_rows(
                graph=self.graph, queue_path=self.queue_path, adjudications_path=path,
            )

    def test_rejects_tampered_queue_digest(self):
        queue = dict(self.queue)
        queue["items"] = []
        self.queue_path.write_text(json.dumps(queue), encoding="utf-8")
        path = self.write_rows([])
        with self.assertRaisesRegex(NativeAnnotationImportError, "digest mismatch"):
            import_adjudicated_rows(
                graph=self.graph, queue_path=self.queue_path, adjudications_path=path,
            )



    def test_rejects_review_queue_bound_to_stale_symbol_graph(self):
        changed_symbol = replace(
            self.graph.symbols[0],
            attributes=(("meaning", "changed-after-review"),),
        )
        changed_graph = SymbolGraph(
            self.graph.evidence,
            (changed_symbol, *self.graph.symbols[1:]),
            self.graph.relations,
        )
        path = self.write_rows([self.row()])
        with self.assertRaisesRegex(NativeAnnotationImportError, "does not match the current graph"):
            import_adjudicated_rows(
                graph=changed_graph, queue_path=self.queue_path,
                adjudications_path=path,
            )

    def test_rejects_review_item_snapshot_rehashed_without_matching_item_id(self):
        queue = dict(self.queue)
        queue["items"] = [dict(self.item)]
        queue["items"][0]["symbols"] = [dict(row) for row in self.item["symbols"]]
        queue["items"][0]["symbols"][0]["attributes"] = [["meaning", "tampered"]]
        unsigned = dict(queue)
        unsigned.pop("queue_sha256", None)
        queue["queue_sha256"] = _canonical_digest(unsigned)
        self.queue_path.write_text(json.dumps(queue), encoding="utf-8")
        path = self.write_rows([self.row()])
        with self.assertRaisesRegex(NativeAnnotationImportError, "snapshot digest mismatch"):
            import_adjudicated_rows(
                graph=self.graph, queue_path=self.queue_path,
                adjudications_path=path,
            )


if __name__ == "__main__":
    unittest.main()
