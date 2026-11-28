from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native import EvidenceRef as NativeEvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_admission import (
    NativeGoldAdmissionError, verify_native_gold_admission,
    verify_native_gold_admission_jsonl,
)
from prototype.classiang_native_learning import CompositionLabel
from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.m2_extraction_dataset import (
    AnnotationStatus, AnnotatedExtractionRecord, DatasetSplit, GoldUnitEvidenceSpan,
)
from prototype.m2_extraction_evaluation import ExtractionGoldCase, GoldSemanticUnit
from prototype.observation_contract import UnitKind
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor
from prototype.yixiang_annotation_adjudication import (
    FinalAdjudication, IndependentAnnotation, ReviewPacket, SourceVerification,
)


class NativeGoldAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "m1.sqlite3"
        self.ingestor = SQLiteEvidenceIngestor(self.database)
        self.resolver = SQLiteEvidenceRefResolver(self.database)
        source = "白马，马也。".encode("utf-8")
        result = self.ingestor.ingest(
            "work-mozi", "mozi.txt", io.BytesIO(source), chunk_bytes=64,
        )
        self.assertTrue(result.complete)
        chunk = self.ingestor.get_chunks("work-mozi")[0]
        self.m1_ref = self.resolver.make_reference("work-mozi", chunk.chunk_id)

    def packet(self):
        source = SourceVerification(
            "critical_edition", "mozi-xiaoqu", "critical-edition-1",
            "witness-a", "卷十一/小取/段3", "白马，马也。",
            ("scan:page-11",), ("collator-1",), "影印页与转录逐字核对",
        )
        def annotation(reviewer):
            return IndependentAnnotation(
                reviewer, "accept", "白马属于马类。", "main_text",
                ("category-membership",), (), (), ("predicate-preservation",),
                (), "unknown", ("passage:3",), "依据所引文本与上下文作出标注。",
            )
        final = FinalAdjudication(
            "accept", "adjudicator-c", "经复核原文、异文与两份独立标注，形成最终裁决。",
            ("adjudication:record-1",), "白马属于马类。", "main_text",
            ("structural",), ("category-membership",), (), (), ("predicate-preservation",),
            (), "unknown",
        )
        return ReviewPacket(
            "case-1", "taxonomic_similarity", "work:mozi-xiaoqu",
            source, (annotation("reviewer-a"), annotation("reviewer-b")), final,
        )

    def graph_and_label(self):
        evidence = (
            NativeEvidenceRef("native-e1", "source-1", "family-1", "span:0", "license-1", True),
            NativeEvidenceRef("native-e2", "source-1", "family-1", "span:1", "license-1", True),
        )
        symbols = (
            Symbol("subject", "classical", "entity", (("name", "白马"),), ("native-e1", "native-e2")),
            Symbol("aspect-a", "classical", "concept", (("name", "马"),), ("native-e1",)),
            Symbol("aspect-b", "classical", "concept", (("name", "白"),), ("native-e2",)),
        )
        relations = (
            Relation("relation-1", "has_aspect", (("subject", "subject"), ("aspect", "aspect-a")), ("native-e1",)),
            Relation("relation-2", "has_aspect", (("subject", "subject"), ("aspect", "aspect-b")), ("native-e2",)),
        )
        graph = SymbolGraph(evidence, symbols, relations)
        label = CompositionLabel(
            example_id="example-1", group_id="group-1", source_family="family-1",
            relation_ids=("relation-1", "relation-2"),
            evidence_ids=("native-e1", "native-e2"), label=1, reviewed=True,
            label_basis="human_reviewed_pair", reviewer_id="reviewer-a",
            adjudication_id="adjudicator-c", scope="taxonomic",
            conditions=("unconditional",),
        )
        return graph, label

    def record(self):
        span = GoldUnitEvidenceSpan(
            0, self.m1_ref, 0, len("白马".encode("utf-8")),
            hashlib.sha256("白马".encode("utf-8")).hexdigest(),
        )
        return AnnotatedExtractionRecord(
            ExtractionGoldCase(
                "case-1", "classical", (GoldSemanticUnit(UnitKind.CONCEPT, "concept:horse"),),
            ),
            DatasetSplit.TRAIN,
            ("mozi-xiaoqu", "critical-edition-1", "witness-a"),
            (self.m1_ref,), AnnotationStatus.ADJUDICATED, (span,),
        )

    def test_accepts_only_when_m19_native_and_m1_m2_evidence_converge(self):
        graph, label = self.graph_and_label()
        m19_map = {
            key: self.m1_ref
            for key in ("scan:page-11", "passage:3", "adjudication:record-1")
        }
        native_map = {"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)}
        receipt = verify_native_gold_admission(
            packet=self.packet(), record=self.record(), graph=graph, label=label,
            resolver=self.resolver, m19_reference_map=m19_map,
            native_evidence_map=native_map, expected_split=DatasetSplit.TRAIN,
        )
        self.assertEqual(receipt.case_id, "case-1")
        self.assertEqual(receipt.verified_span_count, 1)
        self.assertEqual(receipt.m1_reference_count, 1)
        self.assertEqual(len(receipt.m2_verification_sha256), 64)

    def test_rejects_missing_m19_to_m1_mapping(self):
        graph, label = self.graph_and_label()
        with self.assertRaisesRegex(NativeGoldAdmissionError, "M19 evidence references"):
            verify_native_gold_admission(
                packet=self.packet(), record=self.record(), graph=graph, label=label,
                resolver=self.resolver, m19_reference_map={},
                native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )

    def test_rejects_missing_native_evidence_mapping(self):
        graph, label = self.graph_and_label()
        with self.assertRaisesRegex(NativeGoldAdmissionError, "native graph evidence"):
            verify_native_gold_admission(
                packet=self.packet(), record=self.record(), graph=graph, label=label,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={"native-e1": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )

    def test_requires_m1_mapping_for_every_selected_relation_evidence(self):
        graph, label = self.graph_and_label()
        # Keep the pair-level label internally valid, but omit the M1 mapping
        # for evidence carried by the second selected relation.
        partial = replace(label, evidence_ids=("native-e1", "native-e2"))
        with self.assertRaisesRegex(NativeGoldAdmissionError, "native graph evidence"):
            verify_native_gold_admission(
                packet=self.packet(), record=self.record(), graph=graph, label=partial,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={"native-e1": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )
    def test_rejects_m1_ref_not_bound_to_an_m2_span(self):
        graph, label = self.graph_and_label()
        m19_map = {
            key: self.m1_ref
            for key in ("scan:page-11", "passage:3", "adjudication:record-1")
        }
        native_map = {"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)}
        # The exact M1 bytes are checked by the real SQLite resolver in the
        # successful test; this case removes all span anchors at DTO creation.
        with self.assertRaises(ValueError):
            AnnotatedExtractionRecord(
                self.record().case, DatasetSplit.TRAIN,
                self.record().source_lineage_ids, (self.m1_ref,),
                AnnotationStatus.ADJUDICATED, (),
            )

    def test_jsonl_loader_reconstructs_typed_m19_m2_and_resolves_real_m1(self):
        graph, label = self.graph_and_label()
        bundle = {
            "example_id": label.example_id,
            "m19": asdict(self.packet()),
            "m19_reference_map": {
                key: asdict(self.m1_ref)
                for key in ("scan:page-11", "passage:3", "adjudication:record-1")
            },
            "native_evidence_map": {
                "native-e1": [asdict(self.m1_ref)],
                "native-e2": [asdict(self.m1_ref)],
            },
            "m2": asdict(self.record()),
        }
        path = Path(self.temp.name) / "admission.jsonl"
        path.write_text(json.dumps(bundle, ensure_ascii=False) + "\n", encoding="utf-8")
        receipts = verify_native_gold_admission_jsonl(
            graph=graph, labels=(label,), admission_path=path,
            m1_database=self.database, expected_split=DatasetSplit.TRAIN,
        )
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0].example_id, label.example_id)

    def ordered_packet_and_label(self):
        graph, label = self.graph_and_label()
        packet = self.packet()
        final = replace(
            packet.adjudication,
            ordered_relation_ids=("relation-1", "relation-2"),
            order_evidence_refs=("adjudication:record-1",),
            annotation_schema_version=2,
        )
        packet = replace(packet, adjudication=final)
        label = replace(
            label, annotation_schema_version=2,
            composition_order=("relation-1", "relation-2"),
            composition_order_evidence_ids=("native-e1", "native-e2"),
        )
        return graph, label, packet

    def test_accepts_schema_v2_only_when_m19_order_and_evidence_match_native_label(self):
        graph, label, packet = self.ordered_packet_and_label()
        receipt = verify_native_gold_admission(
            packet=packet, record=self.record(), graph=graph, label=label,
            resolver=self.resolver,
            m19_reference_map={
                key: self.m1_ref
                for key in ("scan:page-11", "passage:3", "adjudication:record-1")
            },
            native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
            expected_split=DatasetSplit.TRAIN,
        )
        self.assertEqual(receipt.native_evidence_ids, ("native-e1", "native-e2"))

    def test_rejects_schema_v2_relation_order_tampering_after_import(self):
        graph, label, packet = self.ordered_packet_and_label()
        tampered = replace(label, composition_order=("relation-2", "relation-1"))
        with self.assertRaisesRegex(NativeGoldAdmissionError, "differs from the final M19"):
            verify_native_gold_admission(
                packet=packet, record=self.record(), graph=graph, label=tampered,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )

    def test_rejects_schema_v2_order_evidence_mapping_tampering(self):
        graph, label, packet = self.ordered_packet_and_label()
        tampered = replace(label, composition_order_evidence_ids=("native-e1",))
        with self.assertRaisesRegex(NativeGoldAdmissionError, "evidence IDs differ"):
            verify_native_gold_admission(
                packet=packet, record=self.record(), graph=graph, label=tampered,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )

    def test_m19_abstention_is_preserved_as_reviewed_unknown(self):
        graph, label = self.graph_and_label()
        unknown = CompositionLabel(**{**label.__dict__, "label": 2})
        packet = self.packet()
        final = replace(
            packet.adjudication, decision="abstain",
            rationale="原文上下文不足以确定该关系是否成立，保留未决状态。",
            shared_basis=(),
        )
        packet = replace(packet, adjudication=final)
        refs = {
            key: self.m1_ref
            for key in ("scan:page-11", "passage:3", "adjudication:record-1")
        }
        receipt = verify_native_gold_admission(
            packet=packet, record=self.record(), graph=graph, label=unknown,
            resolver=self.resolver, m19_reference_map=refs,
            native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
            expected_split=DatasetSplit.TRAIN,
        )
        self.assertEqual(receipt.example_id, label.example_id)
    def test_rejects_label_conflicting_with_final_adjudication(self):
        graph, label = self.graph_and_label()
        rejected = CompositionLabel(
            **{**label.__dict__, "label": 0},
        )
        with self.assertRaisesRegex(NativeGoldAdmissionError, "conflicts"):
            verify_native_gold_admission(
                packet=self.packet(), record=self.record(), graph=graph, label=rejected,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={"native-e1": (self.m1_ref,), "native-e2": (self.m1_ref,)},
                expected_split=DatasetSplit.TRAIN,
            )


if __name__ == "__main__":
    unittest.main()
