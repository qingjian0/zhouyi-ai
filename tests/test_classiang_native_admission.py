from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prototype.classiang_native import EvidenceRef as NativeEvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_admission import (
    NativeGoldAdmissionError, assert_native_gold_split_disjoint,
    verify_native_gold_admission, verify_native_gold_admission_jsonl,
)
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_graph_artifact import build_graph_artifact_metadata
from prototype.classiang_native_operator_model import (
    NativeRelationalCompositionModel, train_verified_native_model,
)
from prototype.classiang_native_gold_eval import preflight_native_gold
from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.m2_extraction_dataset import (
    AnnotationStatus, AnnotatedExtractionRecord, DatasetSplit, GoldUnitEvidenceSpan,
)
from prototype.m2_extraction_evaluation import ExtractionGoldCase, GoldSemanticUnit
from prototype.observation_contract import UnitKind
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor
from prototype.yixiang_annotation_adjudication import (
    FinalAdjudication, IndependentAnnotation, ReviewPacket, SourceVerification,
    annotation_result_sha256, adjudication_result_sha256,
    m19_review_input_sha256, m19_adjudication_input_sha256, m19_packet_sha256,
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

    def write_structural_rights_receipts(self, path, rows, manifest_sha256):
        required = {}
        for bundle in rows:
            record = bundle["m2"]
            lineage = tuple(record["source_lineage_ids"])
            for reference in record["evidence_refs"]:
                document_id = reference["document_id"]
                expected = (
                    reference["source_version"],
                    lineage,
                )
                previous = required.setdefault(document_id, expected)
                if previous != expected:
                    raise AssertionError("test fixture contains inconsistent M1 document lineage")
        receipts = []
        for index, (document_id, (source_version, lineage)) in enumerate(sorted(required.items()), 1):
            receipts.append({
                "schema_version": 1,
                "receipt_id": f"test-structural-rights-{index}",
                "document_id": document_id,
                "source_version": source_version,
                "source_lineage": list(lineage),
                "object_kind": "project_transcription",
                "object_id": f"fixture-transcription-{document_id}",
                "textual_layer": "received-base-text-only",
                "license_id": "CC0-1.0",
                "decision": "approved",
                "allowed_uses": ["native_structural_model_training"],
                "rights_basis": "Test-only source-specific training rights fixture",
                "evidence_uris": [f"https://example.org/test-rights/{document_id}"],
                "reviewer_ids": ["ai:provider:model:rights-reviewer-a", "ai:provider:model:rights-reviewer-b"],
                "adjudicator_id": "ai:provider:model:rights-adjudicator-c",
                "reviewed_at": "2026-11-29T00:00:00Z",
                "expires_at": None,
                "revoked_at": None,
                "noncommercial_only": False,
            })
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in receipts),
            encoding="utf-8",
        )
        return receipts

    def packet(self):
        source = SourceVerification(
            "critical_edition", "mozi-xiaoqu", "critical-edition-1",
            "witness-a", "卷十一/小取/段3", "白马，马也。",
            ("scan:page-11",), ("collator-1",), "来源文本已核验",
        )
        base = ReviewPacket("case-1", "taxonomic_similarity", "work:mozi-xiaoqu", source, (), None)
        input_digest = m19_review_input_sha256(base)

        def annotation(reviewer, index):
            value = IndependentAnnotation(
                reviewer, "accept", "白马属于马类。", "main_text",
                ("category-membership",), (), (), ("predicate-preservation",),
                (), "unknown", ("passage:3",), "AI 独立评议原文与上下文。",
                "ai_system", "openai", f"gpt-6-native-{index}", "v1",
                f"native-admission-review-{index}", "a" * 64, input_digest,
                "0" * 64, "2026-12-01T06:00:00Z", False,
            )
            return replace(value, output_sha256=annotation_result_sha256(value))

        annotations = (annotation("reviewer-a", 1), annotation("reviewer-b", 2))
        reviewed = ReviewPacket("case-1", "taxonomic_similarity", "work:mozi-xiaoqu", source, annotations, None)
        adjudication_input = m19_adjudication_input_sha256(reviewed)
        final = FinalAdjudication(
            "accept", "adjudicator-c", "AI 裁决核对两份盲审结果、原文与异文。",
            ("adjudication:record-1",), "白马属于马类。", "main_text",
            ("structural",), ("category-membership",), (), (), ("predicate-preservation",),
            (), "unknown", "ai_system", "openai", "gpt-6-native-adjudicator",
            "v1", "native-admission-adjudication", "b" * 64, adjudication_input,
            "0" * 64, "2026-12-01T06:05:00Z", True,
        )
        final = replace(final, output_sha256=adjudication_result_sha256(final))
        return replace(reviewed, adjudication=final)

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
        packet = self.packet()
        label = CompositionLabel(
            example_id="example-1", group_id="group-1", source_family="family-1",
            relation_ids=("relation-1", "relation-2"),
            evidence_ids=("native-e1", "native-e2"), label=1, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-a",
            adjudication_id="adjudicator-c",
            reviewer_ids=("reviewer-a", "reviewer-b"),
            ai_review_provenance_sha256=m19_packet_sha256(packet),
            scope="taxonomic", conditions=("unconditional",),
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
        final = replace(final, output_sha256=adjudication_result_sha256(final))
        packet = replace(packet, adjudication=final)
        label = replace(
            label, annotation_schema_version=2,
            composition_order=("relation-1", "relation-2"),
            composition_order_evidence_ids=("native-e1", "native-e2"),
            ai_review_provenance_sha256=m19_packet_sha256(packet),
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
        packet = self.packet()
        final = replace(
            packet.adjudication, decision="abstain",
            rationale="原文上下文不足以确定该关系是否成立，保留未决状态。",
            shared_basis=(),
        )
        final = replace(final, output_sha256=adjudication_result_sha256(final))
        packet = replace(packet, adjudication=final)
        unknown = replace(
            label, label=2,
            ai_review_provenance_sha256=m19_packet_sha256(packet),
        )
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



    def test_verified_m19_m1_m2_training_pipeline_writes_checkpoint_and_report(self):
        token = "白马".encode("utf-8")
        evidence = []
        symbols = []
        relations = []
        labels_by_split = {"train": [], "validation": [], "test": []}
        admission_by_split = {"train": [], "validation": [], "test": []}

        def add_pair(prefix, family, split, label_value, pair_number):
            relation_ids = (f"{prefix}-r1", f"{prefix}-r2")
            evidence_ids = (f"{prefix}-e1", f"{prefix}-e2")
            shared_symbol = f"{prefix}-shared"
            left_symbol = f"{prefix}-left"
            right_symbol = f"{prefix}-right"
            work_id = f"work-{prefix}"
            edition_id = f"edition-{prefix}"
            witness_id = f"witness-{prefix}"
            case_id = f"case-{prefix}"
            reviewer_ids = ("reviewer-a", "reviewer-b")
            scan_ref = f"scan:{prefix}"
            passage_ref = f"passage:{prefix}"
            adjudication_ref = f"adjudication:{prefix}"
            order_ref = f"order:{prefix}"

            evidence.extend((
                NativeEvidenceRef(evidence_ids[0], work_id, family, "span:0", "fixture-license", True),
                NativeEvidenceRef(evidence_ids[1], work_id, family, "span:1", "fixture-license", True),
            ))
            symbols.extend((
                Symbol(shared_symbol, "classical", "entity", (("kind", "shared"),), evidence_ids),
                Symbol(left_symbol, "classical", "entity", (("kind", "input"),), (evidence_ids[0],)),
                Symbol(right_symbol, "classical", "entity", (("kind", "output"),), (evidence_ids[1],)),
            ))
            relations.extend((
                Relation(relation_ids[0], "initiates",
                         (("agent", shared_symbol), ("patient", left_symbol)),
                         (evidence_ids[0],)),
                Relation(relation_ids[1], "transforms",
                         (("source", shared_symbol), ("target", right_symbol)),
                         (evidence_ids[1],)),
            ))

            text_bytes = "白马，马也。".encode("utf-8")
            ingest_result = self.ingestor.ingest(
                work_id, f"{prefix}.txt", io.BytesIO(text_bytes), chunk_bytes=64,
            )
            self.assertTrue(ingest_result.complete)
            chunk = self.ingestor.get_chunks(work_id)[0]
            m1_ref = self.resolver.make_reference(work_id, chunk.chunk_id)

            decision = "accept" if label_value == 1 else "reject"
            claim = f"关系组合案例 {prefix} 在限定范围内的判定。"
            shared_basis = ("共享角色保持且转换关系在本例成立",) if label_value == 1 else ()
            non_shared_basis = () if label_value == 1 else ("指定关系不满足裁定的组合条件",)

            source = SourceVerification(
                "critical_edition", work_id, edition_id, witness_id,
                "卷一/白马条", "白马，马也。",
                (scan_ref,), ("collator-a",), "测试夹具：转录逐字绑定到 M1/M2 证据。",
            )
            base_packet = ReviewPacket(
                case_id, "structural_similarity", f"group-{prefix}",
                source, (), None,
            )
            input_digest = m19_review_input_sha256(base_packet)
            annotations = []
            for reviewer_index, reviewer_id in enumerate(reviewer_ids, 1):
                annotation = IndependentAnnotation(
                    reviewer_id, decision, claim, "main_text",
                    shared_basis, non_shared_basis, (), ("role-preservation",), (),
                    "unknown", (passage_ref,),
                    "测试夹具的 AI 盲审依据与范围均已明确。",
                    "ai_system", "openai", f"gpt-6-native-{reviewer_index}",
                    "v1", f"native-pipeline-{prefix}-review-{reviewer_index}",
                    "a" * 64, input_digest, "0" * 64,
                    "2026-12-01T06:00:00Z", False,
                )
                annotation = replace(
                    annotation, output_sha256=annotation_result_sha256(annotation),
                )
                annotations.append(annotation)
            annotations = tuple(annotations)
            reviewed_packet = ReviewPacket(
                case_id, "structural_similarity", f"group-{prefix}",
                source, annotations, None,
            )
            adjudication_input = m19_adjudication_input_sha256(reviewed_packet)
            adjudication = FinalAdjudication(
                decision=decision,
                adjudicator_id="adjudicator-c",
                rationale="测试夹具中 AI 最终裁定及证据映射已明确。",
                evidence_refs=(adjudication_ref, order_ref, passage_ref),
                claim=claim,
                text_layer="main_text",
                relation_families=("structural",),
                shared_basis=shared_basis,
                non_shared_basis=non_shared_basis,
                scope_conditions=(),
                required_invariants=("role-preservation",),
                known_counterexamples=(),
                causal_status="unknown",
                adjudicator_type="ai_system",
                model_provider="openai",
                model_id="gpt-6-native-adjudicator",
                model_version="v1",
                invocation_id=f"native-pipeline-{prefix}-adjudication",
                prompt_sha256="b" * 64,
                input_sha256=adjudication_input,
                output_sha256="0" * 64,
                reviewed_at="2026-12-01T06:05:00Z",
                prior_reviews_visible=True,
                ordered_relation_ids=relation_ids,
                order_evidence_refs=(order_ref,),
                annotation_schema_version=2,
            )
            adjudication = replace(
                adjudication, output_sha256=adjudication_result_sha256(adjudication),
            )
            packet = replace(reviewed_packet, adjudication=adjudication)

            span = GoldUnitEvidenceSpan(
                0, m1_ref, 0, len(token), hashlib.sha256(token).hexdigest(),
            )
            record = AnnotatedExtractionRecord(
                ExtractionGoldCase(
                    case_id, "classical",
                    (GoldSemanticUnit(UnitKind.CONCEPT, "concept:white-horse"),),
                ),
                {"train": DatasetSplit.TRAIN, "validation": DatasetSplit.VALIDATION, "test": DatasetSplit.TEST}[split],
                (work_id, edition_id, witness_id),
                (m1_ref,), AnnotationStatus.ADJUDICATED, (span,),
            )
            label = CompositionLabel(
                example_id=f"example-{prefix}", group_id=f"group-{prefix}",
                source_family=family, relation_ids=relation_ids,
                evidence_ids=evidence_ids, label=label_value, reviewed=True,
                label_basis="ai_reviewed_pair", reviewer_id="reviewer-a",
                adjudication_id="adjudicator-c",
                reviewer_ids=tuple(reviewer_ids),
                ai_review_provenance_sha256=m19_packet_sha256(packet),
                scope=claim,
                conditions=("unconditional",), annotation_schema_version=2,
                composition_order=relation_ids,
                composition_order_evidence_ids=evidence_ids,
            )
            m19_map = {
                ref: asdict(m1_ref)
                for ref in (scan_ref, passage_ref, adjudication_ref, order_ref)
            }
            native_map = {
                native_id: [asdict(m1_ref)] for native_id in evidence_ids
            }
            labels_by_split[split].append(asdict(label))
            admission_by_split[split].append({
                "example_id": label.example_id,
                "m19": asdict(packet),
                "m19_reference_map": m19_map,
                "native_evidence_map": native_map,
                "m2": asdict(record),
            })

        # Two independently admitted train cases provide both explicit classes.
        add_pair("train-positive", "family-train", "train", 1, 1)
        add_pair("train-negative", "family-train", "train", 0, 2)
        # Calibration and locked test use distinct families, cases, lineages, and M1 documents.
        add_pair("validation-positive", "family-validation", "validation", 1, 3)
        add_pair("test-positive", "family-test", "test", 1, 4)

        graph = SymbolGraph(
            tuple(row for row in evidence if row.source_family != "family-test"),
            tuple(row for row in symbols if row.evidence_ids[0].startswith(("train-positive", "train-negative", "validation-positive"))),
            tuple(row for row in relations if row.evidence_ids[0].startswith(("train-positive", "train-negative", "validation-positive"))),
        )
        test_graph = SymbolGraph(
            tuple(row for row in evidence if row.source_family == "family-test"),
            tuple(row for row in symbols if row.evidence_ids[0].startswith("test-positive")),
            tuple(row for row in relations if row.evidence_ids[0].startswith("test-positive")),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph_path = root / "train-validation-graph.json"
            test_graph_path = root / "locked-test-graph.json"
            train_labels_path = root / "train.jsonl"
            validation_labels_path = root / "validation.jsonl"
            test_labels_path = root / "test.jsonl"
            train_admission_path = root / "train-admission.jsonl"
            validation_admission_path = root / "validation-admission.jsonl"
            test_admission_path = root / "test-admission.jsonl"
            train_rights_path = root / "train-rights.jsonl"
            validation_rights_path = root / "validation-rights.jsonl"
            test_rights_path = root / "test-rights.jsonl"
            checkpoint_path = root / "native-model.json"
            report_path = root / "training-report.json"
            manifest_sha256 = hashlib.sha256(b"native-gold-fixture-manifest").hexdigest()
            train_validation_payload = asdict(graph)
            train_validation_payload["artifact_metadata"] = build_graph_artifact_metadata(
                role="train_validation", graph_only=False,
                manifest_sha256=manifest_sha256,
                source_dataset_sha256={
                    "train": hashlib.sha256(b"native-train-source-data").hexdigest(),
                    "dev": hashlib.sha256(b"native-dev-source-data").hexdigest(),
                },
            )
            test_payload = asdict(test_graph)
            test_payload["artifact_metadata"] = build_graph_artifact_metadata(
                role="locked_test", graph_only=True,
                manifest_sha256=manifest_sha256,
                source_dataset_sha256={
                    "locked_test": hashlib.sha256(b"native-test-source-data").hexdigest(),
                },
            )
            graph_path.write_text(json.dumps(train_validation_payload, ensure_ascii=False), encoding="utf-8")
            test_graph_path.write_text(json.dumps(test_payload, ensure_ascii=False), encoding="utf-8")
            for path, rows in (
                (train_labels_path, labels_by_split["train"]),
                (validation_labels_path, labels_by_split["validation"]),
                (test_labels_path, labels_by_split["test"]),
                (train_admission_path, admission_by_split["train"]),
                (validation_admission_path, admission_by_split["validation"]),
                (test_admission_path, admission_by_split["test"]),
            ):
                path.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8",
                )
            self.write_structural_rights_receipts(
                train_rights_path, admission_by_split["train"], manifest_sha256,
            )
            self.write_structural_rights_receipts(
                validation_rights_path, admission_by_split["validation"], manifest_sha256,
            )
            self.write_structural_rights_receipts(
                test_rights_path, admission_by_split["test"], manifest_sha256,
            )
            original_open = Path.open
            protected_test_paths = {
                test_graph_path.resolve(), test_labels_path.resolve(), test_admission_path.resolve(),
            }

            def trainer_process_read_guard(path, mode="r", *args, **kwargs):
                if path.resolve() in protected_test_paths and "r" in mode:
                    raise AssertionError("training process must not open locked-test files")
                return original_open(path, mode, *args, **kwargs)

            with patch.object(Path, "open", trainer_process_read_guard):
                report = train_verified_native_model(
                    graph_path=graph_path,
                    test_graph_path=test_graph_path,
                    train_labels_path=train_labels_path,
                    validation_labels_path=validation_labels_path,
                    test_labels_path=test_labels_path,
                    train_admission_path=train_admission_path,
                    validation_admission_path=validation_admission_path,
                    test_admission_path=test_admission_path,
                    train_rights_receipts_path=train_rights_path,
                    validation_rights_receipts_path=validation_rights_path,
                    test_rights_receipts_path=test_rights_path,
                    m1_database=self.database,
                    checkpoint_path=checkpoint_path,
                    report_path=report_path,
                    dimension=8, epochs=4, learning_rate=0.02, seed=19,
                )
            restored = NativeRelationalCompositionModel.load(checkpoint_path)
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["train_examples"], 2)
        self.assertEqual(report["calibration_examples"], 1)
        self.assertEqual(report["test_examples"], 1)
        self.assertEqual(report["train_gold_classes"], [0, 1])
        self.assertEqual(report["calibration_gold_classes"], [1])
        self.assertEqual(report["test_gold_classes"], [1])
        self.assertTrue(report["source_family_splits_disjoint"])
        self.assertTrue(report["group_splits_disjoint"])
        self.assertFalse(report["locked_test_loaded_by_training_process"])
        self.assertFalse(report["locked_test_graph_loaded_by_training_process"])
        self.assertTrue(report["train_validation_test_graphs_disjoint"])
        self.assertIn("test_graph_sha256", report)
        self.assertNotEqual(report["graph_sha256"], report["test_graph_sha256"])
        self.assertEqual(report["test_evaluator_process"], "prototype.classiang_native_gold_eval evaluate")
        self.assertEqual(report["preflight"]["process"], "prototype.classiang_native_gold_eval preflight")
        self.assertEqual(restored.trained_examples, 2)
        self.assertEqual(restored.epochs, 4)
        self.assertEqual(saved_report["checkpoint_sha256"], report["checkpoint_sha256"])
        self.assertEqual(report["test_abstention_count"] + sum(
            sum(row.values()) for row in report["test_selective_confusion_matrix"].values()
        ), 1)
        self.assertEqual(sum(
            sum(row.values()) for row in report["test_confusion_matrix"].values()
        ), 1)


    def test_native_preflight_rejects_same_or_hardlinked_train_and_test_graphs(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_graph = root / "train-validation-graph.json"
            train_graph.write_text("{}", encoding="utf-8")
            hardlinked_test_graph = root / "locked-test-graph.json"
            os.link(train_graph, hardlinked_test_graph)
            for test_graph in (train_graph, hardlinked_test_graph):
                with self.subTest(test_graph=test_graph.name):
                    with patch(
                        "prototype.classiang_native_gold_eval.verify_training_rights_for_admission_file",
                        side_effect=lambda **kwargs: {
                            "required_use": kwargs["required_use"],
                            "rights_file_sha256": "a" * 64,
                            "admission_file_sha256": "b" * 64,
                            "receipt_ids": ["test-rights"],
                            "m1_document_count": 1,
                        },
                    ), self.assertRaisesRegex(ValueError, "must be separate|must not alias"):
                        preflight_native_gold(
                            graph_path=train_graph,
                            test_graph_path=test_graph,
                            train_labels_path=root / "train.jsonl",
                            validation_labels_path=root / "validation.jsonl",
                            test_labels_path=root / "test.jsonl",
                            train_admission_path=root / "train-admission.jsonl",
                            validation_admission_path=root / "validation-admission.jsonl",
                            test_admission_path=root / "test-admission.jsonl",
                            train_rights_receipts_path=root / "train-rights.jsonl",
                            validation_rights_receipts_path=root / "validation-rights.jsonl",
                            test_rights_receipts_path=root / "test-rights.jsonl",
                            m1_database=root / "m1.sqlite3",
                        )

    def test_three_way_split_guard_rejects_train_test_m1_document_reuse(self):
        base = self.record()
        validation_ref = replace(self.m1_ref, document_id="validation-document")
        validation = replace(
            base,
            case=ExtractionGoldCase("case-validation", "classical", base.case.expected_units),
            split=DatasetSplit.VALIDATION,
            source_lineage_ids=("work-validation", "edition-validation", "witness-validation"),
            evidence_refs=(validation_ref,),
            gold_evidence_spans=(
                replace(base.gold_evidence_spans[0], evidence_ref=validation_ref),
            ),
        )
        locked_test = replace(
            base,
            case=ExtractionGoldCase("case-test", "classical", base.case.expected_units),
            split=DatasetSplit.TEST,
            source_lineage_ids=("work-test", "edition-test", "witness-test"),
        )

        paths = {
            "train": self.database.parent / "train-admission.jsonl",
            "validation": self.database.parent / "validation-admission.jsonl",
            "test": self.database.parent / "test-admission.jsonl",
        }
        for name, record in (("train", base), ("validation", validation), ("test", locked_test)):
            paths[name].write_text(
                json.dumps({"example_id": f"example-{name}", "m2": asdict(record)}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

        with self.assertRaisesRegex(NativeGoldAdmissionError, "M1 evidence documents leak across train/test"):
            assert_native_gold_split_disjoint(
                paths["train"], paths["validation"], paths["test"],
            )


    def test_requires_m1_mapping_for_evidence_carried_by_selected_symbols(self):
        graph, label = self.graph_and_label()
        extra = NativeEvidenceRef(
            "native-e3", "source-1", "family-1", "span:2", "license-1", True,
        )
        subject = replace(
            graph.symbols[0],
            evidence_ids=("native-e1", "native-e2", "native-e3"),
        )
        graph = SymbolGraph(
            evidence=graph.evidence + (extra,),
            symbols=(subject, *graph.symbols[1:]),
            relations=graph.relations,
        )
        with self.assertRaisesRegex(NativeGoldAdmissionError, "native graph evidence"):
            verify_native_gold_admission(
                packet=self.packet(), record=self.record(), graph=graph, label=label,
                resolver=self.resolver,
                m19_reference_map={
                    key: self.m1_ref
                    for key in ("scan:page-11", "passage:3", "adjudication:record-1")
                },
                native_evidence_map={
                    "native-e1": (self.m1_ref,),
                    "native-e2": (self.m1_ref,),
                },
                expected_split=DatasetSplit.TRAIN,
            )


if __name__ == "__main__":
    unittest.main()
