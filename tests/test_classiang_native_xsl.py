"""Tests for the evidence-grounded Xiang–Shu–Li state contract."""
from __future__ import annotations

import unittest

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_xsl import (
    NumericObservation,
    PrincipleOperator,
    XSLFrame,
    validate_xsl_frames,
)


class NativeXSLContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = SymbolGraph(
            evidence=(
                EvidenceRef(
                    evidence_id="e1",
                    source_id="source-1",
                    source_family="family-1",
                    locator="chapter/line-1",
                    license_id="CC0-1.0",
                    reviewed=True,
                ),
            ),
            symbols=(
                Symbol(
                    symbol_id="s1",
                    domain="hydrology",
                    symbol_type="water-level",
                    attributes=(("location", "upstream"),),
                    evidence_ids=("e1",),
                ),
                Symbol(
                    symbol_id="s2",
                    domain="hydrology",
                    symbol_type="river-flow",
                    attributes=(("location", "upstream"),),
                    evidence_ids=("e1",),
                ),
            ),
            relations=(
                Relation(
                    relation_id="r1",
                    relation_type="measured_at",
                    roles=(("subject", "s1"), ("object", "s2")),
                    evidence_ids=("e1",),
                ),
            ),
        )
        self.q1 = NumericObservation(
            quantity_id="q1",
            subject_symbol_id="s1",
            predicate="water-level",
            magnitude="12.50",
            unit="m",
            dimension=(1, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("e1",),
            lower_bound="12.40",
            upper_bound="12.60",
            confidence=0.95,
            time_index="t0",
        )
        self.q2 = NumericObservation(
            quantity_id="q2",
            subject_symbol_id="s2",
            predicate="flow-rate",
            magnitude="3.2",
            unit="m3/s",
            dimension=(3, 0, -1, 0, 0, 0, 0),
            kind="estimated",
            evidence_ids=("e1",),
            confidence=0.8,
            time_index="t0",
            derivation_operator_id="li1",
        )
        self.rule = PrincipleOperator(
            operator_id="li1",
            operator_kind="bounded_flow_estimator",
            input_symbol_ids=("s1", "s2"),
            input_quantity_ids=("q1",),
            input_relation_ids=("r1",),
            output_symbol_ids=("s2",),
            output_quantity_ids=("q2",),
            output_relation_ids=("r1",),
            preconditions=("same_catchment", "known_time_window"),
            postconditions=("flow_rate_estimate_is_bounded",),
            scope="the stated upstream observation window",
            evidence_ids=("e1",),
            status="hypothesis",
        )

    def make_frame(self, **overrides) -> XSLFrame:
        values = {
            "frame_id": "frame-1",
            "graph": self.graph,
            "quantities": (self.q1, self.q2),
            "principles": (self.rule,),
        }
        values.update(overrides)
        return XSLFrame(**values)

    def test_complete_triad_validates(self) -> None:
        frame = self.make_frame()
        frame.validate(require_complete_triad=True)
        self.assertEqual(
            frame.coverage(),
            {
                "xiang_symbols": 2,
                "xiang_relations": 1,
                "shu_quantities": 2,
                "li_operators": 1,
                "complete_triad": True,
            },
        )

    def test_missing_shu_or_li_is_allowed_for_partial_observation(self) -> None:
        frame = self.make_frame(quantities=(), principles=())
        frame.validate()
        with self.assertRaisesRegex(ValueError, "complete Xiang"):
            frame.validate(require_complete_triad=True)

    def test_unknown_subject_symbol_is_rejected(self) -> None:
        bad = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="missing",
            predicate="height",
            magnitude="1",
            unit="m",
            dimension=(1, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "unknown subject symbol"):
            self.make_frame(quantities=(bad, self.q2)).validate()

    def test_nan_and_infinity_are_rejected(self) -> None:
        for magnitude in ("NaN", "Infinity", "-Infinity"):
            bad = NumericObservation(
                quantity_id="q-bad",
                subject_symbol_id="s1",
                predicate="height",
                magnitude=magnitude,
                unit="m",
                dimension=(1, 0, 0, 0, 0, 0, 0),
                kind="measured",
                evidence_ids=("e1",),
            )
            with self.subTest(magnitude=magnitude), self.assertRaisesRegex(ValueError, "finite"):
                self.make_frame(quantities=(bad,)).validate()

    def test_decimal_string_must_not_be_implicitly_rounded(self) -> None:
        bad = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="height",
            magnitude=" 1.0 ",
            unit="m",
            dimension=(1, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "canonical decimal"):
            self.make_frame(quantities=(bad,)).validate()

    def test_dimension_requires_seven_non_boolean_integer_exponents(self) -> None:
        short = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="height",
            magnitude="1",
            unit="m",
            dimension=(1, 0),
            kind="measured",
            evidence_ids=("e1",),
        )
        boolean_exponent = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="height",
            magnitude="1",
            unit="m",
            dimension=(True, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("e1",),
        )
        for bad in (short, boolean_exponent):
            with self.subTest(dimension=bad.dimension), self.assertRaisesRegex(ValueError, "exponents"):
                self.make_frame(quantities=(bad,)).validate()

    def test_uncertainty_interval_must_contain_value(self) -> None:
        bad = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="height",
            magnitude="12",
            unit="m",
            dimension=(1, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("e1",),
            lower_bound="13",
            upper_bound="14",
        )
        with self.assertRaisesRegex(ValueError, "inside an ordered"):
            self.make_frame(quantities=(bad,)).validate()

    def test_probability_is_bounded_and_dimensionless(self) -> None:
        bad = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="event-probability",
            magnitude="1.2",
            unit="1",
            dimension=(0, 0, 0, 0, 0, 0, 0),
            kind="probability",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "within"):
            self.make_frame(quantities=(bad,)).validate()

    def test_count_and_ordinal_values_must_be_integral(self) -> None:
        for kind in ("count", "ordinal"):
            bad = NumericObservation(
                quantity_id="q-bad",
                subject_symbol_id="s1",
                predicate="rank",
                magnitude="2.5",
                unit="1",
                dimension=(0, 0, 0, 0, 0, 0, 0),
                kind=kind,
                evidence_ids=("e1",),
            )
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "integral"):
                self.make_frame(quantities=(bad,)).validate()

    def test_evidence_must_exist_in_symbol_graph(self) -> None:
        bad = NumericObservation(
            quantity_id="q-bad",
            subject_symbol_id="s1",
            predicate="height",
            magnitude="1",
            unit="m",
            dimension=(1, 0, 0, 0, 0, 0, 0),
            kind="measured",
            evidence_ids=("missing-evidence",),
        )
        with self.assertRaisesRegex(ValueError, "unknown evidence"):
            self.make_frame(quantities=(bad,)).validate()

    def test_operator_must_reference_known_quantities_and_relations(self) -> None:
        bad = PrincipleOperator(
            operator_id="li1",
            operator_kind="rule",
            input_symbol_ids=("s1",),
            input_quantity_ids=("missing-q",),
            input_relation_ids=("r1",),
            output_symbol_ids=("s2",),
            output_quantity_ids=("q2",),
            output_relation_ids=("r1",),
            preconditions=("condition",),
            postconditions=("effect",),
            scope="bounded scope",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "unknown quantity"):
            self.make_frame(principles=(bad,)).validate()

    def test_operator_requires_inputs_outputs_and_preconditions(self) -> None:
        no_inputs = PrincipleOperator(
            operator_id="li1",
            operator_kind="rule",
            input_symbol_ids=(),
            input_quantity_ids=(),
            input_relation_ids=(),
            output_symbol_ids=("s2",),
            output_quantity_ids=("q2",),
            output_relation_ids=("r1",),
            preconditions=("condition",),
            postconditions=("effect",),
            scope="bounded scope",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "at least one input"):
            self.make_frame(principles=(no_inputs,)).validate()

    def test_ordered_operator_requires_explicit_order_evidence(self) -> None:
        unordered_evidence = PrincipleOperator(
            operator_id="li1",
            operator_kind="rule",
            input_symbol_ids=("s1",),
            input_quantity_ids=("q1",),
            input_relation_ids=("r1",),
            output_symbol_ids=("s2",),
            output_quantity_ids=("q2",),
            output_relation_ids=("r1",),
            preconditions=("condition",),
            postconditions=("effect",),
            scope="bounded scope",
            evidence_ids=("e1",),
            sequence_index=0,
        )
        with self.assertRaisesRegex(ValueError, "order evidence"):
            self.make_frame(principles=(unordered_evidence,)).validate()

    def test_derived_quantity_must_be_declared_as_operator_output(self) -> None:
        wrong_rule = PrincipleOperator(
            operator_id="li1",
            operator_kind="rule",
            input_symbol_ids=("s1",),
            input_quantity_ids=("q1",),
            input_relation_ids=("r1",),
            output_symbol_ids=("s2",),
            output_quantity_ids=(),
            output_relation_ids=("r1",),
            preconditions=("condition",),
            postconditions=("effect",),
            scope="bounded scope",
            evidence_ids=("e1",),
        )
        with self.assertRaisesRegex(ValueError, "declare the quantity as an output"):
            self.make_frame(principles=(wrong_rule,)).validate()

    def test_duplicate_frame_and_quantity_ids_are_rejected(self) -> None:
        duplicate_quantity = self.make_frame(quantities=(self.q1, self.q1), principles=())
        with self.assertRaisesRegex(ValueError, "quantity IDs must be unique"):
            duplicate_quantity.validate()
        with self.assertRaisesRegex(ValueError, "frame IDs must be unique"):
            validate_xsl_frames((self.make_frame(), self.make_frame()))

    def test_unreviewed_graph_requires_explicit_candidate_mode(self) -> None:
        candidate_graph = SymbolGraph(
            evidence=(
                EvidenceRef("e1", "source-1", "family-1", "loc", "CC0-1.0", False),
            ),
            symbols=self.graph.symbols,
            relations=self.graph.relations,
        )
        frame = self.make_frame(graph=candidate_graph)
        with self.assertRaisesRegex(ValueError, "unreviewed evidence"):
            frame.validate()
        frame.validate(require_reviewed_graph=False)


if __name__ == "__main__":
    unittest.main()
