"""Tests for exact SI normalization and XSL quantitative operators."""
from __future__ import annotations

import unittest

from prototype.classiang_native_xsl import NumericObservation
from prototype.classiang_native_xsl_math import (
    ComputedQuantity,
    QuantityComparison,
    UnitDefinition,
    UnitRegistry,
    add_quantities,
    compare_quantities,
    convert_quantity,
    divide_quantities,
    multiply_quantities,
    si_unit_registry_v1,
    subtract_quantities,
    to_si,
)


LENGTH = (1, 0, 0, 0, 0, 0, 0)
TIME = (0, 0, 1, 0, 0, 0, 0)
MASS = (0, 1, 0, 0, 0, 0, 0)
SPEED = (1, 0, -1, 0, 0, 0, 0)
DIMENSIONLESS = (0, 0, 0, 0, 0, 0, 0)


def observation(
    quantity_id: str,
    magnitude: str,
    unit: str,
    dimension: tuple[int, int, int, int, int, int, int],
    *,
    kind: str = "measured",
    lower: str | None = None,
    upper: str | None = None,
    confidence: float = 0.9,
    evidence: tuple[str, ...] = ("e1",),
    operator: str | None = None,
    subject_symbol_id: str = "s1",
    time_index: str | None = None,
    context: tuple[str, ...] = (),
) -> NumericObservation:
    return NumericObservation(
        quantity_id=quantity_id,
        subject_symbol_id=subject_symbol_id,
        predicate="quantity",
        magnitude=magnitude,
        unit=unit,
        dimension=dimension,
        kind=kind,
        evidence_ids=evidence,
        lower_bound=lower,
        upper_bound=upper,
        confidence=confidence,
        time_index=time_index,
        context=context,
        derivation_operator_id=operator,
    )


class XSLNumericMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = si_unit_registry_v1()

    def q(
        self, quantity_id: str, magnitude: str, unit: str, dimension=LENGTH,
        **kwargs,
    ) -> ComputedQuantity:
        return to_si(
            observation(quantity_id, magnitude, unit, dimension, **kwargs),
            self.registry,
        )

    def test_time_and_context_are_preserved_through_normalization_and_conversion(self) -> None:
        q = to_si(
            observation("q1", "2", "m", LENGTH, time_index="t-1", context=("upstream", "rainy")),
            self.registry,
        )
        converted = convert_quantity(q, "cm", self.registry)
        self.assertEqual(q.time_index, "t-1")
        self.assertEqual(q.context, ("rainy", "upstream"))
        self.assertEqual(converted.time_index, "t-1")
        self.assertEqual(converted.context, ("rainy", "upstream"))

    def test_arithmetic_rejects_mismatched_time_indices(self) -> None:
        a = self.q("q1", "1", "m", time_index="t1")
        b = self.q("q2", "2", "m", time_index="t2")
        with self.assertRaisesRegex(ValueError, "different time indices"):
            add_quantities(a, b, operator_id="li-add")

    def test_arithmetic_rejects_mismatched_contexts(self) -> None:
        a = self.q("q1", "1", "m", context=("upstream",))
        b = self.q("q2", "2", "m", context=("downstream",))
        with self.assertRaisesRegex(ValueError, "different contexts"):
            add_quantities(a, b, operator_id="li-add")

    def test_comparison_rejects_mismatched_time_indices(self) -> None:
        a = self.q("q1", "1", "m", kind="exact", time_index="t1")
        b = self.q("q2", "2", "m", kind="exact", time_index="t2")
        with self.assertRaisesRegex(ValueError, "different time indices"):
            compare_quantities(a, b)

    def test_comparison_rejects_mismatched_contexts(self) -> None:
        a = self.q("q1", "1", "m", kind="exact", context=("upstream",))
        b = self.q("q2", "2", "m", kind="exact", context=("downstream",))
        with self.assertRaisesRegex(ValueError, "different contexts"):
            compare_quantities(a, b)

    def test_arithmetic_preserves_matching_time_and_context(self) -> None:
        a = self.q("q1", "1", "m", time_index="t1", context=("upstream", "wet"))
        b = self.q("q2", "2", "m", time_index="t1", context=("wet", "upstream"))
        result = add_quantities(a, b, operator_id="li-add")
        self.assertEqual(result.time_index, "t1")
        self.assertEqual(result.context, ("upstream", "wet"))

    def test_arithmetic_preserves_subject_lineage(self) -> None:
        a = to_si(observation("q1", "1", "m", LENGTH, subject_symbol_id="s1"), self.registry)
        b = to_si(observation("q2", "2", "m", LENGTH, subject_symbol_id="s2"), self.registry)
        result = add_quantities(a, b, operator_id="li-total")
        self.assertEqual(result.subject_symbol_ids, ("s1", "s2"))

    def test_cm_converts_to_si_meters(self) -> None:
        q = self.q("q1", "125", "cm", lower="120", upper="130")
        self.assertEqual(q.magnitude_si, "1.25")
        self.assertEqual(q.lower_bound_si, "1.2")
        self.assertEqual(q.upper_bound_si, "1.3")
        self.assertEqual(q.dimension, LENGTH)

    def test_convert_si_back_to_target_unit_preserves_interval(self) -> None:
        q = self.q("q1", "125", "cm", lower="120", upper="130")
        cm = convert_quantity(q, "cm", self.registry)
        self.assertEqual((cm.magnitude, cm.lower_bound, cm.upper_bound), ("125", "120", "130"))

    def test_exact_observation_creates_point_interval(self) -> None:
        q = self.q("q1", "3", "m", kind="exact")
        self.assertEqual((q.lower_bound_si, q.upper_bound_si), ("3", "3"))

    def test_estimate_without_interval_does_not_invent_bounds(self) -> None:
        q = self.q("q1", "3", "m", kind="estimated")
        self.assertIsNone(q.lower_bound_si)
        self.assertIsNone(q.upper_bound_si)

    def test_arithmetic_does_not_invent_interval_for_unbounded_estimates(self) -> None:
        a = self.q("q1", "3", "m", kind="estimated")
        b = self.q("q2", "4", "m", kind="estimated")
        result = add_quantities(a, b, operator_id="li-add")
        self.assertEqual(result.magnitude_si, "7")
        self.assertIsNone(result.lower_bound_si)
        self.assertIsNone(result.upper_bound_si)

    def test_comparison_of_unbounded_estimates_returns_uncertain(self) -> None:
        a = self.q("q1", "3", "m", kind="estimated")
        b = self.q("q2", "4", "m", kind="estimated")
        self.assertEqual(
            compare_quantities(a, b), QuantityComparison.OVERLAP_OR_UNCERTAIN,
        )

    def test_unknown_unit_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "not registered"):
            self.q("q1", "1", "furlong", LENGTH)

    def test_unit_dimension_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not observation dimension"):
            self.q("q1", "1", "s", LENGTH)

    def test_affine_temperature_unit_is_not_silently_accepted(self) -> None:
        with self.assertRaisesRegex(ValueError, "not registered"):
            self.q("q1", "20", "degC", (0, 0, 0, 0, 1, 0, 0))

    def test_registry_rejects_non_positive_scale(self) -> None:
        registry = UnitRegistry("test-v1")
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            registry.register(UnitDefinition("bad", LENGTH, "0"))

    def test_registry_rejects_non_finite_scale(self) -> None:
        registry = UnitRegistry("test-v1")
        with self.assertRaisesRegex(ValueError, "finite"):
            registry.register(UnitDefinition("bad", LENGTH, "Infinity"))

    def test_registry_rejects_duplicate_symbol(self) -> None:
        registry = UnitRegistry("test-v1", (UnitDefinition("m", LENGTH, "1"),))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(UnitDefinition("m", LENGTH, "1"))

    def test_conversion_requires_matching_registry_version(self) -> None:
        q = self.q("q1", "1", "m")
        another = UnitRegistry("other-v1", (UnitDefinition("m", LENGTH, "1"),))
        with self.assertRaisesRegex(ValueError, "versions differ"):
            convert_quantity(q, "m", another)

    def test_registry_definitions_are_bound_by_digest_not_version_label(self) -> None:
        q = self.q("q1", "1", "m")
        same_label_different_scale = UnitRegistry(
            self.registry.version,
            (UnitDefinition("m", LENGTH, "2"),),
        )
        with self.assertRaisesRegex(ValueError, "definitions differ"):
            convert_quantity(q, "m", same_label_different_scale)

    def test_registering_a_unit_changes_registry_digest(self) -> None:
        registry = UnitRegistry("mutable-test-v1", (UnitDefinition("m", LENGTH, "1"),))
        original_digest = registry.digest
        registry.register(UnitDefinition("cm", LENGTH, "0.01"))
        self.assertNotEqual(original_digest, registry.digest)

    def test_addition_normalizes_units_before_calculation(self) -> None:
        one_m = self.q("q1", "1", "m", confidence=0.95)
        fifty_cm = self.q("q2", "50", "cm", confidence=0.8)
        result = add_quantities(one_m, fifty_cm, operator_id="li-add")
        self.assertEqual(result.magnitude_si, "1.5")
        self.assertEqual(result.confidence, 0.8)
        self.assertEqual(result.source_quantity_ids, ("q1", "q2"))
        self.assertEqual(result.evidence_ids, ("e1",))

    def test_addition_propagates_independent_interval_bounds_conservatively(self) -> None:
        a = self.q("q1", "10", "m", lower="9", upper="11")
        b = self.q("q2", "2", "m", lower="1", upper="3")
        result = add_quantities(a, b, operator_id="li-add")
        self.assertEqual((result.lower_bound_si, result.upper_bound_si), ("10", "14"))

    def test_addition_rejects_incompatible_dimensions(self) -> None:
        length = self.q("q1", "1", "m", LENGTH)
        duration = self.q("q2", "1", "s", TIME)
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            add_quantities(length, duration, operator_id="li-add")

    def test_subtraction_propagates_bounds_in_reverse_endpoint_order(self) -> None:
        a = self.q("q1", "10", "m", lower="9", upper="11")
        b = self.q("q2", "2", "m", lower="1", upper="3")
        result = subtract_quantities(a, b, operator_id="li-subtract")
        self.assertEqual((result.lower_bound_si, result.upper_bound_si), ("6", "10"))

    def test_multiplication_combines_dimensions_and_bounds(self) -> None:
        width = self.q("q1", "2", "m", lower="1", upper="3")
        depth = self.q("q2", "4", "m", lower="2", upper="5")
        area = multiply_quantities(width, depth, operator_id="li-area")
        self.assertEqual(area.dimension, (2, 0, 0, 0, 0, 0, 0))
        self.assertEqual(area.magnitude_si, "8")
        self.assertEqual((area.lower_bound_si, area.upper_bound_si), ("2", "15"))

    def test_division_combines_dimensions_and_rejects_zero_in_interval(self) -> None:
        distance = self.q("q1", "100", "m", kind="exact")
        duration = self.q("q2", "10", "s", TIME, lower="-1", upper="11")
        with self.assertRaisesRegex(ValueError, "must not include zero"):
            divide_quantities(distance, duration, operator_id="li-speed")

    def test_division_returns_speed_dimension(self) -> None:
        distance = self.q("q1", "100", "m", kind="exact")
        duration = self.q("q2", "10", "s", TIME, kind="exact")
        speed = divide_quantities(distance, duration, operator_id="li-speed")
        self.assertEqual(speed.magnitude_si, "10")
        self.assertEqual(speed.dimension, SPEED)

    def test_division_by_zero_point_is_rejected(self) -> None:
        distance = self.q("q1", "1", "m", kind="exact")
        zero = self.q("q2", "0", "s", TIME, kind="exact")
        with self.assertRaises(ZeroDivisionError):
            divide_quantities(distance, zero, operator_id="li-div")

    def test_mixed_provenance_is_unioned_deterministically(self) -> None:
        a = self.q("q1", "1", "m", evidence=("e2", "e1"))
        b = self.q("q2", "2", "m", evidence=("e3", "e2"))
        result = add_quantities(a, b, operator_id="li-add")
        self.assertEqual(result.evidence_ids, ("e1", "e2", "e3"))

    def test_arithmetic_requires_explicit_operator_identity(self) -> None:
        a = self.q("q1", "1", "m")
        b = self.q("q2", "2", "m")
        with self.assertRaisesRegex(ValueError, "operator_id"):
            add_quantities(a, b, operator_id=" ")

    def test_compare_definitely_less_across_unit_representations(self) -> None:
        a = self.q("q1", "90", "cm", lower="80", upper="95")
        b = self.q("q2", "1", "m", lower="1", upper="1.1")
        self.assertEqual(
            compare_quantities(a, b), QuantityComparison.DEFINITELY_LESS,
        )

    def test_compare_overlapping_uncertainty_returns_unknown_like_state(self) -> None:
        a = self.q("q1", "1", "m", lower="0.8", upper="1.2")
        b = self.q("q2", "110", "cm", lower="100", upper="130")
        self.assertEqual(
            compare_quantities(a, b), QuantityComparison.OVERLAP_OR_UNCERTAIN,
        )

    def test_compare_exact_equal_after_conversion(self) -> None:
        a = self.q("q1", "100", "cm", kind="exact")
        b = self.q("q2", "1", "m", kind="exact")
        self.assertEqual(compare_quantities(a, b), QuantityComparison.EXACTLY_EQUAL)

    def test_compare_rejects_different_dimensions(self) -> None:
        a = self.q("q1", "1", "m", LENGTH)
        b = self.q("q2", "1", "s", TIME)
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            compare_quantities(a, b)

    def test_arithmetic_rejects_mismatched_unit_registry_versions(self) -> None:
        a = self.q("q1", "1", "m")
        other_registry = UnitRegistry("other-v1", (UnitDefinition("m", LENGTH, "1"),))
        b = to_si(observation("q2", "2", "m", LENGTH), other_registry)
        with self.assertRaisesRegex(ValueError, "different unit registry versions"):
            add_quantities(a, b, operator_id="li-add")

    def test_malformed_computed_interval_is_rejected(self) -> None:
        bad = ComputedQuantity(
            magnitude_si="2",
            dimension=LENGTH,
            lower_bound_si="3",
            upper_bound_si="4",
            confidence=0.9,
            evidence_ids=("e1",),
            source_quantity_ids=("q1",),
            subject_symbol_ids=("s1",),
            time_index=None,
            context=(),
            derivation_operator_id="li",
            unit_registry_version=self.registry.version,
            unit_registry_digest=self.registry.digest,
        )
        with self.assertRaisesRegex(ValueError, "inside its interval"):
            bad.validate()


if __name__ == "__main__":
    unittest.main()
