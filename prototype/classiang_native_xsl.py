"""Evidence-grounded Xiang–Shu–Li (XSL) state contract for native CPG-EI.

This module adds a typed quantitative and operator layer around the existing
SymbolGraph. It is a data contract, not a trained model and not a replacement
for the M19 -> M1 -> M2 Gold-admission path.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from decimal import Decimal, InvalidOperation
from typing import Iterable

from prototype.classiang_native import SymbolGraph

DIMENSION_COUNT = 7  # SI base-dimension exponents: L, M, T, I, Θ, N, J
QUANTITY_KINDS = frozenset({
    "exact", "measured", "estimated", "ordinal", "ratio", "probability", "count",
})
OPERATOR_STATUSES = frozenset({"hypothesis", "validated", "adjudicated"})


def _text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")


def _unique_text(values: object, field: str, *, minimum: int = 0) -> None:
    if not isinstance(values, tuple):
        raise ValueError(f"{field} must be a tuple")
    if len(values) < minimum:
        raise ValueError(f"{field} must contain at least {minimum} values")
    for value in values:
        _text(value, field)
    if len(values) != len(set(values)):
        raise ValueError(f"{field} values must be unique")


def _decimal(value: object, field: str) -> Decimal:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a canonical decimal string")
    try:
        parsed = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be a valid decimal") from exc
    if not parsed.is_finite():
        raise ValueError(f"{field} must be finite")
    return parsed


def _dimension(value: object, field: str) -> None:
    if not isinstance(value, tuple) or len(value) != DIMENSION_COUNT:
        raise ValueError(f"{field} must contain exactly {DIMENSION_COUNT} SI exponents")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"{field} exponents must be integers, not booleans")


def _confidence(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{field} must be finite and within [0, 1]")


@dataclass(frozen=True)
class NumericObservation:
    """A typed quantity tied to one symbol and source evidence.

    Magnitudes and interval bounds are decimal strings to preserve exact source
    values in JSON and avoid silently rounding integers or decimal fractions.
    Unit conversion is deliberately not inferred: values compared by a future
    learner must first be normalized under an explicit, versioned unit policy.
    """

    quantity_id: str
    subject_symbol_id: str
    predicate: str
    magnitude: str
    unit: str
    dimension: tuple[int, int, int, int, int, int, int]
    kind: str
    evidence_ids: tuple[str, ...]
    lower_bound: str | None = None
    upper_bound: str | None = None
    confidence: float = 1.0
    time_index: str | None = None
    context: tuple[str, ...] = ()
    derivation_operator_id: str | None = None

    def validate(
        self,
        *,
        symbol_ids: set[str],
        evidence_ids: set[str],
        operator_ids: set[str],
    ) -> None:
        for field in ("quantity_id", "subject_symbol_id", "predicate", "unit"):
            _text(getattr(self, field), field)
        if self.subject_symbol_id not in symbol_ids:
            raise ValueError("quantity references an unknown subject symbol")
        if self.kind not in QUANTITY_KINDS:
            raise ValueError(f"unsupported quantity kind: {self.kind}")
        _dimension(self.dimension, "dimension")
        value = _decimal(self.magnitude, "magnitude")
        _confidence(self.confidence, "confidence")
        _unique_text(self.evidence_ids, "quantity evidence_ids", minimum=1)
        _unique_text(self.context, "quantity context")
        if not set(self.evidence_ids) <= evidence_ids:
            raise ValueError("quantity references unknown evidence")
        if self.time_index is not None:
            _text(self.time_index, "time_index")
        if (self.lower_bound is None) != (self.upper_bound is None):
            raise ValueError("lower_bound and upper_bound must be supplied together")
        if self.lower_bound is not None and self.upper_bound is not None:
            lower = _decimal(self.lower_bound, "lower_bound")
            upper = _decimal(self.upper_bound, "upper_bound")
            if lower > upper or not lower <= value <= upper:
                raise ValueError("quantity magnitude must lie inside an ordered uncertainty interval")
        if self.kind in {"ordinal", "ratio", "probability", "count"}:
            if any(self.dimension):
                raise ValueError(f"{self.kind} quantities must be dimensionless in v1")
        if self.kind in {"ordinal", "count"} and value != value.to_integral_value():
            raise ValueError(f"{self.kind} quantities must be integral")
        if self.kind == "probability" and not Decimal("0") <= value <= Decimal("1"):
            raise ValueError("probability magnitude must be within [0, 1]")
        if self.derivation_operator_id is not None:
            _text(self.derivation_operator_id, "derivation_operator_id")
            if self.derivation_operator_id not in operator_ids:
                raise ValueError("quantity references an unknown derivation operator")


@dataclass(frozen=True)
class PrincipleOperator:
    """An evidence-bound rule/operator over typed symbols and quantities.

    Inputs and outputs are explicit references. This prevents a relation label
    or a numeric string from being mistaken for an executable law.
    """

    operator_id: str
    operator_kind: str
    input_symbol_ids: tuple[str, ...]
    input_quantity_ids: tuple[str, ...]
    input_relation_ids: tuple[str, ...]
    output_symbol_ids: tuple[str, ...]
    output_quantity_ids: tuple[str, ...]
    output_relation_ids: tuple[str, ...]
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    scope: str
    evidence_ids: tuple[str, ...]
    status: str = "hypothesis"
    context: tuple[str, ...] = ()
    sequence_index: int | None = None
    order_evidence_ids: tuple[str, ...] = ()
    confidence: float = 1.0

    def validate(
        self,
        *,
        symbol_ids: set[str],
        quantity_ids: set[str],
        relation_ids: set[str],
        evidence_ids: set[str],
    ) -> None:
        for field in ("operator_id", "operator_kind", "scope"):
            _text(getattr(self, field), field)
        if self.status not in OPERATOR_STATUSES:
            raise ValueError(f"unsupported operator status: {self.status}")
        for field in (
            "input_symbol_ids", "input_quantity_ids", "input_relation_ids",
            "output_symbol_ids", "output_quantity_ids", "output_relation_ids",
            "preconditions", "postconditions", "evidence_ids", "context",
            "order_evidence_ids",
        ):
            _unique_text(getattr(self, field), field)
        input_refs = (
            self.input_symbol_ids + self.input_quantity_ids + self.input_relation_ids
        )
        output_refs = (
            self.output_symbol_ids + self.output_quantity_ids + self.output_relation_ids
        )
        if not input_refs or not output_refs:
            raise ValueError("a principle operator requires at least one input and one output")
        if not self.preconditions:
            raise ValueError("a principle operator requires explicit preconditions")
        if not self.postconditions:
            raise ValueError("a principle operator requires explicit postconditions")
        if not self.evidence_ids:
            raise ValueError("a principle operator requires evidence references")
        if not set(self.input_symbol_ids + self.output_symbol_ids) <= symbol_ids:
            raise ValueError("principle operator references an unknown symbol")
        if not set(self.input_quantity_ids + self.output_quantity_ids) <= quantity_ids:
            raise ValueError("principle operator references an unknown quantity")
        if not set(self.input_relation_ids + self.output_relation_ids) <= relation_ids:
            raise ValueError("principle operator references an unknown relation")
        if not set(self.evidence_ids) <= evidence_ids:
            raise ValueError("principle operator references unknown evidence")
        if isinstance(self.sequence_index, bool) or (
            self.sequence_index is not None
            and (not isinstance(self.sequence_index, int) or self.sequence_index < 0)
        ):
            raise ValueError("sequence_index must be a non-negative integer when supplied")
        if self.sequence_index is None and self.order_evidence_ids:
            raise ValueError("order evidence requires an explicit sequence_index")
        if self.sequence_index is not None:
            if not self.order_evidence_ids:
                raise ValueError("ordered operators require explicit order evidence")
            if not set(self.order_evidence_ids) <= set(self.evidence_ids):
                raise ValueError("order evidence must be included in operator evidence")
        _confidence(self.confidence, "operator confidence")


@dataclass(frozen=True)
class XSLFrame:
    """One aligned Xiang–Shu–Li state over the existing evidence graph."""

    frame_id: str
    graph: SymbolGraph
    quantities: tuple[NumericObservation, ...]
    principles: tuple[PrincipleOperator, ...]
    context: tuple[str, ...] = ()
    schema_version: int = 1

    def validate(
        self,
        *,
        require_reviewed_graph: bool = True,
        require_complete_triad: bool = False,
    ) -> None:
        _text(self.frame_id, "frame_id")
        if self.schema_version != 1:
            raise ValueError("unsupported XSL frame schema_version")
        if not isinstance(self.graph, SymbolGraph):
            raise ValueError("graph must be a SymbolGraph")
        self.graph.validate(require_reviewed=require_reviewed_graph)
        if not isinstance(self.quantities, tuple) or not isinstance(self.principles, tuple):
            raise ValueError("quantities and principles must be tuples")
        if any(not isinstance(row, NumericObservation) for row in self.quantities):
            raise ValueError("quantities must contain NumericObservation records")
        if any(not isinstance(row, PrincipleOperator) for row in self.principles):
            raise ValueError("principles must contain PrincipleOperator records")
        _unique_text(self.context, "frame context")

        symbol_ids = {row.symbol_id for row in self.graph.symbols}
        relation_ids = {row.relation_id for row in self.graph.relations}
        evidence_ids = {row.evidence_id for row in self.graph.evidence}
        quantity_ids = [row.quantity_id for row in self.quantities]
        operator_ids = [row.operator_id for row in self.principles]
        if len(quantity_ids) != len(set(quantity_ids)):
            raise ValueError("quantity IDs must be unique within an XSL frame")
        if len(operator_ids) != len(set(operator_ids)):
            raise ValueError("operator IDs must be unique within an XSL frame")
        known_quantity_ids = set(quantity_ids)
        known_operator_ids = set(operator_ids)

        for row in self.quantities:
            row.validate(
                symbol_ids=symbol_ids,
                evidence_ids=evidence_ids,
                operator_ids=known_operator_ids,
            )
        for row in self.principles:
            row.validate(
                symbol_ids=symbol_ids,
                quantity_ids=known_quantity_ids,
                relation_ids=relation_ids,
                evidence_ids=evidence_ids,
            )
        for row in self.quantities:
            if row.derivation_operator_id is not None:
                operator = next(
                    item for item in self.principles
                    if item.operator_id == row.derivation_operator_id
                )
                if row.quantity_id not in operator.output_quantity_ids:
                    raise ValueError("derivation operator must declare the quantity as an output")
        if require_complete_triad and (not symbol_ids or not self.quantities or not self.principles):
            raise ValueError("a complete Xiang–Shu–Li frame requires symbols, quantities, and principles")

    def coverage(self) -> dict[str, int | bool]:
        """Return structural coverage only; this is not a model-quality score."""
        return {
            "xiang_symbols": len(self.graph.symbols),
            "xiang_relations": len(self.graph.relations),
            "shu_quantities": len(self.quantities),
            "li_operators": len(self.principles),
            "complete_triad": bool(self.graph.symbols and self.quantities and self.principles),
        }


def validate_xsl_frames(
    frames: Iterable[XSLFrame],
    *,
    require_reviewed_graph: bool = True,
    require_complete_triad: bool = False,
) -> tuple[XSLFrame, ...]:
    """Validate a finite frame batch and reject duplicate frame identities."""
    materialized = tuple(frames)
    if any(not isinstance(row, XSLFrame) for row in materialized):
        raise ValueError("frames must contain XSLFrame records")
    frame_ids = [row.frame_id for row in materialized]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("XSL frame IDs must be unique within a batch")
    for row in materialized:
        row.validate(
            require_reviewed_graph=require_reviewed_graph,
            require_complete_triad=require_complete_triad,
        )
    return materialized
