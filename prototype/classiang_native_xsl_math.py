"""Deterministic, dimension-safe arithmetic for the native XSL numeric view.

Neural components may propose quantities and operations. This module executes
only explicitly typed quantities using a versioned multiplicative unit
registry, Decimal arithmetic, and conservative interval propagation.

Affine units (for example Celsius/Fahrenheit) are intentionally not admitted
in v1 because their offsets require absolute-temperature versus temperature-
difference semantics. Add them only with a separately specified type contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import math
from typing import Iterable

from prototype.classiang_native_xsl import NumericObservation, DIMENSION_COUNT

MAX_DIMENSION_EXPONENT = 32
DECIMAL_PRECISION = 50


def _nonempty(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")


def _parse_decimal(value: object, field: str) -> Decimal:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a canonical decimal string")
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be a valid decimal") from exc
    if not result.is_finite():
        raise ValueError(f"{field} must be finite")
    return result


def _canonical_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("computed decimal must be finite")
    if value == 0:
        return "0"
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def _validate_dimension(
    dimension: object,
    field: str = "dimension",
) -> tuple[int, int, int, int, int, int, int]:
    if not isinstance(dimension, tuple) or len(dimension) != DIMENSION_COUNT:
        raise ValueError(f"{field} must contain exactly {DIMENSION_COUNT} SI exponents")
    if any(
        isinstance(value, bool)
        or not isinstance(value, int)
        or abs(value) > MAX_DIMENSION_EXPONENT
        for value in dimension
    ):
        raise ValueError(
            f"{field} exponents must be integers within "
            f"[-{MAX_DIMENSION_EXPONENT}, {MAX_DIMENSION_EXPONENT}]"
        )
    return dimension


def _validate_confidence(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError("confidence must be finite and within [0, 1]")
    return float(value)


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


@dataclass(frozen=True)
class UnitDefinition:
    symbol: str
    dimension: tuple[int, int, int, int, int, int, int]
    scale_to_si: str

    def validate(self) -> None:
        _nonempty(self.symbol, "unit symbol")
        _validate_dimension(self.dimension)
        scale = _parse_decimal(self.scale_to_si, "scale_to_si")
        if scale <= 0:
            raise ValueError("scale_to_si must be strictly positive")


class UnitRegistry:
    """Version-pinned registry of multiplicative units."""

    def __init__(self, version: str, definitions: Iterable[UnitDefinition] = ()) -> None:
        _nonempty(version, "unit registry version")
        self.version = version
        self._definitions: dict[str, UnitDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: UnitDefinition) -> None:
        if not isinstance(definition, UnitDefinition):
            raise ValueError("unit registry accepts UnitDefinition records only")
        definition.validate()
        if definition.symbol in self._definitions:
            raise ValueError(f"unit is already registered: {definition.symbol}")
        self._definitions[definition.symbol] = definition

    @property
    def digest(self) -> str:
        """Content digest: the version label alone never identifies a registry."""
        payload = [
            {
                "symbol": row.symbol,
                "dimension": list(row.dimension),
                "scale_to_si": row.scale_to_si,
            }
            for row in sorted(self._definitions.values(), key=lambda item: item.symbol)
        ]
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def resolve(self, symbol: str) -> UnitDefinition:
        _nonempty(symbol, "unit")
        try:
            return self._definitions[symbol]
        except KeyError as exc:
            raise ValueError(f"unit is not registered in {self.version}: {symbol}") from exc

    def require_dimension(
        self, symbol: str, dimension: tuple[int, int, int, int, int, int, int],
    ) -> UnitDefinition:
        definition = self.resolve(symbol)
        if definition.dimension != dimension:
            raise ValueError(
                f"unit {symbol} has dimension {definition.dimension}, "
                f"not observation dimension {dimension}"
            )
        return definition


def si_unit_registry_v1() -> UnitRegistry:
    """A deliberately small, explicit SI-derived registry.

    This is not a general-purpose UCUM parser. Composite units must be added
    as reviewed definitions instead of being guessed from arbitrary strings.
    """
    L = (1, 0, 0, 0, 0, 0, 0)
    M = (0, 1, 0, 0, 0, 0, 0)
    T = (0, 0, 1, 0, 0, 0, 0)
    I = (0, 0, 0, 1, 0, 0, 0)
    THETA = (0, 0, 0, 0, 1, 0, 0)
    N = (0, 0, 0, 0, 0, 1, 0)
    J = (0, 0, 0, 0, 0, 0, 1)
    VOLUME = (3, 0, 0, 0, 0, 0, 0)
    SPEED = (1, 0, -1, 0, 0, 0, 0)
    ACCELERATION = (1, 0, -2, 0, 0, 0, 0)
    FORCE = (1, 1, -2, 0, 0, 0, 0)
    PRESSURE = (-1, 1, -2, 0, 0, 0, 0)
    ENERGY = (2, 1, -2, 0, 0, 0, 0)
    POWER = (2, 1, -3, 0, 0, 0, 0)
    FREQUENCY = (0, 0, -1, 0, 0, 0, 0)
    DIMENSIONLESS = (0, 0, 0, 0, 0, 0, 0)
    return UnitRegistry(
        "zhouyi-si-units-v1",
        (
            UnitDefinition("1", DIMENSIONLESS, "1"),
            UnitDefinition("m", L, "1"),
            UnitDefinition("cm", L, "0.01"),
            UnitDefinition("mm", L, "0.001"),
            UnitDefinition("km", L, "1000"),
            UnitDefinition("s", T, "1"),
            UnitDefinition("ms", T, "0.001"),
            UnitDefinition("min", T, "60"),
            UnitDefinition("h", T, "3600"),
            UnitDefinition("kg", M, "1"),
            UnitDefinition("g", M, "0.001"),
            UnitDefinition("A", I, "1"),
            UnitDefinition("K", THETA, "1"),
            UnitDefinition("mol", N, "1"),
            UnitDefinition("cd", J, "1"),
            UnitDefinition("m3", VOLUME, "1"),
            UnitDefinition("L", VOLUME, "0.001"),
            UnitDefinition("m/s", SPEED, "1"),
            UnitDefinition("km/h", SPEED, "0.2777777777777777777777777777777778"),
            UnitDefinition("m/s2", ACCELERATION, "1"),
            UnitDefinition("N", FORCE, "1"),
            UnitDefinition("Pa", PRESSURE, "1"),
            UnitDefinition("J", ENERGY, "1"),
            UnitDefinition("W", POWER, "1"),
            UnitDefinition("Hz", FREQUENCY, "1"),
        ),
    )


@dataclass(frozen=True)
class ComputedQuantity:
    """Computed SI quantity with exact provenance and optional interval."""

    magnitude_si: str
    dimension: tuple[int, int, int, int, int, int, int]
    lower_bound_si: str | None
    upper_bound_si: str | None
    confidence: float
    evidence_ids: tuple[str, ...]
    source_quantity_ids: tuple[str, ...]
    subject_symbol_ids: tuple[str, ...]
    time_index: str | None
    context: tuple[str, ...]
    derivation_operator_id: str
    unit_registry_version: str
    unit_registry_digest: str

    def validate(self) -> None:
        value = _parse_decimal(self.magnitude_si, "magnitude_si")
        _validate_dimension(self.dimension)
        _validate_confidence(self.confidence)
        if (self.lower_bound_si is None) != (self.upper_bound_si is None):
            raise ValueError("computed interval bounds must be supplied together")
        if self.lower_bound_si is not None and self.upper_bound_si is not None:
            low = _parse_decimal(self.lower_bound_si, "lower_bound_si")
            high = _parse_decimal(self.upper_bound_si, "upper_bound_si")
            if low > high or not low <= value <= high:
                raise ValueError("computed magnitude must lie inside its interval")
        if not self.evidence_ids or self.evidence_ids != _unique(self.evidence_ids):
            raise ValueError("computed evidence_ids must be non-empty, sorted and unique")
        if not self.source_quantity_ids or self.source_quantity_ids != _unique(self.source_quantity_ids):
            raise ValueError("computed source_quantity_ids must be non-empty, sorted and unique")
        if not self.subject_symbol_ids or self.subject_symbol_ids != _unique(self.subject_symbol_ids):
            raise ValueError("computed subject_symbol_ids must be non-empty, sorted and unique")
        if self.time_index is not None:
            _nonempty(self.time_index, "time_index")
        if not isinstance(self.context, tuple) or self.context != _unique(self.context):
            raise ValueError("computed context must be sorted and unique")
        for value in self.context:
            _nonempty(value, "context value")
        _nonempty(self.derivation_operator_id, "derivation_operator_id")
        _nonempty(self.unit_registry_version, "unit_registry_version")
        if (
            not isinstance(self.unit_registry_digest, str)
            or len(self.unit_registry_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.unit_registry_digest)
        ):
            raise ValueError("unit_registry_digest must be a lowercase SHA-256 hex digest")


@dataclass(frozen=True)
class ConvertedQuantity:
    magnitude: str
    unit: str
    dimension: tuple[int, int, int, int, int, int, int]
    lower_bound: str | None
    upper_bound: str | None
    confidence: float
    unit_registry_version: str
    unit_registry_digest: str
    subject_symbol_ids: tuple[str, ...]
    time_index: str | None
    context: tuple[str, ...]


def to_si(
    observation: NumericObservation,
    registry: UnitRegistry,
) -> ComputedQuantity:
    """Normalize a validated NumericObservation into SI base units."""
    if not isinstance(observation, NumericObservation):
        raise ValueError("observation must be NumericObservation")
    if not isinstance(registry, UnitRegistry):
        raise ValueError("registry must be UnitRegistry")
    _nonempty(observation.quantity_id, "quantity_id")
    _nonempty(observation.subject_symbol_id, "subject_symbol_id")
    _nonempty(observation.predicate, "predicate")
    dimension = _validate_dimension(observation.dimension)
    unit = registry.require_dimension(observation.unit, dimension)
    value = _parse_decimal(observation.magnitude, "magnitude")
    confidence = _validate_confidence(observation.confidence)
    if observation.time_index is not None:
        _nonempty(observation.time_index, "time_index")
    context = _unique(observation.context)
    if len(context) != len(observation.context):
        raise ValueError("numeric observation context values must be unique")
    if not observation.evidence_ids:
        raise ValueError("numeric observation requires evidence_ids")
    evidence_ids = _unique(observation.evidence_ids)
    if len(evidence_ids) != len(observation.evidence_ids):
        raise ValueError("numeric observation evidence_ids must be unique")
    if (observation.lower_bound is None) != (observation.upper_bound is None):
        raise ValueError("observation interval bounds must be supplied together")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        scale = _parse_decimal(unit.scale_to_si, "scale_to_si")
        value_si = value * scale
        if observation.lower_bound is not None:
            source_low = _parse_decimal(observation.lower_bound, "lower_bound")
            source_high = _parse_decimal(observation.upper_bound, "upper_bound")
            if source_low > source_high or not source_low <= value <= source_high:
                raise ValueError("observation magnitude must lie inside its source interval")
            low, high = source_low * scale, source_high * scale
        elif observation.kind == "exact":
            low = high = value * scale
        else:
            low = high = None
        result = ComputedQuantity(
            magnitude_si=_canonical_decimal(value_si),
            dimension=dimension,
            lower_bound_si=None if low is None else _canonical_decimal(low),
            upper_bound_si=None if high is None else _canonical_decimal(high),
            confidence=confidence,
            evidence_ids=evidence_ids,
            source_quantity_ids=(observation.quantity_id,),
            subject_symbol_ids=(observation.subject_symbol_id,),
            time_index=observation.time_index,
            context=context,
            derivation_operator_id=(
                observation.derivation_operator_id or "source-observation"
            ),
            unit_registry_version=registry.version,
            unit_registry_digest=registry.digest,
        )
    result.validate()
    return result


def convert_quantity(
    quantity: ComputedQuantity,
    target_unit: str,
    registry: UnitRegistry,
) -> ConvertedQuantity:
    """Convert an SI-normalized computed quantity to a registered unit."""
    if not isinstance(quantity, ComputedQuantity):
        raise ValueError("quantity must be ComputedQuantity")
    quantity.validate()
    unit = registry.require_dimension(target_unit, quantity.dimension)
    if quantity.unit_registry_version != registry.version:
        raise ValueError("quantity and target unit registry versions differ")
    if quantity.unit_registry_digest != registry.digest:
        raise ValueError("quantity and target unit registry definitions differ")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        scale = _parse_decimal(unit.scale_to_si, "scale_to_si")
        value = _parse_decimal(quantity.magnitude_si, "magnitude_si") / scale
        low = (
            None if quantity.lower_bound_si is None
            else _parse_decimal(quantity.lower_bound_si, "lower_bound_si") / scale
        )
        high = (
            None if quantity.upper_bound_si is None
            else _parse_decimal(quantity.upper_bound_si, "upper_bound_si") / scale
        )
        return ConvertedQuantity(
            magnitude=_canonical_decimal(value),
            unit=target_unit,
            dimension=quantity.dimension,
            lower_bound=None if low is None else _canonical_decimal(low),
            upper_bound=None if high is None else _canonical_decimal(high),
            confidence=quantity.confidence,
            unit_registry_version=registry.version,
            unit_registry_digest=registry.digest,
            subject_symbol_ids=quantity.subject_symbol_ids,
            time_index=quantity.time_index,
            context=quantity.context,
        )


def _prepare_operands(
    left: ComputedQuantity,
    right: ComputedQuantity,
    operator_id: str,
) -> tuple[Decimal, Decimal, float, tuple[str, ...], tuple[str, ...], tuple[str, ...], str | None, tuple[str, ...]]:
    if not isinstance(left, ComputedQuantity) or not isinstance(right, ComputedQuantity):
        raise ValueError("arithmetic operands must be ComputedQuantity")
    left.validate()
    right.validate()
    _nonempty(operator_id, "operator_id")
    if left.unit_registry_version != right.unit_registry_version:
        raise ValueError("arithmetic operands use different unit registry versions")
    if left.unit_registry_digest != right.unit_registry_digest:
        raise ValueError("arithmetic operands use different unit registry definitions")
    if left.time_index != right.time_index:
        raise ValueError("arithmetic operands have different time indices; use an explicit temporal operator")
    if left.context != right.context:
        raise ValueError("arithmetic operands have different contexts; use an explicit context operator")
    evidence = _unique(left.evidence_ids + right.evidence_ids)
    sources = _unique(left.source_quantity_ids + right.source_quantity_ids)
    subjects = _unique(left.subject_symbol_ids + right.subject_symbol_ids)
    return (
        _parse_decimal(left.magnitude_si, "left magnitude"),
        _parse_decimal(right.magnitude_si, "right magnitude"),
        min(left.confidence, right.confidence),
        evidence,
        sources,
        subjects,
        left.time_index,
        left.context,
    )


def _known_interval(
    quantity: ComputedQuantity,
) -> tuple[Decimal, Decimal] | None:
    """Return bounds only when known; never promote an estimate to an exact point."""
    if quantity.lower_bound_si is None:
        return None
    return (
        _parse_decimal(quantity.lower_bound_si, "lower_bound_si"),
        _parse_decimal(quantity.upper_bound_si, "upper_bound_si"),
    )


def _make_result(
    value: Decimal,
    dimension: tuple[int, int, int, int, int, int, int],
    low: Decimal | None,
    high: Decimal | None,
    confidence: float,
    evidence: tuple[str, ...],
    sources: tuple[str, ...],
    subjects: tuple[str, ...],
    time_index: str | None,
    context: tuple[str, ...],
    operator_id: str,
    registry_version: str,
    registry_digest: str,
) -> ComputedQuantity:
    result = ComputedQuantity(
        magnitude_si=_canonical_decimal(value),
        dimension=_validate_dimension(dimension, "result dimension"),
        lower_bound_si=None if low is None else _canonical_decimal(low),
        upper_bound_si=None if high is None else _canonical_decimal(high),
        confidence=confidence,
        evidence_ids=evidence,
        source_quantity_ids=sources,
        subject_symbol_ids=subjects,
        time_index=time_index,
        context=context,
        derivation_operator_id=operator_id,
        unit_registry_version=registry_version,
        unit_registry_digest=registry_digest,
    )
    result.validate()
    return result


def add_quantities(
    left: ComputedQuantity,
    right: ComputedQuantity,
    *,
    operator_id: str,
) -> ComputedQuantity:
    if left.dimension != right.dimension:
        raise ValueError("addition requires identical dimensions")
    a, b, confidence, evidence, sources, subjects, time_index, context = _prepare_operands(left, right, operator_id)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        a_bounds, b_bounds = _known_interval(left), _known_interval(right)
        low = None if a_bounds is None or b_bounds is None else a_bounds[0] + b_bounds[0]
        high = None if a_bounds is None or b_bounds is None else a_bounds[1] + b_bounds[1]
        return _make_result(
            a + b, left.dimension, low, high,
            confidence, evidence, sources, subjects, time_index, context, operator_id, left.unit_registry_version,
            left.unit_registry_digest,
        )


def subtract_quantities(
    left: ComputedQuantity,
    right: ComputedQuantity,
    *,
    operator_id: str,
) -> ComputedQuantity:
    if left.dimension != right.dimension:
        raise ValueError("subtraction requires identical dimensions")
    a, b, confidence, evidence, sources, subjects, time_index, context = _prepare_operands(left, right, operator_id)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        a_bounds, b_bounds = _known_interval(left), _known_interval(right)
        low = None if a_bounds is None or b_bounds is None else a_bounds[0] - b_bounds[1]
        high = None if a_bounds is None or b_bounds is None else a_bounds[1] - b_bounds[0]
        return _make_result(
            a - b, left.dimension, low, high,
            confidence, evidence, sources, subjects, time_index, context, operator_id, left.unit_registry_version,
            left.unit_registry_digest,
        )


def multiply_quantities(
    left: ComputedQuantity,
    right: ComputedQuantity,
    *,
    operator_id: str,
) -> ComputedQuantity:
    a, b, confidence, evidence, sources, subjects, time_index, context = _prepare_operands(left, right, operator_id)
    dimension = tuple(x + y for x, y in zip(left.dimension, right.dimension))
    _validate_dimension(dimension, "product dimension")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        a_bounds, b_bounds = _known_interval(left), _known_interval(right)
        if a_bounds is None or b_bounds is None:
            low = high = None
        else:
            a_low, a_high = a_bounds
            b_low, b_high = b_bounds
            products = (a_low * b_low, a_low * b_high, a_high * b_low, a_high * b_high)
            low, high = min(products), max(products)
        return _make_result(
            a * b, dimension, low, high,
            confidence, evidence, sources, subjects, time_index, context, operator_id, left.unit_registry_version,
            left.unit_registry_digest,
        )


def divide_quantities(
    left: ComputedQuantity,
    right: ComputedQuantity,
    *,
    operator_id: str,
) -> ComputedQuantity:
    a, b, confidence, evidence, sources, subjects, time_index, context = _prepare_operands(left, right, operator_id)
    dimension = tuple(x - y for x, y in zip(left.dimension, right.dimension))
    _validate_dimension(dimension, "quotient dimension")
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        b_bounds = _known_interval(right)
        if b == 0:
            raise ZeroDivisionError("division by a zero quantity")
        if b_bounds is not None and b_bounds[0] <= 0 <= b_bounds[1]:
            raise ValueError("division denominator interval must not include zero")
        a_bounds = _known_interval(left)
        if a_bounds is None or b_bounds is None:
            low = high = None
        else:
            a_low, a_high = a_bounds
            b_low, b_high = b_bounds
            quotients = (
                a_low / b_low, a_low / b_high, a_high / b_low, a_high / b_high,
            )
            low, high = min(quotients), max(quotients)
        return _make_result(
            a / b, dimension, low, high,
            confidence, evidence, sources, subjects, time_index, context, operator_id, left.unit_registry_version,
            left.unit_registry_digest,
        )


class QuantityComparison:
    DEFINITELY_LESS = "definitely_less"
    DEFINITELY_GREATER = "definitely_greater"
    EXACTLY_EQUAL = "exactly_equal"
    OVERLAP_OR_UNCERTAIN = "overlap_or_uncertain"


def compare_quantities(
    left: ComputedQuantity,
    right: ComputedQuantity,
) -> str:
    """Compare two quantities after SI normalization using conservative bounds."""
    if not isinstance(left, ComputedQuantity) or not isinstance(right, ComputedQuantity):
        raise ValueError("comparison operands must be ComputedQuantity")
    left.validate()
    right.validate()
    if left.unit_registry_version != right.unit_registry_version:
        raise ValueError("comparison operands use different unit registry versions")
    if left.unit_registry_digest != right.unit_registry_digest:
        raise ValueError("comparison operands use different unit registry definitions")
    if left.time_index != right.time_index:
        raise ValueError("comparison operands have different time indices")
    if left.context != right.context:
        raise ValueError("comparison operands have different contexts")
    if left.dimension != right.dimension:
        raise ValueError("comparison requires identical dimensions")
    a_bounds, b_bounds = _known_interval(left), _known_interval(right)
    if a_bounds is None or b_bounds is None:
        return QuantityComparison.OVERLAP_OR_UNCERTAIN
    a_low, a_high = a_bounds
    b_low, b_high = b_bounds
    if a_high < b_low:
        return QuantityComparison.DEFINITELY_LESS
    if a_low > b_high:
        return QuantityComparison.DEFINITELY_GREATER
    if a_low == a_high == b_low == b_high:
        return QuantityComparison.EXACTLY_EQUAL
    return QuantityComparison.OVERLAP_OR_UNCERTAIN
