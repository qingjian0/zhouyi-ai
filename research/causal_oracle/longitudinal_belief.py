"""Finite set-valued longitudinal evidence compatibility.

This is an exact, deliberately small research oracle. It is not a statistical
estimator and never interprets counts of compatible assignments as probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Literal, Mapping

try:
    from .finite_scm import SCMError
    from .model_belief import NoCompatibleModels
except ImportError:
    from finite_scm import SCMError
    from model_belief import NoCompatibleModels


EvidenceKind = Literal["observation", "intervention", "counterfactual"]
Assignment = Mapping[str, bool]
LatentFunction = Callable[["EvidenceRecord", Assignment, Assignment, Mapping[str, bool]], bool]
MeasurementFunction = Callable[["EvidenceRecord", bool, Assignment], bool]


@dataclass(frozen=True)
class EvidenceRecord:
    """One unit/time constraint; counterfactual records are oracle-labelled only.

    A counterfactual record is a synthetic/evaluator-provided constraint, not a
    directly observed real-world outcome. Do not use it as ordinary evidence
    unless an independent environment oracle supplies the counterfactual label.
    """

    record_id: str
    unit_id: str
    time: int
    variable: str
    outcome: bool
    kind: EvidenceKind = "observation"
    intervention: tuple[tuple[str, bool], ...] = ()
    process_context: str | None = None
    reference_ids: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        record_id: str,
        unit_id: str,
        time: int,
        variable: str,
        outcome: bool,
        *,
        kind: EvidenceKind = "observation",
        intervention: Mapping[str, bool] | None = None,
        process_context: str | None = None,
        reference_ids: tuple[str, ...] = (),
    ) -> "EvidenceRecord":
        return cls(
            record_id=record_id,
            unit_id=unit_id,
            time=time,
            variable=variable,
            outcome=outcome,
            kind=kind,
            intervention=tuple(sorted((intervention or {}).items())),
            process_context=process_context,
            reference_ids=tuple(reference_ids),
        )

    def __post_init__(self) -> None:
        if not self.record_id or not self.unit_id or not self.variable:
            raise SCMError("Evidence record, unit, and variable identifiers are required")
        if type(self.time) is not int:
            raise SCMError("Evidence time must be an integer")
        if type(self.outcome) is not bool:
            raise SCMError("Evidence outcome must be bool")
        if self.kind not in ("observation", "intervention", "counterfactual"):
            raise SCMError(f"Unsupported evidence kind: {self.kind}")
        if len(dict(self.intervention)) != len(self.intervention):
            raise SCMError("Intervention variable names must be unique")
        if any(not name or type(value) is not bool for name, value in self.intervention):
            raise SCMError("Interventions require non-empty names and bool values")
        if self.kind == "observation" and self.intervention:
            raise SCMError("Observation records cannot carry interventions")
        if self.kind in ("intervention", "counterfactual") and not self.intervention:
            raise SCMError(f"{self.kind} records require an intervention")
        if self.kind == "counterfactual" and not self.reference_ids:
            raise SCMError("Counterfactual records must reference factual evidence")
        if self.kind != "counterfactual" and self.reference_ids:
            raise SCMError("Only counterfactual records may reference factual evidence")
        if self.process_context == "":
            raise SCMError("Process context cannot be empty")
        if len(set(self.reference_ids)) != len(self.reference_ids):
            raise SCMError("Reference identifiers must be unique")

    @property
    def process_key(self) -> str:
        return self.process_context or f"time:{self.time}"

    @property
    def intervention_map(self) -> dict[str, bool]:
        return dict(self.intervention)


@dataclass(frozen=True)
class FiniteDynamicCandidate:
    """A candidate mechanism with separate stable, process, and measurement noise.

    latent_fn must apply intervention semantics and may use prior latent values
    keyed by record_id. The same stable assignment is reused across all records
    for one unit. Process noise is shared by records with the same (unit,
    process_key), and measurement noise is independently enumerated per record.
    """

    name: str
    stable_variables: tuple[str, ...]
    process_variables: tuple[str, ...]
    measurement_variables: tuple[str, ...]
    latent_fn: LatentFunction
    measurement_fn: MeasurementFunction

    def __post_init__(self) -> None:
        if not self.name:
            raise SCMError("Candidate name is required")
        for label, names in (
            ("stable", self.stable_variables),
            ("process", self.process_variables),
            ("measurement", self.measurement_variables),
        ):
            if len(set(names)) != len(names) or any(not name for name in names):
                raise SCMError(f"{label.capitalize()} noise names must be unique and non-empty")
        if set(self.stable_variables) & set(self.process_variables):
            raise SCMError("Stable and process variables must be distinct")
        if set(self.stable_variables) & set(self.measurement_variables):
            raise SCMError("Stable and measurement variables must be distinct")
        if set(self.process_variables) & set(self.measurement_variables):
            raise SCMError("Process and measurement variables must be distinct")

    @staticmethod
    def _assignments(names: tuple[str, ...]) -> tuple[dict[str, bool], ...]:
        return tuple(
            dict(zip(names, bits))
            for bits in product((False, True), repeat=len(names))
        )

    def _measurement_compatible(
        self, record: EvidenceRecord, latent: bool
    ) -> bool:
        for measurement in self._assignments(self.measurement_variables):
            observed = self.measurement_fn(record, latent, measurement)
            if type(observed) is not bool:
                raise SCMError("Measurement mechanism must return bool")
            if observed == record.outcome:
                return True
        return False

    def supports_unit_history(self, records: tuple[EvidenceRecord, ...]) -> bool:
        """Jointly test a unit history with stable, process, and measurement noise."""
        if not records:
            return True
        ordered = tuple(sorted(records, key=lambda item: (item.time, item.record_id)))
        contexts = tuple(dict.fromkeys(item.process_key for item in ordered))
        process_options = self._assignments(self.process_variables)

        # One stable assignment per unit; one process assignment per context.
        # Measurement assignments are independent for each record.
        for stable in self._assignments(self.stable_variables):
            for process_choice in product(process_options, repeat=len(contexts)):
                process_by_context = dict(zip(contexts, process_choice))
                latent_by_record: dict[str, bool] = {}
                compatible = True
                for record in ordered:
                    prior_latents = {
                        prior.record_id: latent_by_record[prior.record_id]
                        for prior in ordered
                        if prior.time < record.time
                        and prior.kind != "counterfactual"
                        and prior.record_id in latent_by_record
                    }
                    latent = self.latent_fn(
                        record, stable, process_by_context[record.process_key],
                        prior_latents,
                    )
                    if type(latent) is not bool:
                        raise SCMError("Latent mechanism must return bool")
                    if not self._measurement_compatible(record, latent):
                        compatible = False
                        break
                    # A counterfactual is an oracle constraint, not an event
                    # that actually entered the unit's temporal state history.
                    if record.kind != "counterfactual":
                        latent_by_record[record.record_id] = latent
                if compatible:
                    return True
        return False


@dataclass(frozen=True)
class LongitudinalBelief:
    """Set-valued candidate revision with unit-aware joint-history semantics."""

    candidates: tuple[FiniteDynamicCandidate, ...]
    history: tuple[EvidenceRecord, ...] = ()
    eliminated: tuple[str, ...] = ()

    @classmethod
    def from_models(
        cls, models: Mapping[str, FiniteDynamicCandidate]
    ) -> "LongitudinalBelief":
        if not models or any(not name for name in models):
            raise SCMError("At least one named candidate model is required")
        if any(name != model.name for name, model in models.items()):
            raise SCMError("Candidate mapping keys must match candidate names")
        return cls(tuple(model for _, model in sorted(models.items())))

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(model.name for model in self.candidates)

    def update(self, record: EvidenceRecord) -> "LongitudinalBelief":
        """Append evidence and re-evaluate each candidate against joint unit histories."""
        if any(old.record_id == record.record_id for old in self.history):
            raise SCMError(f"Duplicate evidence record: {record.record_id}")
        known = {item.record_id: item for item in self.history}
        for reference_id in record.reference_ids:
            referenced = known.get(reference_id)
            if referenced is None:
                raise SCMError(f"Unknown counterfactual reference: {reference_id}")
            if referenced.unit_id != record.unit_id:
                raise SCMError("Counterfactual references must belong to the same unit")
            if referenced.kind != "observation":
                raise SCMError("Counterfactual references must point to factual observations")
            if referenced.time > record.time:
                raise SCMError("Counterfactual references cannot point to future observations")

        new_history = self.history + (record,)
        by_unit: dict[str, list[EvidenceRecord]] = {}
        for item in new_history:
            by_unit.setdefault(item.unit_id, []).append(item)

        retained = []
        newly_eliminated = []
        for candidate in self.candidates:
            if all(
                candidate.supports_unit_history(tuple(unit_records))
                for unit_records in by_unit.values()
            ):
                retained.append(candidate)
            else:
                newly_eliminated.append(candidate.name)

        if not retained:
            raise NoCompatibleModels(
                "Joint longitudinal evidence is incompatible with every retained candidate"
            )
        return LongitudinalBelief(
            candidates=tuple(retained),
            history=new_history,
            eliminated=self.eliminated + tuple(newly_eliminated),
        )
