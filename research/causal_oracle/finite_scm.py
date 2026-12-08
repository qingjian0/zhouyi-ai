"""Exact finite Boolean SCM oracle for research-only causal experiments.

This module deliberately does not infer causal structure or identify effects from
observational distributions. It executes a supplied, acyclic structural model
and enumerates compatible exogenous states for individual counterfactuals.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping, Sequence


class SCMError(ValueError):
    """Invalid model, assignment, intervention, or evidence."""


class NoCompatibleWorlds(SCMError):
    """The factual evidence is inconsistent with every exogenous assignment."""


@dataclass(frozen=True)
class Equation:
    parents: tuple[str, ...]
    noise: tuple[str, ...]
    # Truth-table index uses bits in (parents..., noise...) order, MSB first.
    outputs: tuple[bool, ...]

    def __post_init__(self) -> None:
        names = self.parents + self.noise
        if len(set(names)) != len(names):
            raise SCMError("Equation inputs must be unique")
        if len(self.outputs) != 2 ** len(names):
            raise SCMError("Truth table must contain 2**(parents + noise) outputs")
        if any(type(v) is not bool for v in self.outputs):
            raise SCMError("Truth-table outputs must be bool")

    def evaluate(self, values: Mapping[str, bool]) -> bool:
        index = 0
        for name in self.parents + self.noise:
            if name not in values or type(values[name]) is not bool:
                raise SCMError(f"Missing or non-boolean equation input: {name}")
            index = (index << 1) | int(values[name])
        return self.outputs[index]


@dataclass(frozen=True)
class WorldSet:
    """All exogenous assignments compatible with factual observations."""

    assignments: tuple[tuple[tuple[str, bool], ...], ...]

    @property
    def size(self) -> int:
        return len(self.assignments)


@dataclass(frozen=True)
class CounterfactualResult:
    status: str
    positive_worlds: int
    negative_worlds: int
    compatible_worlds: int

    @property
    def possible_outcomes(self) -> frozenset[bool]:
        outcomes = set()
        if self.positive_worlds:
            outcomes.add(True)
        if self.negative_worlds:
            outcomes.add(False)
        return frozenset(outcomes)


class FiniteBooleanSCM:
    """Acyclic deterministic Boolean SCM with finite exogenous state space."""

    def __init__(
        self,
        exogenous: Sequence[str],
        equations: Mapping[str, Equation],
    ) -> None:
        self.exogenous = tuple(exogenous)
        self.equations = dict(equations)
        if len(set(self.exogenous)) != len(self.exogenous):
            raise SCMError("Exogenous variable names must be unique")
        if set(self.exogenous) & set(self.equations):
            raise SCMError("Exogenous and endogenous names must be disjoint")
        known = set(self.exogenous) | set(self.equations)
        for target, eq in self.equations.items():
            if not target or any(name not in known for name in eq.parents + eq.noise):
                raise SCMError(f"Unknown variable in equation for {target}")
            if target in eq.parents or target in eq.noise:
                raise SCMError(f"Self-dependence is not supported for {target}")
            if any(name not in self.exogenous for name in eq.noise):
                raise SCMError(
                    "Noise variables must be exogenous; endogenous dependencies belong in parents"
                )
        self.order = self._topological_order()

    def _topological_order(self) -> tuple[str, ...]:
        pending = set(self.equations)
        resolved = set(self.exogenous)
        order: list[str] = []
        while pending:
            ready = sorted(
                name for name in pending
                if set(self.equations[name].parents) <= resolved
            )
            if not ready:
                raise SCMError("Endogenous dependency graph contains a cycle")
            for name in ready:
                order.append(name)
                resolved.add(name)
                pending.remove(name)
        return tuple(order)

    def evaluate(
        self,
        exogenous_state: Mapping[str, bool],
        intervention: Mapping[str, bool] | None = None,
    ) -> dict[str, bool]:
        intervention = dict(intervention or {})
        if set(exogenous_state) != set(self.exogenous):
            raise SCMError("Exogenous assignment must define every exogenous variable exactly once")
        if any(type(v) is not bool for v in exogenous_state.values()):
            raise SCMError("Exogenous values must be bool")
        if not set(intervention) <= set(self.equations):
            raise SCMError("Interventions may target endogenous variables only")
        if any(type(v) is not bool for v in intervention.values()):
            raise SCMError("Intervention values must be bool")

        values = dict(exogenous_state)
        for name in self.order:
            if name in intervention:
                values[name] = intervention[name]
            else:
                values[name] = self.equations[name].evaluate(values)
        return values

    def enumerate_worlds(self) -> tuple[dict[str, bool], ...]:
        states = product((False, True), repeat=len(self.exogenous))
        return tuple(dict(zip(self.exogenous, bits)) for bits in states)

    def abduct(self, factual_observations: Mapping[str, bool]) -> WorldSet:
        if not set(factual_observations) <= set(self.equations):
            raise SCMError("Factual observations must refer to endogenous variables")
        if any(type(v) is not bool for v in factual_observations.values()):
            raise SCMError("Factual observations must be bool")
        compatible = []
        for state in self.enumerate_worlds():
            factual = self.evaluate(state)
            if all(factual[k] == v for k, v in factual_observations.items()):
                compatible.append(tuple(sorted(state.items())))
        if not compatible:
            raise NoCompatibleWorlds("No exogenous state satisfies the factual evidence")
        return WorldSet(tuple(compatible))

    def counterfactual(
        self,
        factual_observations: Mapping[str, bool],
        intervention: Mapping[str, bool],
        target: str,
    ) -> CounterfactualResult:
        if target not in self.equations:
            raise SCMError(f"Unknown endogenous target: {target}")
        if not intervention:
            raise SCMError("Counterfactual query requires an intervention")
        worlds = self.abduct(factual_observations)
        positive = negative = 0
        for assignment in worlds.assignments:
            counterfactual = self.evaluate(dict(assignment), intervention)
            if counterfactual[target]:
                positive += 1
            else:
                negative += 1
        if positive and negative:
            status = "EVIDENCE_UNDERDETERMINED"
        elif positive:
            status = "DETERMINATE_TRUE"
        else:
            status = "DETERMINATE_FALSE"
        return CounterfactualResult(status, positive, negative, worlds.size)
