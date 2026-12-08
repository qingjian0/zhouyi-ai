"""Minimax active-experiment selection over finite candidate SCMs.

Predictions remain set-valued when exogenous states are unknown. The selector
uses worst-case candidate elimination per declared experiment cost; it does not
invent probabilities or claim statistical power for noisy populations.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

try:
    from .finite_scm import FiniteBooleanSCM, SCMError
except ImportError:
    from finite_scm import FiniteBooleanSCM, SCMError


@dataclass(frozen=True)
class Experiment:
    intervention: tuple[tuple[str, bool], ...]
    target: str
    cost: float = 1.0

    @classmethod
    def create(
        cls, intervention: Mapping[str, bool], target: str, cost: float = 1.0
    ) -> "Experiment":
        if not intervention:
            raise SCMError("Experiment requires at least one intervention")
        if not target:
            raise SCMError("Experiment target must be non-empty")
        if any(type(value) is not bool for value in intervention.values()):
            raise SCMError("Intervention values must be bool")
        if type(cost) not in (int, float) or not isfinite(cost) or cost <= 0:
            raise SCMError("Experiment cost must be a finite positive number")
        return cls(tuple(sorted(intervention.items())), target, float(cost))


@dataclass(frozen=True)
class ExperimentScore:
    experiment: Experiment
    worst_case_remaining: int
    pairwise_survivors: int
    outcome_support: tuple[tuple[bool, tuple[str, ...]], ...]

    @property
    def candidate_count(self) -> int:
        return len({name for _, names in self.outcome_support for name in names})

    @property
    def worst_case_eliminated(self) -> int:
        return self.candidate_count - self.worst_case_remaining

    @property
    def best_case_remaining(self) -> int:
        return min((len(names) for _, names in self.outcome_support), default=0)

    @property
    def best_case_eliminated(self) -> int:
        return self.candidate_count - self.best_case_remaining

    @property
    def is_potentially_discriminating(self) -> bool:
        return self.best_case_eliminated > 0

    @property
    def is_robustly_discriminating(self) -> bool:
        return self.worst_case_eliminated > 0

    @property
    def elimination_per_cost(self) -> float:
        return self.worst_case_eliminated / self.experiment.cost


def _possible_outcomes(model: FiniteBooleanSCM, experiment: Experiment) -> frozenset[bool]:
    if experiment.target not in model.equations:
        raise SCMError(f"Unknown target in candidate model: {experiment.target}")
    intervention = dict(experiment.intervention)
    if not set(intervention) <= set(model.equations):
        raise SCMError("Experiment intervention is not valid for every candidate")
    return frozenset(
        model.evaluate(state, intervention)[experiment.target]
        for state in model.enumerate_worlds()
    )


def score_experiment(
    models: Mapping[str, FiniteBooleanSCM], experiment: Experiment
) -> ExperimentScore:
    """Score by minimax surviving-model count, then pairwise ambiguity.

    A candidate survives an outcome if that outcome is possible under at least
    one of its exogenous assignments. Enumeration counts are not probabilities.
    """
    if len(models) < 2:
        raise SCMError("At least two candidate models are required")
    if any(not name for name in models):
        raise SCMError("Candidate model names must be non-empty")
    predictions = {
        name: _possible_outcomes(model, experiment)
        for name, model in sorted(models.items())
    }
    support = []
    worst = pairwise = 0
    for outcome in (False, True):
        survivors = tuple(name for name, possible in predictions.items() if outcome in possible)
        if survivors:
            support.append((outcome, survivors))
            worst = max(worst, len(survivors))
            pairwise += len(survivors) * (len(survivors) - 1) // 2
    return ExperimentScore(experiment, worst, pairwise, tuple(support))


def choose_experiment(
    models: Mapping[str, FiniteBooleanSCM],
    experiments: Sequence[Experiment],
    budget: float | None = None,
) -> ExperimentScore:
    """Choose robust elimination per cost, optionally under a hard cost budget.

    This is a deterministic finite-hypothesis heuristic, not expected
    information gain, Bayesian design, or a statistical-power calculation.
    """
    if not experiments:
        raise SCMError("At least one candidate experiment is required")
    if budget is not None and (
        type(budget) not in (int, float) or not isfinite(budget) or budget <= 0
    ):
        raise SCMError("Budget must be a finite positive number")
    eligible = [
        experiment for experiment in experiments
        if budget is None or experiment.cost <= budget
    ]
    if not eligible:
        raise SCMError("No candidate experiment fits the available budget")
    ranked = [score_experiment(models, experiment) for experiment in eligible]
    ranked.sort(key=lambda score: (
        -score.elimination_per_cost,
        -score.worst_case_eliminated,
        score.pairwise_survivors,
        score.experiment.cost,
        score.experiment.target,
        score.experiment.intervention,
    ))
    return ranked[0]


@dataclass(frozen=True)
class ExperimentSetDiagnosis:
    """What the currently enumerated action set can and cannot distinguish."""

    status: str
    feasible_count: int
    potentially_discriminating_count: int
    robustly_discriminating_count: int
    recommended: ExperimentScore | None


def diagnose_experiment_set(
    models: Mapping[str, FiniteBooleanSCM],
    experiments: Sequence[Experiment],
    budget: float | None = None,
) -> ExperimentSetDiagnosis:
    """Diagnose whether the supplied experiments can distinguish current models.

    Status is scoped to the supplied candidate action set and declared costs:
    it is not a proof of global causal non-identifiability.
    """
    if len(models) < 2:
        raise SCMError("At least two candidate models are required")
    if any(not name for name in models):
        raise SCMError("Candidate model names must be non-empty")
    if budget is not None and (
        type(budget) not in (int, float) or not isfinite(budget) or budget <= 0
    ):
        raise SCMError("Budget must be a finite positive number")
    if not experiments:
        return ExperimentSetDiagnosis("NO_CANDIDATE_EXPERIMENTS", 0, 0, 0, None)

    feasible = [
        experiment for experiment in experiments
        if budget is None or experiment.cost <= budget
    ]
    if not feasible:
        return ExperimentSetDiagnosis("NO_FEASIBLE_EXPERIMENT", 0, 0, 0, None)

    scores = [score_experiment(models, experiment) for experiment in feasible]
    robust = [score for score in scores if score.is_robustly_discriminating]
    potential = [score for score in scores if score.is_potentially_discriminating]

    if robust:
        recommended = sorted(robust, key=lambda score: (
            -score.elimination_per_cost,
            -score.worst_case_eliminated,
            score.pairwise_survivors,
            score.experiment.cost,
            score.experiment.target,
            score.experiment.intervention,
        ))[0]
        status = "ROBUST_DISCRIMINATION_AVAILABLE"
    elif potential:
        recommended = sorted(potential, key=lambda score: (
            -(score.best_case_eliminated / score.experiment.cost),
            -score.best_case_eliminated,
            score.pairwise_survivors,
            score.experiment.cost,
            score.experiment.target,
            score.experiment.intervention,
        ))[0]
        status = "OUTCOME_CONDITIONAL_INFORMATION"
    else:
        recommended = None
        status = "NO_DISCRIMINATING_EXPERIMENT"

    return ExperimentSetDiagnosis(
        status=status,
        feasible_count=len(feasible),
        potentially_discriminating_count=len(potential),
        robustly_discriminating_count=len(robust),
        recommended=recommended,
    )
