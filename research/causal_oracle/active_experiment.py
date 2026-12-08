"""Exact active-experiment selection over a finite set of candidate SCMs.

Ranks interventions by worst-case elimination of candidate mechanisms. Predictions
remain set-valued when exogenous states are unknown; no probabilities are invented.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

try:
    from .finite_scm import FiniteBooleanSCM, SCMError
except ImportError:
    from finite_scm import FiniteBooleanSCM, SCMError


@dataclass(frozen=True)
class Experiment:
    intervention: tuple[tuple[str, bool], ...]
    target: str

    @classmethod
    def create(cls, intervention: Mapping[str, bool], target: str) -> "Experiment":
        if not intervention:
            raise SCMError("Experiment requires at least one intervention")
        if not target:
            raise SCMError("Experiment target must be non-empty")
        if any(type(value) is not bool for value in intervention.values()):
            raise SCMError("Intervention values must be bool")
        return cls(tuple(sorted(intervention.items())), target)


@dataclass(frozen=True)
class ExperimentScore:
    experiment: Experiment
    worst_case_remaining: int
    pairwise_survivors: int
    outcome_support: tuple[tuple[bool, tuple[str, ...]], ...]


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
    models: Mapping[str, FiniteBooleanSCM], experiments: Sequence[Experiment]
) -> ExperimentScore:
    """Choose the minimax-discriminating experiment with stable tie-breaking."""
    if not experiments:
        raise SCMError("At least one candidate experiment is required")
    ranked = [score_experiment(models, experiment) for experiment in experiments]
    ranked.sort(key=lambda score: (
        score.worst_case_remaining,
        score.pairwise_survivors,
        score.experiment.target,
        score.experiment.intervention,
    ))
    return ranked[0]
