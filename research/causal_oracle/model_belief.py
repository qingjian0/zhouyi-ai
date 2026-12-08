"""Set-valued belief revision over competing finite SCM hypotheses."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

try:
    from .active_experiment import Experiment, _possible_outcomes
    from .finite_scm import FiniteBooleanSCM, SCMError
except ImportError:
    from active_experiment import Experiment, _possible_outcomes
    from finite_scm import FiniteBooleanSCM, SCMError


class NoCompatibleModels(SCMError):
    """The new evidence contradicts every currently retained candidate model."""


@dataclass(frozen=True)
class Observation:
    experiment: Experiment
    outcome: bool


@dataclass(frozen=True)
class ModelBelief:
    """A non-probabilistic set of candidate mechanisms consistent with evidence."""

    candidates: tuple[tuple[str, FiniteBooleanSCM], ...]
    history: tuple[Observation, ...] = ()
    eliminated: tuple[str, ...] = ()

    @classmethod
    def from_models(cls, models: Mapping[str, FiniteBooleanSCM]) -> "ModelBelief":
        if not models or any(not name for name in models):
            raise SCMError("At least one named candidate model is required")
        return cls(tuple(sorted(models.items())))

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.candidates)

    def update(self, experiment: Experiment, observed_outcome: bool) -> "ModelBelief":
        """Retain only models for which the observed outcome is logically possible."""
        if type(observed_outcome) is not bool:
            raise SCMError("Observed outcome must be bool")
        retained = []
        newly_eliminated = []
        for name, model in self.candidates:
            if observed_outcome in _possible_outcomes(model, experiment):
                retained.append((name, model))
            else:
                newly_eliminated.append(name)
        if not retained:
            raise NoCompatibleModels(
                "Observation is incompatible with every retained candidate model"
            )
        return ModelBelief(
            candidates=tuple(retained),
            history=self.history + (Observation(experiment, observed_outcome),),
            eliminated=self.eliminated + tuple(newly_eliminated),
        )
