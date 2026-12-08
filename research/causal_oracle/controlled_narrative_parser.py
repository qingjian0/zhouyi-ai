"""Strict parser for the controlled narrative grammar emitted by narrative_dataset.

This is an exact template baseline, not an unrestricted natural-language parser.
Unsupported constructions fail closed rather than being guessed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from .finite_scm import (
        CounterfactualResult,
        Equation,
        FiniteBooleanSCM,
        SCMError,
    )
except ImportError:
    from finite_scm import CounterfactualResult, Equation, FiniteBooleanSCM, SCMError


class NarrativeParseError(SCMError):
    """The input is outside the explicitly supported controlled grammar."""


@dataclass(frozen=True)
class ParsedNarrative:
    model: FiniteBooleanSCM
    factual_observations: dict[str, bool]
    intervention: dict[str, bool]
    target: str
    result: CounterfactualResult


_ONE_INPUT = re.compile(
    r"(X\d+) is true exactly when (U\d+) is (true|false)\."
)
_TWO_INPUTS = re.compile(
    r"(X\d+) is true exactly when an (odd|even) number of "
    r"(X\d+) and (U\d+) are true\."
)
_FACT = re.compile(r"(X\d+) was (true|false)")
_ACTION = re.compile(
    r"Suppose an intervention had set (X\d+) to (true|false)\."
)
_QUERY = re.compile(
    r"Under that intervention, would (X\d+) have been true\?"
)


def _parse_equation(sentence: str) -> tuple[str, Equation]:
    one = _ONE_INPUT.fullmatch(sentence)
    if one:
        target, noise, truth = one.groups()
        true_input = truth == "true"
        outputs = tuple(value == true_input for value in (False, True))
        return target, Equation((), (noise,), outputs)

    two = _TWO_INPUTS.fullmatch(sentence)
    if two:
        target, parity, parent, noise = two.groups()
        outputs = tuple(
            ((int(parent_value) + int(noise_value)) % 2 == 1)
            if parity == "odd"
            else ((int(parent_value) + int(noise_value)) % 2 == 0)
            for parent_value in (False, True)
            for noise_value in (False, True)
        )
        return target, Equation((parent,), (noise,), outputs)

    raise NarrativeParseError(f"Unsupported mechanism sentence: {sentence}")


def parse_controlled_narrative(text: str) -> ParsedNarrative:
    """Parse one generator-produced narrative and execute its counterfactual.

    The accepted grammar supports one exogenous input for root variables and
    one endogenous parent plus one exogenous input for later variables.
    It does not support arbitrary prose, multiple clauses, negation scope,
    implicit causes, coreference, or unmentioned background assumptions.
    """
    if not isinstance(text, str) or not text.strip():
        raise NarrativeParseError("Narrative must be a non-empty string")
    marker = " The observed facts were: "
    if text.count(marker) != 1:
        raise NarrativeParseError("Expected exactly one factual-evidence section")
    mechanism_text, tail = text.split(marker, 1)
    if ". " not in tail:
        raise NarrativeParseError("Missing action and query after factual evidence")
    facts_text, remainder = tail.split(". ", 1)
    if ". " not in remainder:
        raise NarrativeParseError("Missing query after intervention statement")
    action_text, query_text = remainder.split(". ", 1)
    action_text = action_text + "."

    sentences = [
        sentence.strip() + "."
        for sentence in mechanism_text.split(". ")
        if sentence.strip()
    ]
    if not sentences:
        raise NarrativeParseError("No mechanism sentences were provided")

    equations: dict[str, Equation] = {}
    exogenous = set()
    for sentence in sentences:
        target, equation = _parse_equation(sentence)
        if target in equations:
            raise NarrativeParseError(f"Duplicate structural equation: {target}")
        equations[target] = equation
        exogenous.update(equation.noise)

    facts: dict[str, bool] = {}
    if facts_text.strip():
        for item in facts_text.split("; "):
            match = _FACT.fullmatch(item.strip())
            if not match:
                raise NarrativeParseError(f"Unsupported factual statement: {item}")
            variable, value = match.groups()
            if variable in facts:
                raise NarrativeParseError(f"Duplicate factual observation: {variable}")
            facts[variable] = value == "true"

    action = _ACTION.fullmatch(action_text.strip())
    query = _QUERY.fullmatch(query_text.strip())
    if action is None or query is None:
        raise NarrativeParseError("Unsupported intervention or counterfactual query")
    intervention_variable, intervention_value = action.groups()
    (target,) = query.groups()

    model = FiniteBooleanSCM(tuple(sorted(exogenous)), equations)
    result = model.counterfactual(
        facts,
        {intervention_variable: intervention_value == "true"},
        target,
    )
    return ParsedNarrative(
        model=model,
        factual_observations=facts,
        intervention={intervention_variable: intervention_value == "true"},
        target=target,
        result=result,
    )
