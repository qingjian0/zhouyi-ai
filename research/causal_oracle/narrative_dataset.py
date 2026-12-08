"""Deterministic paired rule/narrative SCM benchmark generation.

The generator creates small, exactly specified Boolean SCMs and renders each
mechanism in two semantically aligned forms. It is a controlled grounding
benchmark, not a claim that these templates cover natural language broadly.
"""
from __future__ import annotations

import random
from typing import Any

try:
    from .finite_scm import Equation, FiniteBooleanSCM
except ImportError:
    from finite_scm import Equation, FiniteBooleanSCM


def _parity_outputs(input_count: int, invert: bool) -> tuple[bool, ...]:
    return tuple(bool((index.bit_count() % 2) ^ int(invert))
                 for index in range(2 ** input_count))


def _render_equation(target: str, parents: tuple[str, ...],
                     noise: tuple[str, ...], invert: bool) -> tuple[str, str]:
    inputs = parents + noise
    if not inputs:
        expression = "TRUE" if invert else "FALSE"
        narrative = f"{target} is always {'true' if invert else 'false'}."
        return expression, narrative
    joined = " XOR ".join(inputs)
    expression = f"NOT({joined})" if invert else joined
    if len(inputs) == 1:
        narrative = (
            f"{target} is true exactly when {inputs[0]} is "
            f"{'false' if invert else 'true'}."
        )
    else:
        condition = "an even" if invert else "an odd"
        narrative = (
            f"{target} is true exactly when {condition} number of "
            f"{', '.join(inputs[:-1])} and {inputs[-1]} are true."
        )
    return expression, narrative


def generate_case(seed: int, case_index: int, *,
                  max_endogenous: int = 5,
                  max_exogenous: int = 2) -> dict[str, Any]:
    """Generate one reproducible SCM and paired counterfactual query."""
    if type(seed) is not int or type(case_index) is not int or case_index < 0:
        raise ValueError("seed and non-negative case_index must be integers")
    if not 2 <= max_endogenous <= 8:
        raise ValueError("max_endogenous must be between 2 and 8")
    if not 1 <= max_exogenous <= 4:
        raise ValueError("max_exogenous must be between 1 and 4")

    rng = random.Random((seed << 32) ^ case_index)
    endogenous_count = rng.randint(2, max_endogenous)
    exogenous_count = rng.randint(1, max_exogenous)
    exogenous = tuple(f"U{i}" for i in range(exogenous_count))
    variables = tuple(f"X{i}" for i in range(endogenous_count))

    equations: dict[str, Equation] = {}
    equation_records = []
    rule_lines = []
    narrative_lines = []

    for index, target in enumerate(variables):
        parents = (variables[index - 1],) if index else ()
        # A single exogenous input ensures every equation has a noise source.
        noise = (rng.choice(exogenous),)
        invert = bool(rng.getrandbits(1))
        equation = Equation(
            parents=parents,
            noise=noise,
            outputs=_parity_outputs(len(parents) + len(noise), invert),
        )
        equations[target] = equation
        expression, narrative = _render_equation(target, parents, noise, invert)
        equation_records.append({
            "target": target,
            "parents": list(parents),
            "noise": list(noise),
            "invert": invert,
        })
        rule_lines.append(f"{target} := {expression}")
        narrative_lines.append(narrative)

    scm = FiniteBooleanSCM(exogenous, equations)
    factual_exogenous = {name: bool(rng.getrandbits(1)) for name in exogenous}
    factual_state = scm.evaluate(factual_exogenous)

    # Observe a non-empty, proper subset so some cases retain latent ambiguity.
    observed_count = rng.randint(1, endogenous_count - 1)
    observed_names = sorted(rng.sample(list(variables), observed_count))
    observations = {name: factual_state[name] for name in observed_names}

    # Intervene on an ancestor of the final target and flip its factual value.
    intervention_target = variables[0]
    intervention_value = not factual_state[intervention_target]
    target = variables[-1]
    intervention = {intervention_target: intervention_value}
    result = scm.counterfactual(observations, intervention, target)

    fact_text = "; ".join(
        f"{name} was {'true' if value else 'false'}"
        for name, value in observations.items()
    )
    action_text = (
        f"Suppose an intervention had set {intervention_target} to "
        f"{'true' if intervention_value else 'false'}."
    )
    query_text = (
        f"Under that intervention, would {target} have been true?"
    )
    rule_representation = "\n".join(rule_lines + [
        f"FACTS: {fact_text}",
        f"QUERY: do({intervention_target}="
        f"{str(intervention_value).lower()}); predict {target}.",
    ])
    narrative_representation = " ".join(narrative_lines + [
        f"The observed facts were: {fact_text}.",
        action_text,
        query_text,
    ])

    return {
        "case_id": f"s{seed}-c{case_index}",
        "seed": seed,
        "case_index": case_index,
        "exogenous": list(exogenous),
        "endogenous": list(variables),
        "equations": equation_records,
        "factual_observations": observations,
        "intervention": intervention,
        "target": target,
        "rule_representation": rule_representation,
        "narrative_representation": narrative_representation,
        "oracle": {
            "status": result.status,
            "possible_outcomes": sorted(result.possible_outcomes),
            "positive_worlds": result.positive_worlds,
            "negative_worlds": result.negative_worlds,
            "compatible_worlds": result.compatible_worlds,
        },
        "provenance": {
            "generator": "paired_boolean_scm_v1",
            "synthetic": True,
            "intervention_kind": "simulated_counterfactual",
            "probabilities_inferred": False,
        },
    }


def generate_cases(seed: int, count: int, **kwargs: Any) -> list[dict[str, Any]]:
    """Generate an ordered deterministic collection of paired SCM tasks."""
    if type(count) is not int or count < 1 or count > 10000:
        raise ValueError("count must be an integer between 1 and 10000")
    return [generate_case(seed, index, **kwargs) for index in range(count)]


def generate_diagnostic_triad(
    seed: int,
    case_index: int,
    *,
    max_endogenous: int = 5,
    max_exogenous: int = 5,
) -> dict[str, Any]:
    """Generate same-mechanism YES/NO/UNKNOWN counterfactual variants.

    YES and NO share the same fully observed factual world but use opposite
    interventions on the first variable. UNKNOWN uses the YES intervention
    after removing the target's critical factual observation. Every endogenous
    variable has its own exogenous noise variable so the critical evidence
    removal has an exact, auditable effect.
    """
    if type(seed) is not int or type(case_index) is not int or case_index < 0:
        raise ValueError("seed and non-negative case_index must be integers")
    if type(max_endogenous) is not int or not 2 <= max_endogenous <= 8:
        raise ValueError("max_endogenous must be an integer between 2 and 8")
    if type(max_exogenous) is not int or not 2 <= max_exogenous <= 8:
        raise ValueError("max_exogenous must be an integer between 2 and 8")

    rng = random.Random((seed << 32) ^ case_index ^ 0x5A17)
    variable_count = rng.randint(2, min(max_endogenous, max_exogenous))
    exogenous = tuple(f"U{i}" for i in range(variable_count))
    variables = tuple(f"X{i}" for i in range(variable_count))

    equations: dict[str, Equation] = {}
    equation_records = []
    rule_lines = []
    narrative_lines = []
    for index, target in enumerate(variables):
        parents = (variables[index - 1],) if index else ()
        noise = (exogenous[index],)
        invert = bool(rng.getrandbits(1))
        equations[target] = Equation(
            parents=parents,
            noise=noise,
            outputs=_parity_outputs(len(parents) + 1, invert),
        )
        expression, narrative = _render_equation(target, parents, noise, invert)
        equation_records.append({
            "target": target,
            "parents": list(parents),
            "noise": list(noise),
            "invert": invert,
        })
        rule_lines.append(f"{target} := {expression}")
        narrative_lines.append(narrative)

    scm = FiniteBooleanSCM(exogenous, equations)
    factual_exogenous = {
        name: bool(rng.getrandbits(1)) for name in exogenous
    }
    factual_world = scm.evaluate(factual_exogenous)
    full_facts = {name: factual_world[name] for name in variables}
    target = variables[-1]
    intervention_false = {variables[0]: False}
    intervention_true = {variables[0]: True}
    result_false = scm.counterfactual(full_facts, intervention_false, target)
    result_true = scm.counterfactual(full_facts, intervention_true, target)

    if result_false.status == "DETERMINATE_TRUE":
        yes_intervention, no_intervention = intervention_false, intervention_true
    elif result_true.status == "DETERMINATE_TRUE":
        yes_intervention, no_intervention = intervention_true, intervention_false
    else:
        raise SCMError("Paired intervention construction failed to produce opposite outcomes")

    unknown_facts = dict(full_facts)
    del unknown_facts[target]
    unknown_result = scm.counterfactual(unknown_facts, yes_intervention, target)
    if unknown_result.status != "EVIDENCE_UNDERDETERMINED":
        raise SCMError("Removing the target's critical fact did not produce UNKNOWN")

    mechanism_id = f"triad-s{seed}-c{case_index}"
    mechanism_text = "\n".join(rule_lines)

    def render_variant(label: str, facts: Mapping[str, bool],
                       intervention: Mapping[str, bool],
                       result: Any, evidence_change: str) -> dict[str, Any]:
        fact_text = "; ".join(
            f"{name} was {'true' if value else 'false'}"
            for name, value in sorted(facts.items())
        )
        action_target, action_value = next(iter(intervention.items()))
        action_text = (
            f"Suppose an intervention had set {action_target} to "
            f"{'true' if action_value else 'false'}."
        )
        query_text = f"Under that intervention, would {target} have been true?"
        rule_representation = "\n".join([
            mechanism_text,
            f"FACTS: {fact_text}",
            f"QUERY: do({action_target}={str(action_value).lower()}); predict {target}.",
        ])
        narrative_representation = " ".join(
            narrative_lines + [
                f"The observed facts were: {fact_text}.",
                action_text,
                query_text,
            ]
        )
        return {
            "label": label,
            "factual_observations": dict(facts),
            "intervention": dict(intervention),
            "target": target,
            "rule_representation": rule_representation,
            "narrative_representation": narrative_representation,
            "evidence_change": evidence_change,
            "oracle": {
                "status": result.status,
                "possible_outcomes": sorted(result.possible_outcomes),
                "positive_worlds": result.positive_worlds,
                "negative_worlds": result.negative_worlds,
                "compatible_worlds": result.compatible_worlds,
            },
        }

    yes_result = scm.counterfactual(full_facts, yes_intervention, target)
    no_result = scm.counterfactual(full_facts, no_intervention, target)
    variants = {
        "yes": render_variant(
            "YES", full_facts, yes_intervention, yes_result, "full_factual_evidence"
        ),
        "no": render_variant(
            "NO", full_facts, no_intervention, no_result, "opposite_intervention"
        ),
        "unknown": render_variant(
            "UNKNOWN", unknown_facts, yes_intervention, unknown_result,
            f"removed_critical_fact:{target}",
        ),
    }
    return {
        "source_case_id": mechanism_id,
        "exogenous": list(exogenous),
        "endogenous": list(variables),
        "equations": equation_records,
        "variants": variants,
        "provenance": {
            "generator": "paired_boolean_scm_triad_v1",
            "synthetic": True,
            "same_mechanism": True,
            "yes_no_share_factual_world": True,
            "unknown_created_by_critical_evidence_removal": True,
            "probabilities_inferred": False,
        },
    }
