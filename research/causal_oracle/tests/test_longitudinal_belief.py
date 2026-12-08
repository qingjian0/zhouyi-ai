import unittest

from longitudinal_belief import (
    EvidenceRecord,
    FiniteDynamicCandidate,
    LongitudinalBelief,
)
from model_belief import NoCompatibleModels
from finite_scm import SCMError


def identity_measurement(record, latent, measurement):
    return latent


def candidate(name, stable=(), process=(), measurement=(), latent=None, observe=None):
    return FiniteDynamicCandidate(
        name=name,
        stable_variables=tuple(stable),
        process_variables=tuple(process),
        measurement_variables=tuple(measurement),
        latent_fn=latent or (lambda record, unit, time, prior: False),
        measurement_fn=observe or identity_measurement,
    )


def record(record_id, unit, time, outcome, **kwargs):
    return EvidenceRecord.create(
        record_id, unit, time, "Y", outcome, **kwargs
    )


class LongitudinalBeliefTests(unittest.TestCase):
    def test_stable_latent_is_shared_across_time_within_unit(self):
        model = candidate(
            "stable",
            stable=("trait",),
            latent=lambda record, stable, process, prior: stable["trait"],
        )
        belief = LongitudinalBelief.from_models({"stable": model})
        belief = belief.update(record("r1", "unit-a", 0, True))
        with self.assertRaises(NoCompatibleModels):
            belief.update(record("r2", "unit-a", 1, False))

    def test_stable_latents_are_independent_across_units(self):
        model = candidate(
            "stable",
            stable=("trait",),
            latent=lambda record, stable, process, prior: stable["trait"],
        )
        belief = LongitudinalBelief.from_models({"stable": model})
        belief = belief.update(record("r1", "unit-a", 0, True))
        belief = belief.update(record("r2", "unit-b", 0, False))
        self.assertEqual(belief.model_names, ("stable",))
        self.assertEqual(len(belief.history), 2)

    def test_process_noise_can_change_across_time(self):
        model = candidate(
            "dynamic",
            process=("shock",),
            latent=lambda record, stable, process, prior: process["shock"],
        )
        belief = LongitudinalBelief.from_models({"dynamic": model})
        belief = belief.update(record("r1", "unit-a", 0, True))
        belief = belief.update(record("r2", "unit-a", 1, False))
        self.assertEqual(belief.model_names, ("dynamic",))

    def test_process_noise_is_shared_within_same_unit_context(self):
        model = candidate(
            "dynamic",
            process=("shock",),
            latent=lambda record, stable, process, prior: process["shock"],
        )
        belief = LongitudinalBelief.from_models({"dynamic": model})
        belief = belief.update(record("r1", "unit-a", 4, True))
        with self.assertRaises(NoCompatibleModels):
            belief.update(record("r2", "unit-a", 4, False))

    def test_measurement_noise_is_independent_per_record(self):
        model = candidate(
            "measurement",
            measurement=("flip",),
            latent=lambda record, stable, process, prior: False,
            observe=lambda record, latent, measurement: latent ^ measurement["flip"],
        )
        belief = LongitudinalBelief.from_models({"measurement": model})
        belief = belief.update(record("r1", "unit-a", 0, True))
        belief = belief.update(record("r2", "unit-a", 0, False))
        self.assertEqual(belief.model_names, ("measurement",))

    def test_intervention_and_counterfactual_are_explicit_record_kinds(self):
        def latent(record, stable, process, prior):
            if record.kind in ("intervention", "counterfactual"):
                return record.intervention_map["X"]
            return False

        model = candidate("do", latent=latent)
        belief = LongitudinalBelief.from_models({"do": model})
        factual = record("factual", "unit-a", 0, False)
        belief = belief.update(factual)
        intervention = record(
            "do-x", "unit-a", 0, True,
            kind="intervention", intervention={"X": True},
        )
        belief = belief.update(intervention)
        counterfactual = record(
            "cf-x", "unit-a", 0, True,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("factual",),
            process_context="time:0",
        )
        belief = belief.update(counterfactual)
        self.assertEqual(belief.model_names, ("do",))

    def test_counterfactual_requires_same_unit_factual_reference(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        belief = belief.update(record("f1", "unit-a", 0, False))
        invalid = record(
            "cf", "unit-b", 1, False,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("f1",),
        )
        with self.assertRaises(SCMError):
            belief.update(invalid)

    def test_counterfactual_requires_known_factual_reference(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        invalid = record(
            "cf", "unit-a", 1, False,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("missing",),
        )
        with self.assertRaises(SCMError):
            belief.update(invalid)

    def test_lagged_state_can_depend_on_prior_latent_record(self):
        def transition(record, stable, process, prior):
            if record.time == 0:
                return False
            return prior["state-at-zero"]

        model = candidate("lagged", latent=transition)
        belief = LongitudinalBelief.from_models({"lagged": model})
        belief = belief.update(EvidenceRecord.create(
            "state-at-zero", "unit-a", 0, "X", False
        ))
        belief = belief.update(EvidenceRecord.create(
            "state-at-one", "unit-a", 1, "Y", False
        ))
        self.assertEqual(belief.model_names, ("lagged",))

    def test_non_counterfactual_records_cannot_carry_reference_ids(self):
        with self.assertRaises(SCMError):
            EvidenceRecord.create(
                "observation-with-ref", "unit-a", 0, "Y", False,
                reference_ids=("some-record",),
            )

    def test_counterfactual_cannot_reference_intervention_as_factual(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        belief = belief.update(record(
            "do", "unit-a", 0, False,
            kind="intervention", intervention={"X": False},
        ))
        invalid = record(
            "cf", "unit-a", 1, False,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("do",),
        )
        with self.assertRaises(SCMError):
            belief.update(invalid)

    def test_counterfactual_cannot_reference_future_observation(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        belief = belief.update(record("future", "unit-a", 2, False))
        invalid = record(
            "cf", "unit-a", 1, False,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("future",),
        )
        with self.assertRaises(SCMError):
            belief.update(invalid)

    def test_duplicate_record_ids_are_rejected(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        belief = belief.update(record("same", "unit-a", 0, False))
        with self.assertRaises(SCMError):
            belief.update(record("same", "unit-a", 1, False))

    def test_counterfactual_constraints_do_not_become_prior_temporal_state(self):
        def latent(record, stable, process, prior):
            if record.kind == "counterfactual":
                return True
            if record.time == 0:
                return False
            return "cf-label" not in prior

        model = candidate("no-hypothetical-state-leak", latent=latent)
        belief = LongitudinalBelief.from_models({"no-hypothetical-state-leak": model})
        belief = belief.update(record("factual", "unit-a", 0, False))
        belief = belief.update(record(
            "cf-label", "unit-a", 0, True,
            kind="counterfactual",
            intervention={"X": True},
            reference_ids=("factual",),
        ))
        belief = belief.update(record("future", "unit-a", 1, True))
        self.assertEqual(
            belief.model_names, ("no-hypothetical-state-leak",)
        )

    def test_no_probability_is_inferred_from_assignment_counts(self):
        model = candidate("constant")
        belief = LongitudinalBelief.from_models({"constant": model})
        self.assertFalse(hasattr(belief, "posterior"))
        self.assertFalse(hasattr(belief, "probabilities"))


if __name__ == "__main__":
    unittest.main()
