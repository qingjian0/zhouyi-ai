# Finite Boolean SCM oracle

A dependency-free exact executor for finite acyclic Boolean structural causal models.

Supports structural equations as truth tables, topological execution, do(X=x) equation replacement, exact abduction over compatible exogenous states, individual counterfactuals preserving the same exogenous state, and three-valued counterfactual determinacy. Equation `noise` inputs are restricted to exogenous variables; endogenous dependencies must be declared as `parents`, so validation and topological execution use the same dependency graph.

It does not discover causal graphs, infer identifiability from observational data, or assign probabilities to enumerated states. Uniform state counts are logical compatibility counts, not real-world probabilities.

Run tests: `python -m unittest discover -s tests -v`

## Active experiment and belief revision

The prototype now includes two research-only components:

- `active_experiment.py`: ranks candidate interventions by worst-case candidate elimination per declared cost, with an optional hard budget. It uses minimax set discrimination and a stable tie-breaker.
- `model_belief.py`: updates a named set of candidate SCMs after an observed intervention outcome, retaining every model under which that outcome remains possible and explicitly rejecting evidence incompatible with all candidates.

Example (run from this directory):

```python
from active_experiment import Experiment, choose_experiment
from model_belief import ModelBelief

belief = ModelBelief.from_models({"mechanism_a": scm_a, "mechanism_b": scm_b})
candidates = [
    Experiment.create({"X": False}, "Y"),
    Experiment.create({"X": True}, "Y"),
]
choice = choose_experiment(dict(belief.candidates), candidates)
# After performing the selected intervention and observing its outcome:
belief = belief.update(choice.experiment, observed_outcome=True)
```

This is a finite, deterministic, Boolean, non-probabilistic hypothesis-set loop. Experiment costs are caller-supplied abstract units; the selector does not estimate real-world costs, intervention probabilities, statistical power, or sample sizes, discover candidate mechanisms from raw language, or guarantee identifiability. An outcome is treated as possible if at least one enumerated exogenous assignment produces it; enumeration counts are not probabilities.

## Paired rule/narrative benchmark generator

`narrative_dataset.py` generates deterministic finite Boolean SCM tasks and renders each case in two aligned forms:

- `rule_representation`: explicit parity equations, factual observations, and an intervention query.
- `narrative_representation`: corresponding natural-language mechanism statements, facts, and the same query.
- `oracle`: exact determinate/underdetermined result and compatible-world counts from the SCM executor.
- `provenance`: generator version, synthetic-data marker, and explicit indication that no real-world probabilities or interventions are claimed.

Example:

```python
from narrative_dataset import generate_cases

cases = generate_cases(seed=17, count=100)
```

This first generator deliberately uses a narrow, compositional language template so semantic equivalence can be checked exactly. It is a controlled test of representation grounding, not a substitute for broad human-written narrative evaluation. Train/dev/test splits should be separated by generator seeds and mechanism/template families; do not randomly split paraphrases of the same underlying SCM across partitions.

The active selector reports both **worst-case guaranteed elimination** and **best-case possible elimination**. These differ when an outcome is informative only in some branches. A zero worst-case gain does not mean every possible outcome is uninformative. Costs are caller-supplied abstract units; the selector is not a statistical experiment designer.

`diagnose_experiment_set(...)` distinguishes four cases: no proposed experiments, no experiment affordable under the supplied budget, no candidate action that can distinguish any current model, and information that is only outcome-conditional versus robustly discriminating. The last distinction prevents a zero worst-case gain from being misreported as zero possible information. A "no discriminating experiment" result applies only to the enumerated action set; it is not proof of global non-identifiability.


## Unit-aware longitudinal evidence compatibility

`longitudinal_belief.py` adds an exact finite set-valued evidence ledger with explicit:

- `unit_id` and integer `time`;
- separate `observation`, `intervention`, and `counterfactual` record kinds;
- stable latent assignments shared across all records for one unit;
- process-noise assignments shared within a unit and `process_context`;
- independently enumerated measurement noise for each evidence record;
- joint-history candidate filtering, including cross-time constraints;
- same-unit, non-future observation references for counterfactual records.

The candidate supplies separate latent-transition and measurement functions. The latent function receives the full record, stable assignment, context-specific process assignment, and prior latent values keyed by earlier record IDs; this permits explicit lagged-state transitions without making same-time record ordering causal. It must implement the intended intervention semantics. By default, records at the same unit/time share a process context; callers may explicitly set a context to express a different shared-world assumption. A counterfactual at the same time can reuse the factual process context, while a future-time counterfactual can use a distinct process context and therefore a distinct time-specific process disturbance.

A `counterfactual` record is an oracle-labelled hypothetical constraint for synthetic evaluation, not a directly observed real-world outcome. Its outcome may filter candidates only when supplied independently by a simulator/environment oracle; ordinary model-generated counterfactual predictions must not be fed back as evidence. This module is an exact Boolean compatibility oracle, not a statistical longitudinal estimator. It does not estimate latent distributions, causal effects, uncertainty intervals, sample sizes, or posterior probabilities. Stable assignments are existentially checked per unit, not pooled across units. Measurement noise is not shared across records. The number of compatible assignments is never interpreted as a probability. The implementation is exponential in the number of Boolean noise variables and is intended for small, auditable tests.

Run the complete suite from this directory:

```sh
python -m unittest discover -s tests -v
```

## Same-mechanism YES / NO / UNKNOWN diagnostic triads

`generate_diagnostic_triad(seed, case_index)` creates three counterfactual questions over one identical SCM and factual world:

- YES and NO share all factual observations but use opposite interventions on the first endogenous variable.
- UNKNOWN uses the YES intervention after removing the target variable's critical factual observation.
- Each endogenous variable has its own exogenous noise input, so the removed target fact leaves exactly the target noise state unresolved.
- Every variant carries a solver-derived oracle label, compatible-world counts, and explicit synthetic provenance. No world-count-to-probability conversion is performed.

This is still a controlled Boolean template benchmark. It tests exact answer preservation and evidence sensitivity, not unrestricted narrative comprehension or real-world causal identification.

## Controlled narrative parser baseline

`controlled_narrative_parser.py` parses only the exact narrow grammar emitted by `narrative_dataset.py`, reconstructs a finite SCM, abducts compatible exogenous assignments, and executes the counterfactual. Unsupported language fails closed. Tests compare the parser's labels and compatible-world counts against the source oracle across paired cases and YES/NO/UNKNOWN triads.

This parser is a deterministic upper-bound/control for the generated template language. It is not an NLP model and provides no evidence of unrestricted narrative comprehension, coreference resolution, implicit-cause extraction, or robust real-world language grounding.
