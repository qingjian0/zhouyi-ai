# CPG-EI Xiang–Shu–Li Native Core v1

**Status:** research-backed architecture contract and first data-schema increment  
**Branch base:** native Classiang streaming/shared-core work  
**Scope:** integrate 象、数、理 into one evidence-grounded CPG-EI computation system without replacing the native language branch or duplicating the Gold admission pipeline.

## 1. Decision

Adopt 象数理 as a first-class triadic representation in Zhouyi-AI.

Do not implement it as:
- three independent models that exchange prose;
- a prompt template or a list of 易学 keywords;
- a fixed 64-hexagram lookup table presented as general intelligence;
- a numeric-string embedding that loses units, scale, uncertainty and order;
- an unverified rule base that can promote model hypotheses into Gold.

The three views must refer to the same typed entities, relations, quantities, contexts and evidence. Their predictions must be able to constrain and falsify one another.

### Canonical semantics

| View | Core question | Native representation | Main computations |
|---|---|---|---|
| 象 (Xiang) | What objects, states, attributes and relations are present? | Existing evidence-bound SymbolGraph, typed roles and hyperedges | Recognition, abstraction, role binding, analogy, graph completion |
| 数 (Shu) | What is measurable, ordered, counted, changing or uncertain? | Typed numeric observations with units, dimensions, intervals, time and provenance | Arithmetic, comparison, estimation, trend, probability, uncertainty propagation |
| 理 (Li) | What rules, conditions, mechanisms or invariants govern the state? | Explicit operators, preconditions, postconditions, scope, order and evidence | Composition, constraint propagation, deduction, counterfactuals, invariant checks and revision |

The terms have two compatible readings: an epistemic computational decomposition (representation / measurement / governing relations), and domain-specific traditional 象数理 frameworks. The former is the general architecture; the latter is a knowledge domain with explicit provenance and interpretation scope.

## 2. What the live repository and model artifacts establish

The current native language branch uses a 259-ID UTF-8 byte vocabulary, a causal GRU sequence backbone, a per-position Classiang slot workspace, factorized slot-subset interaction, a next-byte head and four-offset parallel-span predictions. The expanded 64-dimension / 2-layer / 16-slot candidate has 223,119 parameters and was trained for two epochs.

The 2026-12-06 expanded training artifacts show why architecture work must precede more blind data scaling:

| Cohort | Train / dev records | Validation PPL | Unique-character ratio | Bigram repeat | Trigram repeat |
|---|---:|---:|---:|---:|---:|
| CC0 | 9,666 / 147 | 8.44 | 47.84% | 30.14% | 15.98% |
| CC BY-SA 4.0 | 561 / 79 | 10.97 | 8.68% | 84.62% | 79.61% |

Both generation reports had zero exact serial/parallel output matches. The CC BY-SA serial output had 98.11% maximum pairwise common-span overlap. The CC0 parallel decoder also had substantially more repetition than its serial decoder. These are generation-degeneration diagnostics, not semantic-quality measurements.

Important boundaries:
- The artifacts are unsupervised byte-language-model pretraining, not semantic Gold.
- The training report explicitly says no M19 Gold was used.
- Lower validation perplexity does not establish meaning, relational reasoning, numerical competence or CPG-EI capability.
- The parallel offset head is trained with future-byte targets but its block proposals are produced from a shared pre-block state. It is a blockwise proposal mechanism, not proof of independent semantic composition.

The source-code audit also finds:
- Xiang-like assets already exist: evidence-bound SymbolGraph, named roles, contexts, relation invariants and role transforms.
- Li-like assets already exist: CPG-EI relation operators, native relational composition, explicit order contracts, context constraints, counterexample revision and OOD abstention.
- Shu is the weakly represented view: native graph attributes are strings, and current relational tokenization treats attribute values categorically. There is no general typed numeric observation with units, dimension, uncertainty, temporal alignment and arithmetic semantics in the shared native state.
- The joint text/structure path has a differentiable structural encoder and alignment projection, but actual paired supervision remains gated by admitted records. Unsupervised byte pretraining cannot be treated as XSL grounding.

Therefore the missing step is not another symbol table or another rule catalogue. It is a typed numerical view and a trainable triadic bridge over shared references.

## 3. Canonical computation model

Let:
- \(X_t\) be the evidence-grounded Xiang graph state;
- \(S_t\) be typed quantitative state;
- \(L_t\) be executable Li operators and constraints;
- \(C_t\) be explicit context and scope;
- \(M_t\) be retrieved episodic/source memory.

The model maintains one shared state, while preserving the three typed projections:

\[
Z_t = F_\theta(X_t,S_t,L_t,C_t,M_t)
\]

The views are not concatenated once and forgotten. Each view proposes updates, and the other views test them:

\[
\hat S_{t+1}=f_{XS}(X_t,Z_t,C_t)
\]
\[
\hat L_{t+1}=f_{XSL}(X_t,S_t,Z_t,C_t)
\]
\[
\hat X_{t+1}=f_{SL}(S_t,L_t,Z_t,C_t)
\]

A prediction is accepted only to the extent that its evidence, scope and cross-view constraints support it. Missing views are represented as missing, not hallucinated. A contradiction produces a counterexample or abstention, not a silent average.

A candidate objective is:

\[
\mathcal L =
\lambda_{\rm text}\mathcal L_{\rm text}
+\lambda_X\mathcal L_X
+\lambda_S\mathcal L_S
+\lambda_L\mathcal L_L
+\lambda_{\rm cross}\mathcal L_{\rm cross}
+\lambda_{\rm calibration}\mathcal L_{\rm calibration}
\]

Where:
- \(\mathcal L_{\rm text}\): native byte/token language modeling;
- \(\mathcal L_X\): typed symbol, role and relation prediction;
- \(\mathcal L_S\): quantity reconstruction, unit/dimension consistency, interval calibration and temporal prediction;
- \(\mathcal L_L\): operator selection, pre/postcondition prediction and compositional rule learning;
- \(\mathcal L_{\rm cross}\): cross-view consistency and cycle prediction;
- \(\mathcal L_{\rm calibration}\): uncertainty, selective prediction and abstention.

The loss weights must be calibrated from measured gradients and held-out task performance; do not hard-code the assumption that all six losses should contribute equally.

### Required numerical contract

A quantity is not merely a string such as height=12.5. It must carry:
- subject symbol and predicate;
- decimal magnitude without implicit rounding;
- unit and seven SI base-dimension exponents;
- observation kind (exact, measured, estimated, ordinal, ratio, probability or count);
- optional uncertainty interval and confidence;
- time index and context;
- evidence references;
- derivation operator, when model-derived.

Unit conversion must be explicit and versioned. Addition/comparison of incompatible dimensions must fail closed. Approximate values and confidence intervals must remain distinguishable from exact values.

### Implemented deterministic numeric execution v1

The first executable arithmetic layer is `prototype/classiang_native_xsl_math.py`:

- `UnitRegistry` binds unit symbols to a registry version, SI dimension vector and positive multiplicative conversion factor. The initial `zhouyi-si-units-v1` registry includes selected SI base and derived units plus cm/mm/km, ms/min/h, g, L and km/h. A SHA-256 digest of the complete registry definitions is also bound to every computed quantity; reusing a version label with different unit definitions is rejected.
- `to_si` normalizes a `NumericObservation` to SI with `Decimal`; it rejects unknown units, dimension mismatch, non-finite values, invalid intervals and unsupported registry definitions.
- `convert_quantity` converts only between registered units with identical dimensions and the same registry version and digest.
- Addition/subtraction require identical dimensions. Multiplication/division compose dimension exponents. Division rejects a zero denominator and any known denominator interval containing zero.
- Interval bounds use conservative endpoint arithmetic. Unknown intervals remain unknown; estimated/measured point values are not silently promoted to exact intervals. Exact observations become point intervals.
- Arithmetic/comparison also requires matching time index and context. Results preserve the union of subject-symbol IDs, source quantity IDs and evidence IDs, plus time/context and the unit-registry digest. A cross-time or cross-context calculation must use an explicit temporal/context operator instead of silently mixing records.
- The reported confidence is the minimum input confidence as a conservative provenance floor; it is not a calibrated probability for the arithmetic result.
- Results retain source quantity IDs, evidence IDs, registry version and explicit derivation-operator ID.

Affine units (including Celsius and Fahrenheit) are intentionally excluded from v1. Their offsets require distinguishing absolute temperature from temperature differences; accepting them as simple scale factors would be incorrect. Add them only after introducing that semantic distinction.

The numeric executor is deterministic infrastructure, not a learned numerical encoder. It should be the exact-operation/verifier path against which a future learned number representation is tested.

### Existing CPG-EI experimental evidence (synthetic only)

The recent mixed-operator workflows produced three useful findings:

1. The exhaustive finite symbolic discovery run evaluated 400 held-out families across train/development/locked partitions. On 80 locked families (640 output functions), it reported 99.9707% locked bit accuracy, 99.53125% full truth-function recovery and 92.03125% exact operator recovery. Teacher-function identifiability on the locked split was only 63.75%; among structurally identifiable functions, operator recovery was 100%. The remaining ambiguity is not fixed by more confident decoding: the available observations do not identify a unique operator.
2. In a compute-accounted 8-family experiment, exhaustive symbolic search reached 99.9023% locked bit accuracy and 98.4375% full truth-table exact recovery in 14.30 s. Full polynomial learning reached 86.1328% locked bit accuracy and 23.6328% exact-state accuracy in 8.41 s. The symbolic-support hybrid reached 90.0391% bit accuracy and 41.2109% exact-state accuracy in 24.32 s. The hybrid improved the learned baseline's exact-state score but remained below symbolic accuracy and cost more wall time in this small experiment.
3. Five-seed polynomial comparisons showed the full interaction basis (86.15% mean locked bit accuracy; 24.92% exact-state accuracy) outperformed unary-only (79.98%; 13.75%) and train-majority (77.72%; 11.37%) controls. This supports including interactions, but does not establish cross-family transfer or open-world discovery.

Decision: retain symbolic finite search as an exact-domain control, neural polynomial/recurrent learners as adaptive proposal candidates, and the hybrid as an experimental compromise. Do not promote any of them to the native foundation-model core based on these results. When multiple operators remain observationally equivalent, the system must preserve the equivalence class or request discriminating evidence rather than fabricate a unique explanation.

### Required rule contract

A Li operator must carry:
- typed input and output references;
- explicit preconditions and postconditions;
- context and scope;
- order only when supported by order evidence;
- evidence references and status;
- confidence and a counterexample/revision trace.

A rule hypothesis is not an adjudicated law. A model prediction is not a fact. The existing M19 → M1 → M2 admission remains the authority for historical-text Gold training; this XSL schema does not mint or replace admission receipts.

## 4. Relationship to existing CPG-EI and YiXiang assets

Reuse rather than fork:
- SymbolGraph and classiang_native.py for Xiang objects, roles, relations and evidence;
- classiang_native_operator_model.py for the first native relational-composition baseline;
- cpg_ei_relation_operators.py for existing finite operator semantics;
- yixiang_role_transform.py for explicit argument transforms;
- yixiang_role_conditioned_transfer.py and yixiang_relation_invariants.py for scope, context, role and invariant checks;
- classiang_native_admission.py and M1/M2 verification for Gold admission;
- classiang_native_language.py for the native language sequence branch;
- classiang_native_joint.py for the existing differentiable language/structure joint-training path.

The new numeric view must not duplicate the evidence ledger or create a second Gold gate.

The first schema increment is prototype/classiang_native_xsl.py:
- NumericObservation;
- PrincipleOperator;
- XSLFrame;
- validate_xsl_frames.

This is intentionally a typed data/provenance contract, not a claim that the triadic neural encoder or trained XSL foundation model already exists.

## 5. Architecture candidate to compare

Do not assume that a larger GRU or a Transformer replacement alone solves the measured failure.

Compare three model candidates under matched data and compute budgets:

1. **Native recurrent baseline:** current causal GRU + Classiang slot workspace + current heads. Keep as the control.
2. **Triadic operator core:** typed Xiang graph encoder + typed numerical encoder + learned Li operator transitions, coupled through a shared sparse hypergraph/message-passing state. Use the native language model as a language interface rather than forcing all reasoning through byte autoregression.
3. **Hierarchical memory + triadic core:** the second candidate plus content-addressable, evidence-indexed episodic memory. Recurrent hidden state is a working/control state, not the only place where long-history facts must survive. Retrieve only relevant, provenance-bound records.

The second and third candidates should use sparse, typed, factorized interactions. Dense all-subset expansion is not acceptable as the primary scaling strategy when the number of slots grows. A compute-accounted sparse hyperedge or event-driven operator path is preferable, subject to measured quality and latency.

For parallel generation, retain the existing block proposal as a baseline, but add an iterative generate-then-check/edit candidate:
- propose a set of non-adjacent or future-position candidates;
- verify cross-token, numeric and relational constraints;
- revise only inconsistent positions;
- stop when constraints are satisfied or the declared compute budget is exhausted.

A parallel proposal is not accepted merely because several logits were computed in one forward pass. The benchmark must report actual parallel finalization, dependency violations and quality at matched latency.

## 6. Training sequence

### Stage A — typed data and synthetic identifiability

Use deterministic synthetic tasks to prove that the three views contribute distinct information:
- Xiang-only recognition where numerical values are hidden;
- Shu-only arithmetic and dimensional analysis;
- Li-only operator execution with known inputs;
- X+S tasks where rules are missing;
- X+L tasks where quantitative values are hidden;
- S+L tasks where the objects/roles are ambiguous;
- X+S+L tasks where the correct answer is identifiable only from all three.

Construct pairwise-marginal-preserving and hard-negative controls. If an XSL model succeeds when one view is shuffled or removed, investigate leakage before claiming triadic reasoning.

### Stage B — numerical grounding

Train typed numeric encoders on source-grounded measurements and controlled arithmetic:
- exact arithmetic and unit conversion;
- interval and uncertainty propagation;
- time-series ordering and change;
- monotonicity, conservation and dimensional consistency;
- numeric outliers and contradictory measurements;
- missing values and explicit UNKNOWN.

Do not infer quantities from a classical text span unless the extraction is grounded in an exact M1 span and a reviewed annotation.

### Stage C — operator and cross-view learning

Train Li operators on explicit role/order/scope annotations and evidence-bound counterexamples. Align:
- symbol/role predictions with measured quantities;
- numeric changes with operator preconditions and effects;
- predicted observations with observed X states;
- operator predictions with independent rule labels.

Use the current CPG-EI and YiXiang modules as explicit baselines and controls, not duplicated implementations.

### Stage D — joint foundation-model training

Only after A–C pass:
- initialize the language branch from its own eligible source-text checkpoint;
- initialize X/S/L encoders from their independently validated checkpoints;
- join them through shared object/relation/quantity references;
- use paired, admitted records for cross-view losses;
- use distinct train, validation and locked-test partitions;
- track loss scale, gradient norms, negative transfer, forgetting and calibration by view.

CC0 and CC BY-SA cohorts must remain license-isolated. A source-text checkpoint is not semantic Gold and must not be silently warm-started across incompatible objective/provenance contracts.

## 7. Falsifiable acceptance suite

Every benchmark needs matched baselines, parameter/compute budgets, multiple seeds, confidence intervals and an untouched locked-test split.

| Test family | What it proves | Required controls |
|---|---|---|
| Numeric grounding | Correct magnitude, unit, dimension and uncertainty use | Unit swaps, scale shifts, noisy values |
| Operator execution | Preconditions/effects and relation composition | Operator shuffle, role permutation |
| Triadic necessity | XSL combination adds information beyond any pair | X-only, S-only, L-only, XS, XL, SL |
| Cross-view cycle | Predicted state in one view is consistent with the other two | Break one mapping at a time |
| Compositional OOD | Reuse learned operators on held-out compositions | Held-out operator and source families |
| Temporal reasoning | Use order and time evidence rather than sorted IDs | Time reversal, gaps, missing observations |
| Counterexample revision | Fix the responsible operator without global drift | Unrelated-domain retention test |
| Uncertainty and abstention | Reject unsupported or out-of-scope conclusions | OOD, conflicting evidence, low coverage |
| Long-history retrieval | Retrieve precise evidence from old stream segments | Position, distractor and memory-size sweeps |
| Parallel generation | Real parallelism without dependency collapse | Serial baseline, matched latency and constraint checks |

Acceptance requires:
1. XSL beats the strongest pairwise ablation on locked compositional OOD tasks, with a confidence interval that excludes zero improvement.
2. Shuffling or deleting the relevant view removes the gain.
3. Numeric dimensional consistency and evidence lineage are never worse than the symbolic baseline.
4. Unknown/OOD calibration is no worse than the matched baseline.
5. Counterexample revision improves the target case without unacceptable unrelated-task regression.
6. Language generation must pass anti-collapse and semantic task gates; low PPL or diverse character output alone does not count.
7. The reported gain remains after matching parameter count, training tokens, search budget and inference compute.

Thresholds should be preregistered after a small pilot and before the locked-test is opened.

## 8. Traditional YiXiang material: correct integration boundary

Use traditional material as a source of structured, domain-specific hypotheses:
- Yijing lines/hexagrams: represent line polarity, position, trigram/hexagram identity and transformations as explicit discrete structures.
- Hetu/Luoshu: represent the stated number arrangements and their claimed relations as finite combinatorial objects.
- Huangji Jingshi: encode explicit period/sequence claims with the relevant edition, interpretive lineage, time scale and scope.
- Commentaries: retain author, era, school, source witness and whether a statement is original text, annotation or later interpretation.

Do not:
- equate a traditional numerical correspondence with a physical measurement;
- treat every number as a universal causal variable;
- flatten different commentarial schools into one label;
- turn symbolic correlation into causal evidence;
- train on uncertain text/edition/rights status as Gold.

This allows Zhouyi-AI to learn and compare traditional systems rigorously while remaining able to reject unsupported generalization.

## 9. External research signals

Recent work supports the direction but does not validate this project by analogy:
- NSF-SRL (TPAMI, 2026) jointly models neural predictions, latent predicates and first-order rules, targeting the gap between continuous representations and symbolic composition.
- Work on recurrent language models shows that fixed-size recurrent state can bottleneck precise long-context retrieval.
- 2026 diffusion-language-model studies report that parallel token prediction can weaken token dependencies and that generate-then-edit is a promising alternative.
- ARC compositional neuro-symbolic work illustrates the value of separating grounded object abstraction, neural candidate proposals and symbolic consistency checks.

These findings justify controlled comparisons, not copying a specific architecture or claiming superiority.

## 9.1 External research signals and architectural implications

- [Efficient Numeracy in Language Models through Single-Token Number Encodings (ICML 2026)](https://proceedings.mlr.press/v306/kreitner26a.html) motivates a learned numerical representation that does not inherit all weaknesses of ordinary multi-token numeral spelling. Zhouyi-AI should compare such a representation against the explicit Decimal/unit executor; the former is learned and approximate, the latter is exact and auditable.
- [PyraMathBench (Findings of ACL 2026)](https://aclanthology.org/2026.findings-acl.1869/) separates numerical processing, abstract number understanding, calculation and word-problem reasoning. The XSL evaluation should similarly report numeric parsing, representation invariance, unit conversion, arithmetic, uncertainty comparison and composed reasoning as separate metrics.
- [Parallelism and Generation Order in Masked Diffusion Language Models (Findings of ACL 2026)](https://aclanthology.org/2026.findings-acl.357/) reports that parallel probabilistic generation can weaken inter-token dependencies and motivates Generate-then-Edit. This supports testing constrained proposal plus local verification rather than assuming wider parallel blocks improve quality.
- [Compositional Neuro-Symbolic Reasoning (2026)](https://arxiv.org/abs/2604.02434) separates object abstraction, candidate transformation proposals and consistency filtering. This is a useful architectural comparison, not evidence that the same gains will transfer to classical text or quantitative CPG-EI tasks.

These publications motivate testable design choices; none validates this repository's model or training data.

## 10. Immediate implementation order

1. Land and test the typed XSL contract without changing existing SymbolGraph schema or Gold admission.
2. Add a numeric encoder and unit/dimension-safe operator primitives behind an adapter.
3. Add synthetic XSL identifiability benchmarks and all view ablations.
4. Integrate the validated triadic encoder into classiang_native_joint.py with explicit paired supervision.
5. Add hierarchical evidence memory and iterative parallel generate-check-edit experiments only after the triadic baseline is stable.
6. Train on eligible, provenance-bound sources; evaluate on held-out tasks and real admitted Gold.

**Completion boundary:** the schema increment is not the XSL model. The project may claim a triadic native model only after the shared trainable encoder, paired supervision, ablation results and locked-test acceptance are delivered.
