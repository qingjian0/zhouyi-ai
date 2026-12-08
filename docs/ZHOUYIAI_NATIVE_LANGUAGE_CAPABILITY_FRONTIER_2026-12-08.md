# ZhouyiAI Native Language Capability Frontier — Research Plan (2026-12-08)

> Status: research plan and evidence synthesis. This document does not claim that any proposed architecture, training method, or general intelligence capability has been implemented or validated. It records current negative evidence and defines falsifiable next experiments. No production default, `main`, `dev`, Gold admission, or locked-test artifact is changed.

## Executive decision

The immediate bottleneck is not the number of cognitive modules. It is the absence of demonstrated, robust conditional language learning in the native model.

The latest parameter-matched control shows that a conventional GRU substantially improves on the current Classiang prefix model, but both remain behind an exposure-matched previous-codepoint bigram baseline. The correct next move is a capability-frontier experiment program, not another architecture expansion.

Prioritize, in order:

1. Establish a fair, multi-seed language-learning frontier with strong simple baselines.
2. Replace sparse one-target prefix sampling with an efficient causal sequence objective and verify exact future-token isolation.
3. Compare recurrent, attention, and dynamic byte-patch routes under matched compute, data, and parameter budgets.
4. Only then integrate structured cognition, external memory, causal reasoning, and continual learning into the strongest language backbone.
5. Gate every self-improvement cycle with held-out evaluation, provenance, rollback, and anti-contamination controls.

## 1. Audited project state and evidence

Repository: https://github.com/qingjian0/zhouyi-ai

Base branch at audit: `dev` = `0783e7a0da2c76dbba3e416ad58670a795cbadd7`.

Relevant research branches remain Draft and are not merged into `dev` or `main`:

- [#744 Unicode prefix next-codepoint objective](https://github.com/qingjian0/zhouyi-ai/pull/744)
- [#747 prompt-sensitivity / generation-collapse audit](https://github.com/qingjian0/zhouyi-ai/pull/747)
- [#750 exposure-matched baseline fairness audit](https://github.com/qingjian0/zhouyi-ai/pull/750)
- [#751 parameter-matched causal GRU control](https://github.com/qingjian0/zhouyi-ai/pull/751)
- [#752 causal-logical / AGI-native research program](https://github.com/qingjian0/zhouyi-ai/pull/752)

### 1.1 Latest exact-head GRU result

PR #751 workflow: https://github.com/qingjian0/zhouyi-ai/actions/runs/47963408828

Artifact: `parameter-matched-gru-prefix-seed17-v1`, ID `16124813687`.

The exact workflow log reports:

| Metric | Result |
|---|---:|
| Seed | 17 |
| GRU parameters | 63,028 |
| Classiang reference parameters | 62,692 |
| Training target exposures | 80,620 |
| Optimizer steps | 2,520 |
| Epochs | 10 |
| Dev examples | 4,096 |
| GRU depth-3 NLL | 7.8458 bits/codepoint |
| GRU depth-3 Top-1 | 11.89% |
| Full-corpus bigram NLL | 7.2474 bits/codepoint |
| Full-corpus bigram Top-1 | 19.07% |
| Exposure-matched bigram NLL | 7.6083 bits/codepoint |
| Exposure-matched bigram Top-1 | 18.68% |
| Distinct next-token Top-1 classes across 24 known-only prompts | 1 |
| Mean prompt-pair JSD | 0.02325 nats |
| Distinct generated suffixes | 5 |

Interpretation:
- Parameter matching is within 0.54%.
- GRU is better than the reported Classiang prefix checkpoint on NLL, Top-1 and suffix diversity.
- GRU remains behind the exposure-matched bigram on NLL and Top-1.
- Prompt distributions are not fully identical, but top-1 remains the same across the 24 known-only prompts; JSD alone does not establish semantic conditioning.
- This is one seed and one bounded run. It is a diagnostic result, not a final architecture ranking.

### 1.2 Data-budget fairness

PR #750 independently reconstructs the prefix training exposure. The reported training budget is 8,062 target examples per epoch × 10 epochs = 80,620 target exposures, versus 233,405 target positions in the full-corpus baseline (about 2.90× as many positions). The exposure-matched baseline is therefore the more relevant immediate comparator. The full-corpus baseline remains a useful upper reference, not a compute-matched control.

### 1.3 Important corrections to earlier claims

- A lower validation NLL is not equivalent to coherent generation.
- More unique suffixes are not necessarily better language.
- Prompt JSD is a sensitivity diagnostic, not a semantic-understanding metric.
- One seed cannot rank architectures.
- Parameter matching is not FLOP matching. GRU and Classiang have different sequence operations and wall-clock costs.
- Synthetic SCM/ANF success does not establish natural-language causal reasoning or transfer.
- Memory recall on one-hot keys does not establish semantic memory.
- A successful CI run proves the tested software path, not model capability.

## 2. Root-cause hypotheses to test, not assume

### H1 — Sparse prefix-example inefficiency

Current experiments sample a small number of prefix-target pairs per window. This creates repeated overlapping contexts and only one supervised target per example. A full causal sequence objective can supervise every eligible next-codepoint position in one forward pass.

Test: compare (a) current sampled prefix-target objective, (b) full teacher-forced causal next-codepoint objective, and (c) packed/chunked causal objective. Match target-token exposures and report optimizer steps, total FLOPs, wall time and memory. Ensure target position t can only attend to positions ≤t−1.

### H2 — Small admitted corpus / low unique information

The admitted expanded source artifact contains 10,227 train/dev rows, with 10,227 train and 226 dev in the reported matrix. Row count is not unique information. Source-family concentration, near-duplicate passages, translation/edition overlap, boilerplate and token distribution may dominate effective sample size.

Test: report exact and near-duplicate rates at document, paragraph, n-gram and embedding levels; preserve source-family and work-level splits; compute per-family effective unique bytes and exposure; never promote unlicensed or unreviewed material to Gold/training admission.

### H3 — Tokenization and output-space mismatch

A 1,024-character vocabulary plus UNK can compress sequences, but OOV targets and rare-character weighting may distort the learning signal. Byte-level models avoid a fixed vocabulary but have longer sequences. A fixed character vocabulary, byte fallback, subword vocabulary and learned latent patches should be compared on the same source and compute budget.

Test: byte, train-only Unicode character + byte fallback, subword/BPE, and dynamic byte patches. Report bits per original UTF-8 byte, bytes per model step, coverage, OOV calibration, throughput and downstream character understanding. Never compare raw token-level perplexity across different tokenizers.

### H4 — Architecture is not using long context

A three-layer GRU may be too small or undertrained, while Classiang's current fusion/gating may suppress useful signals. Neither should be assumed.

Test: matched causal GRU, small causal Transformer, current Classiang causalized variant, and one selective-state-space/Gated Delta candidate. Match parameters within a declared band and separately match training FLOPs. Report context-length scaling and long-range dependency probes.

### H5 — Objective does not reward useful conditional representations

Next-codepoint CE is necessary but may not be sufficient for robust long-context representation. Auxiliary objectives can help, but can also create shortcut learning.

Test in isolation:
- next-codepoint CE as the only primary objective;
- span corruption/reconstruction as a separate objective;
- contrastive context discrimination using hard negatives;
- controlled long-range dependency prediction;
- optional structured relation prediction only after language baseline competence exists.

Ablate each auxiliary loss. Require improvements on held-out natural text and controlled OOD tasks, not just synthetic fixtures.

### H6 — Training instability / calibration

UNK weighting, depth supervision, noise level and optimizer schedule can produce apparently diverse but uncalibrated outputs.

Test: per-class and per-frequency calibration, train/dev loss gap, entropy, expected calibration error, rare/common split, known-only prompts, OOV prompts, and seed variance. Use validation-selected checkpoints and report every seed, not only averages.

## 3. External research implications

### 3.1 Dynamic byte patches rather than raw byte recurrence alone

The Byte Latent Transformer (BLT) uses entropy-based dynamic patches as the primary computation units and reports a FLOP-controlled scaling study up to 8B parameters and 4T training bytes. This suggests that a byte-level system need not process every byte with equal compute.

Reference: Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens*, ACL 2025.
https://aclanthology.org/2025.acl-long.453/

Research implication for ZhouyiAI:
- prototype a local byte encoder, learned/entropy-based boundary predictor, patch-level global model and byte decoder;
- compare fixed windows, entropy thresholds and learned boundary policies;
- include boundary prediction cost in FLOPs;
- measure Chinese character, punctuation, code and mixed-script behavior;
- do not call a patch model tokenizer-free if it learns latent segmentation; describe it accurately as latent patching.

### 3.2 Retrofitting pretrained language models to bytes

The 2026 Nature paper *Retrofitting language models to operate over bytes* reports a two-stage byteification process: first align local byte encoder/decoder and boundary components to a frozen subword model, then train the full model to use byte-level information. It reports byteified 7B/8B models competitive with and in some cases stronger than source models on selected evaluations.

Reference: https://www.nature.com/articles/s41586-026-11111-4

Research implication:
- do not assume random initialization is the only route to native byte competence;
- add a separate teacher-assisted bootstrap track using a legally compatible open checkpoint;
- distill token/patch representations and next-token distributions into a byte/patch student;
- then run a teacher-free continuation phase and test whether competence survives teacher removal;
- keep this track clearly labelled as pretrained-teacher initialization, not a from-scratch result.

### 3.3 Data quality and effective sample size

ICLR 2026 work formalizes data quality as a factor in scaling-law behavior and argues that quality can alter effective data and compute-optimal choices. A separate ICLR 2026 empirical study examines how deduplication, filtering and rewriting change scaling-law coefficients and exponents.

References:
- https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0c80a0c294a16190c8904b9809c5fba-Abstract-Conference.html
- https://proceedings.iclr.cc/paper_files/paper/2026/hash/6544c0b53cc1ea51d0c7086b536830a8-Abstract-Conference.html

Research implication:
- add corpus quality and effective-uniqueness measures before adding more rows;
- compare curated high-quality subsets with larger noisy subsets at matched FLOPs;
- preserve source-family splits and source rights;
- never use the locked test set to tune data filtering.

### 3.4 Repetition and continual learning are first-class risks

Recent work studies how repetition can harm generalization and how continual learning can cause catastrophic forgetting. Synthetic self-generated data can improve in-distribution behavior while degrading real/OOD retrieval.

References:
- https://arxiv.org/abs/2606.24998
- https://doi.org/10.1145/3735633
- https://aclanthology.org/2026.emnlp-industry.172/

Research implication:
- track exact and semantic repetition by source family and training epoch;
- maintain a real-data replay anchor during continual updates;
- evaluate old and new domains after every update;
- reject self-training loops whose only evaluator is the model that generated the training targets.

## 4. Proposed experimental program

### Phase A — Reproducible baseline frontier

Use the same frozen train/dev artifact, train-only vocabulary construction, fixed prompt cohort and independent source-family split.

Models:
1. unigram;
2. previous-codepoint bigram;
3. exposure-matched bigram;
4. current Classiang prefix model;
5. parameter-matched GRU;
6. small causal Transformer;
7. byte/latent-patch model as a separate track.

Run at least five seeds for finalists. Begin with seed 17 only for smoke and protocol verification; do not rank models on smoke runs.

Report:
- NLL bits per original UTF-8 byte and per codepoint;
- Top-1 / Top-k;
- calibration and entropy;
- known-only and OOV prompt conditioning;
- prompt-pair JSD plus counterfactual context-swap sensitivity;
- generated output diversity, repetition and blinded human quality;
- parameters, optimizer steps, target exposures, estimated FLOPs, wall time, peak memory and throughput.

### Phase B — Full-sequence causal objective

Implement a separate causal training path:
- input is a contiguous token/byte sequence;
- logits at position t predict token t+1;
- strict causal mask and padding invariance;
- all valid positions contribute to loss;
- optional chunked streaming with state carry;
- exact equivalence between one-shot and chunked inference;
- future-token mutation tests at every layer boundary.

Compare with the current sampled prefix path at equal target exposures and then at equal FLOPs. Do not combine auxiliary losses until this primary objective has been measured.

### Phase C — Architecture frontier

Compare GRU, Transformer, Classiang and one state-space/Delta candidate. Run:
- parameter-matched matrix;
- FLOP-matched matrix;
- sequence-length sweep;
- batch-size sweep;
- CPU and available accelerator measurements;
- multi-seed quality and generation metrics.

A parallel scan is not automatically faster; report actual end-to-end throughput and latency. Avoid integrating an architecture that only wins a microbenchmark.

### Phase D — Byte/patch frontier

Compare raw bytes, character+fallback, BPE and dynamic patches. For dynamic patches, report:
- mean/median/p95 patch length;
- boundary entropy calibration;
- patch count and byte compression;
- boundary errors by script/type;
- local encoder/decoder cost;
- end-to-end FLOPs and bytes/sec;
- exact byte reconstruction.

Teacher-assisted byteification is a distinct experiment family with license, provenance and teacher-contamination controls.

### Phase E — Cognitive integration

Only after the language backbone beats strong baselines:
- connect CPG-EI typed state and Classiang relational workspace;
- train analogy/composition heads on held-out relation families;
- evaluate natural-language relation extraction separately from synthetic Boolean SCM;
- use retrieval memory for evidence-grounded facts;
- distinguish retrieved evidence, learned parametric knowledge, hypotheses and oracle labels;
- test counterfactual reasoning only on independently annotated or controlled causal data with clear claim boundaries.

### Phase F — Continual learning and self-improvement

Use a staged update protocol:
1. detect a capability gap on a held-out evaluation;
2. generate candidate data or curriculum with provenance;
3. train in an isolated branch/checkpoint;
4. evaluate new capability and old capability retention;
5. run contamination, memorization and safety checks;
6. promote only if the preregistered gates pass;
7. retain prior checkpoint and allow rollback.

Never let the candidate model author, label and approve its own evaluation set. Use independent evaluators and locked data.

## 5. Acceptance gates

No model is promoted because it is newer, larger, more complex, or has a lower training loss.

Minimum gates for a research candidate:
- at least five seeds for a claimed improvement;
- predeclared primary metric and minimum meaningful effect;
- confidence intervals / seed-level values;
- no locked-test access during tuning;
- no future-token leakage;
- data rights and source-family provenance intact;
- matched compute and exposure comparisons;
- no unacceptable degradation on old domains;
- reproducible checkpoint, config, corpus manifest and hashes;
- human review for semantic quality where automated metrics are insufficient.

A model can be retained as an optional experimental path even if it fails promotion. Negative results remain visible.

## 6. Self-critique and falsification checklist

Before accepting any claimed gain, ask:

1. Did the model beat an exposure-matched n-gram baseline?
2. Did it beat the same baseline across multiple seeds?
3. Is the gain still present at equal FLOPs?
4. Does the result survive source-family and work-level holdout?
5. Is the prompt-conditioning gain semantic, or merely output-distribution variation?
6. Are generated outputs coherent to blinded human raters?
7. Did a tokenizer change make the reported perplexity incomparable?
8. Did synthetic or teacher-generated data leak into evaluation?
9. Did the model memorize repeated passages?
10. Did new learning damage previously learned capabilities?
11. Is the result caused by an optimizer/initialization mismatch?
12. Can another implementation reproduce the result from the pinned artifact?

If any answer is unknown, the claim remains provisional.

## 7. Immediate next actions

1. Extend #751 into a five-seed matched comparison: Classiang, GRU and exposure-matched bigram, with identical dev prompts and per-seed reports.
2. Add a full-sequence causal next-codepoint training objective as a new isolated branch, retaining the sampled-prefix baseline.
3. Add a small causal Transformer control with the same tokenizer, source artifact, target exposures and FLOP accounting.
4. Audit source-family/near-duplicate effective data volume and rare-codepoint/OOV behavior.
5. Design a separate teacher-assisted byteification feasibility experiment, with model-license review before any checkpoint use.
6. Do not merge research stacks or alter default model behavior until exact-head validation and evidence review are complete.

## 8. Current conclusion

The strongest evidence-based position is:

- Classiang's current prefix model has not yet demonstrated language competence beyond a simple n-gram baseline.
- A parameter-matched GRU improves on that Classiang checkpoint but still does not beat the exposure-matched bigram.
- This is a meaningful diagnostic: the next bottleneck is training signal, data efficiency, conditional context use and model objective—not a lack of additional cognition modules.
- Byte latent patches and teacher-assisted byteification are high-value external research directions.
- Data quality, repetition, and continual forgetting must be treated as core model design constraints.
- CPG-EI/SCM and memory experiments remain valuable bounded reasoning components, but their current synthetic results cannot be promoted to general language reasoning.

The path to a stronger ZhouyiAI is therefore a measurable learning core first, then grounded memory and structured cognition, then verified autonomous improvement—not architecture accumulation.


## 9. Research update — 2026-12-08: recurrent limits, byte efficiency, and low-resource caution

This update incorporates additional 2026 evidence and sharpens the experimental decision rules. These papers are not evidence that ZhouyiAI already has the reported capabilities; they inform hypotheses and evaluation design.

### 9.1 Recurrent models can learn useful syntax without learning robust semantics

The Second BabyLM Workshop 2026 proceedings include StateHead, a gated recurrent language model with no attention or positional embeddings. Its 9.97M-parameter model reports 68.2 on BLiMP after 1.1 hours of laptop training, above the cited 98.4M GPT-2 baseline's 65.2 on that suite. However, the same report says StateHead is weaker on reading-time prediction and near or below chance on several semantic and entity-tracking evaluations. It also reports that an apparent entity-tracking gain disappears on revised items whose answer is "nothing".

Reference: https://aclanthology.org/volumes/2026.babylm-main/

Implications:
- A recurrent backbone remains a serious low-compute candidate; do not reject GRU solely because it lacks attention.
- Syntax/grammatical discrimination, semantic composition, discourse state, and entity tracking must be separate evaluation axes.
- Add controlled state-reset versus state-carry experiments across chunks. Verify that gains survive source-family holdout and revised adversarial items.
- Do not interpret a compact hidden state as a general-purpose long-term memory.

### 9.2 Raw-byte flexibility has a measurable efficiency tax

Lee et al., *The Efficiency Gap in Byte Modeling* (ICML 2026), compare byte-level modeling and masked diffusion under compute-matched scaling. Their results report a larger scaling overhead for byte-level masked diffusion than for autoregressive byte modeling, with context fragility as a proposed explanation: stable causal history helps recover local subword-like structure, whereas arbitrary masked contexts can destroy local contiguity.

Reference: https://proceedings.mlr.press/v306/lee26bh.html

Implications:
- Keep causal autoregressive byte/character prediction as the first raw-byte baseline.
- Do not combine raw-byte modeling with masked diffusion in the first architecture comparison; that would confound representation and objective.
- If testing masked or denoising objectives, run them as a separate ablation with equal FLOPs and context-contiguity controls.
- Count byte sequence length and boundary/patch costs in compute reports.

### 9.3 Dynamic byte patches are not automatically optimal in low-resource regimes

The EMNLP 2026 study *Equity with Efficiency: An Empirical Study of Tokenizers for Multilingual Large Language Models* evaluates tokenizer choices across 11 Southeast Asian languages with controlled 1.5B-parameter training. It reports parity-aware BPE on the efficiency-equity Pareto frontier, Morphology-Driven Byte Encoding with stronger semantic reasoning at higher computational expense, and BLT underperforming on downstream tasks in that low-resource setup.

Reference: https://aclanthology.org/2026.emnlp-main.1783/

Implications:
- Dynamic patching is a candidate, not a presumed upgrade.
- For Chinese and mixed-script corpora, compare character+byte fallback, parity-aware BPE, raw UTF-8 bytes, and learned patches.
- Report per-script compression, unknown rate, bytes per step, boundary quality, semantic-task performance, and end-to-end FLOPs.
- Ensure evaluation splits include low-frequency characters and mixed-script inputs.

### 9.4 Small-model selection must be task- and energy-aware

The IJCAI 2026 study *Mapping the Efficiency Landscape of Small Language Models* compares more than 70 small models across five task-specific benchmarks and energy measurements. It reports a performance-energy Pareto frontier, non-monotonic gains from size and diminishing returns near the frontier.

Reference: https://ijcai.org/proceedings/2026/627

Implications:
- ZhouyiAI should maintain task-specific Pareto frontiers rather than a single opaque "intelligence score".
- Measure CPU wall time, peak memory, throughput, and energy where hardware telemetry is available.
- A candidate may be preferred for Chinese character understanding or edge inference without being the best general model.

### 9.5 Revised decision matrix for ZhouyiAI

| Candidate | Primary hypothesis | Mandatory counter-test |
|---|---|---|
| Causal GRU / gated recurrent state | Efficient sequential context learning | Long-range dependency, entity tracking, state reset/carry, semantic OOD |
| Small causal Transformer | Attention improves retrieval of distant context | Equal parameter and FLOP budgets; CPU latency and memory |
| Character model + byte fallback | Preserve readable Unicode units while reducing OOV collapse | Rare-script and unseen-character evaluation |
| Raw UTF-8 autoregressive model | Open vocabulary and character-level generalization | Byte-normalized NLL, sequence-length and throughput tax |
| Dynamic latent byte patches | Allocate compute by local complexity | Boundary errors, patch overhead, low-resource underperformance |
| Teacher-assisted byteification | Transfer mature language structure to byte/patch student | Teacher-free retention, provenance/license, contamination and source dependence |

### 9.6 Additional acceptance requirements

For every candidate, record:
- parameter count and checkpoint hash;
- exact target exposures and unique context-target pairs;
- optimizer updates and effective targets per update;
- non-padding and padded input positions processed;
- estimated MACs/FLOPs with the estimation formula and assumptions;
- wall-clock training and evaluation time, peak memory, throughput;
- per-seed results and confidence intervals;
- codepoint- and UTF-8-byte-normalized loss where applicable;
- syntax, semantic composition, discourse/entity tracking, long-context, OOD and generation quality as separate outcomes.

The candidate must not be promoted based on optimizer-step count alone. Target exposures, gradient batch structure, FLOPs, sequence length, and wall time are distinct budget dimensions.

### 9.7 Immediate revised order

1. Treat #754's corrected exact-head run as passed; retain the initial 13.1899-NLL run as a negative control.
2. Audit exact update count, effective targets per update, context-length distribution, input positions processed, and compute estimate before interpreting the new result.
3. If the corrected run improves but remains below exposure-matched bigram, tune only through predeclared validation ablations: learning-rate schedule, gradient batch structure, and chunk length.
4. Add a parameter-matched small causal Transformer using the same source artifact and causal evaluation.
5. Run five seeds for the strongest recurrent/Transformer candidates.
6. Start character+byte-fallback and raw-byte experiments only after the sequence-model baseline is stable.
7. Prototype dynamic patches only with measured boundary and compute overhead; treat pretrained byteification as a separate teacher-assisted track.
8. Integrate cognitive modules only after the language backbone demonstrates robust held-out conditional prediction and semantic transfer.

Current conclusion remains unchanged: no candidate has yet demonstrated reliable language ability beyond the exposure-matched bigram baseline. This update expands the hypothesis space without weakening that acceptance standard.


## 10. Research update — 2026-12-08: the compute-matching test changes the architecture decision

A second pass over the 2026 BabyLM evidence changes the next-step priority. It strengthens the case for testing a small causal Transformer, while also showing why a recurrent model should remain in the candidate set rather than being discarded.

### 10.1 Broad controlled comparison favors autoregressive Transformers at tested BabyLM scales

The 2026 BabyLM study *What Survives the BabyLM Budget? A Controlled Study of Token Mixers and Generative Objectives* reports 432 completed scale-grid runs. It holds corpus, tokenizer, backbone-size family, training schedule and evaluation wrapper fixed while varying token mixers and objectives. Autoregressive Transformers are the strongest public-evaluation models at each tested scale; masked language modeling is the strongest non-autoregressive baseline.

Reference: https://aclanthology.org/volumes/2026.babylm-main/

Interpretation for ZhouyiAI:
- A small causal Transformer must be included as a first-class baseline; the current GRU-only comparison is insufficient to select the backbone.
- This result does not prove a Transformer wins at ZhouyiAI's tiny 63k-parameter scale, Chinese/codepoint setting, or CPU budget. Reproduce the comparison under the same admitted source and task-specific evaluation.
- Keep causal Transformer and masked objectives separate initially. Do not let objective changes masquerade as architecture gains.

### 10.2 Recurrent depth can improve data efficiency but lose at matched compute

Sasidhar's 2026 BabyLM study *When Does Depth Recursion Pay? A Parameter-Matched Study of Weight-Tied Hybrid Transformers on 100M Unique Words* reports positive validation-loss gains for recursive models under matched data exposure across replicated seeds. Under matched training compute, however, the non-recursive twins trained to the same compute budget outperform the recursive models. The reported grammatical gains also fall within seed-noise uncertainty.

Reference: https://aclanthology.org/2026.babylm-main.10/

Interpretation:
- Exposure-matched and compute-matched experiments answer different questions; neither can substitute for the other.
- A recurrent or looped model can be a useful parameter/data-efficiency point without being compute-optimal.
- For ZhouyiAI, report at least two frontiers: fixed target-exposure and fixed estimated training FLOPs. Add wall-time/energy as deployment axes.

### 10.3 New immediate experimental order

1. Finish the corrected #755 five-seed matrix; the initial run exposed a workflow-only report-key bug, now corrected on the PR branch. Do not count the cancelled run as a completed multi-seed result.
2. Build a sparse-causal-prefix control: real prefix, no MASK token, zero noise, one sampled target per example. This separates sparse-vs-dense supervision from the existing MASK/noise confound.
3. Add explicit compute accounting to both recurrent arms: valid and padded input positions, context-length histogram, targets/update, optimizer steps, approximate MACs/FLOPs with assumptions, wall time and peak memory.
4. Train a parameter-matched causal Transformer on the same pinned source and evaluation cohort. Compare both exposure-matched and compute-matched budgets.
5. Keep Bigram and Unigram baselines in every report; a neural model that does not beat a trivial baseline on held-out conditional prediction is not ready for scaling claims.
6. Expand evaluation beyond next-codepoint loss: source-family OOD, compositional continuation, long-range dependency, semantic relation, entity/discourse tracking, and prompt-conditioned generation diversity.
7. Only then test byte fallback, learned patches, or teacher-assisted byteification. These are representation tracks, not substitutes for a stronger causal learner.

### 10.4 Adversarial review of our current claims

- **Possible false positive:** a five-seed exposure-matched win may be caused by different gradient batch composition or extra context computation. Counter-test with sparse-causal-prefix and FLOP accounting.
- **Possible false negative:** a GRU may be under-optimized or have an unsuitable context window. Counter-test predeclared optimizer/schedule and context-length ablations without changing the test set.
- **Metric blind spot:** lower codepoint NLL may reflect frequency memorization, not meaning. Counter-test semantic composition and source-family OOD.
- **Baseline blind spot:** a 63k-parameter GRU may be too weak to represent the relevant structure. Counter-test a parameter-matched causal Transformer and a parameter-scaled curve.
- **Data blind spot:** source-family separation does not guarantee absence of exact or near-duplicate text across partitions. Audit exact hashes and near-duplicate clusters before making generalization claims.

Updated conclusion: the evidence supports a disciplined comparison among recurrent, causal-attention and representation variants—not a claim that any one family is universally superior. ZhouyiAI remains in research-baseline stage; no production model promotion is justified yet.


### 10.5 Pinned source split audit — exact and heuristic checks

The exact CC0 source artifact used by the five-seed experiment was inspected directly (artifact `classiang-source-text-pretraining-admitted-seed-v1`, workflow run `47710920998`, SHA-256 `0a78c31bcadad51270f13496f6e719bb0af7f1f009c86af2902a10229fbf8887`). The selected CC0 cohort contains 386 train records from four source families and 12 dev records from one held-out source family; all 398 records are marked as permitted for unsupervised pretraining. The package also contains a separate CC-BY-SA cohort, but those rows are not part of this CC0 train/dev cohort and must not be silently mixed into it.

Audit results on the actual CC0 `train.jsonl` and `dev.jsonl`:
- Source-family overlap: 0.
- Exact normalized-text matches (Unicode NFKC, whitespace removed): 0.
- Exact `source_span_sha256` matches: 0.
- Cross-split full-text containment matches for texts of at least 100 normalized characters: 0.
- Character 5-gram Jaccard candidates at threshold 0.15: 0.

A reusable deterministic screening script is now included at `scripts/audit_source_split_duplicates.py`. These checks reduce the risk of literal overlap but do not establish semantic independence: paraphrases, quotations with edits, common classical formulae, and source-level textual dependencies can remain. Future corpus admission should add curated quotation/parallel-text checks and retain the family-level split as the primary protection.


### 10.6 Benchmark validity is part of the model, not an afterthought

The 2026 BabyLM proceedings report additional counterexamples to single-score reasoning. In the controlled token-mixer study, Gated DeltaNet improves Entity Tracking while losing grammar and broad transfer. Another recurrent-reasoning submission reports that a null strategy can outperform trained systems on an Entity Tracking benchmark because answer-option statistics leak a shortcut; the apparent task score therefore fails to measure the intended state-tracking capability. StateHead similarly demonstrates that grammatical discrimination can coexist with weak semantic and entity tracking.

Reference: https://aclanthology.org/2026.babylm-main.7/ and https://aclanthology.org/volumes/2026.babylm-main/

ZhouyiAI evaluation requirements:
- Every task must have a trivial/null baseline and a shortcut audit before model scores are interpreted.
- Use counterbalanced answer positions, option permutations, and adversarially revised items where applicable.
- Report per-task results; do not average away a severe regression in another capability.
- Separate language modeling, syntax, semantic composition, entity tracking, and long-context retrieval.
- Treat benchmark validity and contamination checks as prerequisites for a capability claim, not merely evaluation polish.


### 10.7 Optimization and data-family variance are first-order confounds

The BabyLM 2026 proceedings provide two further warnings directly relevant to this project:

- *Baby Steps at BabyLM 2026* reports that optimizer choice and learning-rate tuning produced the largest gains in its GPT-BERT experiments; the tested curriculum, synthetic-data, teacher-supervision and corpus-mixing interventions did not improve the final aggregate. Its stronger practical causal baseline changes architecture, optimizer, implementation and hyperparameters together, so it is useful as a reference point but not as a causal architecture ablation.
- *Spend the Wasted Epochs* reports that one 33M-parameter hybrid model's downstream evaluations saturated around 70M words seen while training loss continued to fall. This is a warning against treating lower training loss or more epochs as evidence of capability improvement.
- *Different Corpora, Different Skills?* reports distinct skill profiles from Britannica and BabyLM corpora at matched word budgets, with corpus-dependent trade-offs between linguistic acceptability and entity tracking.

Reference: https://aclanthology.org/events/babylm-2026/ and https://aclanthology.org/volumes/2026.babylm-main/

Implications for ZhouyiAI:
1. Learning-rate and optimizer controls must precede architecture escalation. Keep the first comparison fixed, then run a small predeclared LR/optimizer sweep on validation only.
2. Record per-epoch held-out loss and task scores; detect saturation and stop spending compute when task capability plateaus even if train loss continues falling.
3. Treat corpus choice as a skill-shaping variable. Add source-family composition metadata and evaluate each held-out family separately.
4. Current admitted CC0 data has 386 train records across four families but only 12 dev records from one held-out family. This is enough for a smoke/diagnostic cohort, not enough to estimate variance across source families. A claim of broad source-family generalization is premature.
5. Before capability promotion, create at least three independent held-out source-family folds (or leave-one-family-out evaluation), report per-family metrics, and use family-cluster bootstrap/confidence intervals. Token-level or window-level bootstrap alone would overstate effective sample size because adjacent windows and records are correlated.
6. Preserve the current fixed-dev protocol for experiment continuity, but label it as single-family development evaluation. Do not silently treat 4,096 sampled windows as 4,096 independent examples.

### 10.8 Updated experiment gates

- Gate A — implementation: contract tests, causality/future-token perturbation, exact exposure, no test access.
- Gate B — optimization: predeclared optimizer/LR controls and per-epoch saturation tracking.
- Gate C — statistical validity: multiple held-out source families, per-family reporting, cluster-aware uncertainty.
- Gate D — compute validity: actual processed positions, padding, target/update, estimated and profiler-backed FLOPs, wall time and peak memory.
- Gate E — capability: Bigram/Unigram comparisons plus syntax, semantic composition, entity/discourse tracking, long-context and OOD tasks with null/shortcut audits.

A model must pass all relevant gates for the claim being made. Passing an implementation smoke test is not a language-capability result.


### 10.9 Sparse-causal-prefix control implementation status

A dedicated control has been implemented in PR #756. It uses the same 63,028-parameter GRU, real causal prefixes, no MASK token and zero noise. Crucially, it calls the exact same `select_full_sequence_windows` sampler as the dense full-sequence arm and reuses the same per-seed/per-epoch ordered `(prefix, target)` exposures. This removes target-set selection as a confound; the remaining intended contrast is sparse versus dense supervision and their gradient-update grouping.

The control's revised-head smoke workflow passed:
- sparse-prefix contract tests;
- full-sequence causality and compute-accounting tests;
- one-epoch sparse training;
- zero-MASK/zero-noise, provenance, no-future-context and no-locked-test assertions;
- report and artifact upload.

This is an implementation pass only. The smoke run used 256 targets for one epoch and performed poorly against the Bigram baseline, as expected for such a tiny budget. It is not evidence for or against the architecture. The five-seed sparse-vs-dense comparison remains gated on completion of PR #755 and should consume the same five reference-seed artifacts rather than silently resampling a new target set.


### 10.10 Parameter-matched causal Transformer candidate

The next architecture control should not be a generic large Transformer. It should preserve the current 63k parameter regime so that the token mixer is the principal architectural change.

A concrete candidate for the current 1,028-token vocabulary and 128-position context:

| Component | Configuration | Parameters |
|---|---:|---:|
| Token embedding | 1,028 × 32, tied to output head | 32,896 |
| Learned position embedding | 128 × 32 | 4,096 |
| 3 Transformer blocks | d_model=32, 4 heads, FFN=64, QKV/out projections, two LayerNorms | 25,632 |
| Final LayerNorm | 32 scale + 32 bias | 64 |
| Output bias | 1,028 | 1,028 |
| **Total** | **3 layers, causal, tied vocabulary matrix** | **63,716** |

This is 1.09% above the 63,028-parameter GRU reference and therefore within the existing 2% matching tolerance. Use zero dropout for the first controlled comparison, a strict upper-triangular causal mask, and a right-padding key mask. Add a future-token perturbation test at every position, not just the final token.

Compute accounting must include:
- Q/K/V and output projections: approximately 4·d² MACs per token per layer;
- feed-forward projections: approximately 2·d·d_ff MACs per token per layer;
- attention score and value products: approximately 2·L·d MACs per token per layer (equivalently 2·L²·d per sequence);
- vocabulary projection at each supervised depth;
- backward-pass multiplier, padding, actual sequence-length distribution and wall time.

Do not compare this model with a 10M–127M parameter BabyLM entry as if they were scale-matched. Those papers provide hypotheses and evaluation practices, not a direct leaderboard target for a 63k-parameter model.

The first Transformer experiment should use the same pinned CC0 cohort and exact selected prefix-target pairs as the GRU controls. Report both fixed-target-exposure and fixed-compute frontiers. If the Transformer wins only at higher compute, that is a deployment trade-off, not an unqualified architecture win.


## 10.11 New external evidence and adversarial implications (2026-12-08)

The 2026 BabyLM proceedings sharpen the next experiments. These results are not scale-matched to ZhouyiAI's 63k-parameter character model; they are hypothesis generators and methodological warnings.

### Findings worth transferring

1. **Architecture and objective need controlled evaluation.** A controlled study covering 432 runs reports autoregressive Transformers as the strongest public-evaluation family across its tested 10M/100M-word scales. Gated DeltaNet improves Entity Tracking but loses grammar and broad transfer; masked LM is the strongest non-autoregressive baseline. This argues for implementing the already specified small causal Transformer as a control, not for assuming that any recurrent or novel objective is superior. Source: https://aclanthology.org/2026.babylm-main.7/

2. **Training loss can keep improving after capability saturates.** A 33M-parameter BabyLM model reportedly saturates on downstream evaluation around 70M words seen while training loss continues to fall. Their post-training preference method recovers useful task performance from a saturation checkpoint. ZhouyiAI must therefore retain per-epoch checkpoints and plot independent behavior metrics, rather than treating lower train/dev NLL as proof of learning. The exact 70M-word threshold is not transferable to this much smaller corpus/model. Source: https://aclanthology.org/2026.babylm-main.52/

3. **Update count and learning-rate trajectory are coupled confounds.** A small recurrent-LM study reports late-training degradation and improvement from halving CLM weight updates, while explicitly noting that this simultaneously changes update count and the learning-rate decay trajectory. This motivates a controlled schedule ablation: same examples, same optimizer-step count where possible, and separately controlled LR-by-update and LR-by-token schedules. Do not attribute a gain to fewer updates alone. Source: https://aclanthology.org/2026.babylm-main/

4. **Hard-wired copying is a plausible small-data inductive bias.** A 3-layer attention-free model with an explicit recent-match continuation-copy operator reports faster learning and competitive grammar performance at roughly 12M parameters. The transferable idea is not its absolute result, but an ablation for ZhouyiAI: measure whether exact repeated-prefix continuation is a major fraction of next-codepoint predictability, then compare a parameter-free exact-match/copy path against learned GRU/Transformer context mixing. It must be evaluated on held-out source families and on examples where copying cannot solve the task. Source: https://aclanthology.org/2026.babylm-main.3/

5. **Auxiliary representation learning may not change behavior.** Sentence-level foresight work finds that an auxiliary future signal can be learned, yet its apparent generation gains are mostly matched by generic reranking and training-free controls. For ZhouyiAI, any auxiliary loss must be evaluated through causal interventions and behavioral metrics, not only probe accuracy or representation separation. Source: https://aclanthology.org/2026.babylm-main.2/

6. **Corpus selection changes the skill profile.** Paired small-model comparisons report different corpora favoring grammatical acceptability versus entity tracking. A single held-out family and a single aggregate score cannot establish general language ability. Source: https://arxiv.org/abs/2611.07812

### Final five-seed matrix — exact run completed

The five-seed paired workflow for PR #755 completed successfully on Actions run 47982189097; all five seed jobs and the aggregate job succeeded. This supersedes the earlier four-seed interim table above.

The two neural training arms use different sampled exposures, so each must be compared with its own exposure-matched Bigram. The aggregate in the original PR #755 workflow reported the full-sequence baseline; the per-arm values below were independently recovered from each seed's training logs. PR #757 now preserves the two baselines separately.

| Arm / baseline | NLL (bits/codepoint), mean ± sample SD | Top-1, mean ± sample SD |
|---|---:|---:|
| Prefix GRU | 7.88337 ± 0.07805 | 11.694% ± 0.173% |
| Prefix exposure-matched Bigram | **7.60918 ± 0.03589** | **18.853% ± 0.263%** |
| Full-sequence GRU | 7.96651 ± 0.04663 | 11.299% ± 0.825% |
| Full-sequence exposure-matched Bigram | **7.61590 ± 0.03794** | **18.516% ± 0.381%** |

The paired full-minus-prefix NLL difference is **+0.08314 ± 0.04708 bits/codepoint**. Positive values mean the full-sequence recipe is worse. Each neural arm is also behind its own exposure-matched Bigram on both NLL and Top-1.

Interpretation is deliberately narrow:
- The current full-sequence GRU recipe is not supported by this result.
- The current prefix GRU is better than the full-sequence recipe on this cohort, but remains behind its own simple Bigram baseline.
- Full-sequence training uses less wall time in this run (171.33 ± 22.70 s vs 289.74 ± 45.04 s), but the comparison is not FLOP-matched and does not isolate wall-time causality.
- This does not establish general language competence, semantic reasoning, or an architecture ranking outside this small source cohort.

The report remains a same-source / same-target-exposure five-seed comparison. It is not a FLOP-matched comparison; optimizer update grouping, padding and sequence-processing costs differ.
 
### Sparse causal-prefix control and next architecture runs

PR #756 implements the missing real-prefix sparse control: no MASK, zero noise, and exact reuse of the same ordered prefix-target exposure pairs selected by the full-sequence sampler. Its one-epoch smoke and protocol checks passed, but the smoke loss is undertrained and is not a capability result.

Two follow-up five-seed experiments are now open and running:
- PR #757, Actions run 47985916658: a self-contained three-arm comparison that retrains historical prefix, full-sequence, and sparse real-prefix GRUs from the same pinned source artifact. It fails closed unless sparse and full-sequence exposure SHA256 values match for each seed. It also reports analytic compute and padding diagnostics.
- PR #758, Actions run 47986271355: a 63,716-parameter, three-layer causal Transformer control, with 4 heads, d_model=32, FFN=64, tied token/output embeddings, strict causal and right-padding masks, and five seeds using the same sparse real-prefix sampler.

At the latest state check, both runs had started their first two seed jobs; remaining seed jobs were queued. No training outcome is claimed yet.

### External research update and adversarial implications

1. **Byte-level language modelling is no longer a reason to accept weak raw-codepoint baselines.** The October 2026 Nature byteification study reports latent byte patches, local mLSTM encoder/decoder components and a global Transformer; byteified 1B–8B models approach their source subword models and improve character-level understanding. This is a strong reason to test learned patching and byteification, but it is not evidence that a from-scratch 63k-parameter codepoint GRU should work, nor that a retrofitted pretrained model is equivalent to a native foundation model. Source: https://www.nature.com/articles/s41586-026-11111-4

2. **Small-data architecture claims require controlled baselines.** A 432-run BabyLM 2026 study found autoregressive Transformers strongest on its tested 10M/100M-word public evaluation tracks; masked language modelling was the strongest non-autoregressive baseline, while Gated DeltaNet had a task-specific Entity Tracking advantage that did not transfer broadly. These models and datasets are not scale-matched to ZhouyiAI, so this supports running the small Transformer control rather than adopting Transformers as doctrine. Source: https://aclanthology.org/2026.babylm-main.7/

3. **Learned structure does not guarantee novel composition.** ACL 2026 work found that structural information emergence correlates with complex reasoning, while test-time compositional generation remains limited. ZhouyiAI must separately test primitive acquisition, held-out relation transfer and genuinely unseen compositions; a structure probe or successful synthetic oracle task is insufficient. Source: https://aclanthology.org/2026.acl-long.65/

4. **Semantic relatedness is not causality.** CLEAR-3K reports that evaluated language models often confuse semantic overlap with causal explanation and that causal explanatory performance remains limited. CPG-EI's analogy and relation mechanisms must not automatically promote similarity or temporal association into causal edges. Source: https://aclanthology.org/2026.findings-eacl.163/

5. **Continual learning is a controlled adaptation problem, not unrestricted self-editing.** Test-time training and discovery methods show that verified feedback can support useful adaptation, but their objectives and reward signals are task-specific. ZhouyiAI should separate episodic memory updates, fast-weight adaptation, offline consolidation and persistent parameter changes, each with rollback and independent evaluation. Source: https://proceedings.mlr.press/v306/yuksekgonul26a.html

### Dataset and benchmark validity — unchanged critical limitation

The current admitted source cohort has 386 training records across four source families and 12 dev records from one held-out family. The 4,096 dev examples are sampled windows, not 4,096 independent sources. Seed replication measures optimization variance; it does not repair source-family uncertainty. Before promoting any architecture, add at least three independent held-out family folds, report per-family metrics, and use family-clustered uncertainty intervals.

### Revised execution order

1. Finish exact-head five-seed three-arm results in #757.
2. Finish exact-head five-seed causal Transformer results in #758.
3. Pair all arms by exact exposure hashes; compare quality, analytic FLOPs, padding, wall time and prompt conditioning. Do not call analytic estimates profiler measurements.
4. Add source-family folds and behavioral evaluations: grammatical minimal pairs, long-range dependency, entity tracking, semantic continuation quality, OOD recombination and counterfactual reasoning.
5. Only then test a parameter-free induction/copy path with copy-disabled and shuffled-match controls.
6. Test dynamic byte patches / latent tokenization as a separate front-end ablation; distinguish from byteifying a pretrained model.
7. Integrate language, analogy, causal world modelling, memory and active learning only after each component demonstrates independent behavioral value and a measurable interaction benefit.

No production model is promoted, no PR is merged, no main or dev content is changed, and no locked-test data is opened by this addendum.


## 10.12 Adversarial literature update: do not overgeneralize architecture results

A second pass over the 2026 BabyLM primary proceedings found important counterevidence to simplistic conclusions:

- A controlled 432-run study finds autoregressive Transformers strongest on its public-evaluation suite across the tested 10M/100M-word scales. This is a strong reason to include a small causal Transformer baseline, but it is not a proof that Transformer is best at ZhouyiAI's 63k-parameter character-level scale. Source: https://aclanthology.org/2026.babylm-main.7/
- A separate BabyLM submission reports a compact recurrent StateHead outperforming the much larger GPT-2 reference on BLiMP grammatical discrimination, while being weaker on reading-time prediction and near/below chance on several semantic/entity-tracking tests. Another recurrent HRM-derived system reports advantages in some scarce-data grammatical tasks but exposes benchmark validity problems. This means recurrence can be a useful inductive bias for selected competencies, not a general language-intelligence guarantee. Sources: https://aclanthology.org/2026.babylm-main/ and https://aclanthology.org/2026.babylm-main.9/
- The explicit induction/copy operator paper gives stronger causal evidence than a mere leaderboard result: targeted interventions show predictions travel along the copy links, the links are necessary, and stacked layers compose two-step retrieval. This motivates a minimal exact-match/copy path with link-ablation and shuffled-match controls. It does not establish that copying alone solves semantic generalization. Source: https://aclanthology.org/2026.babylm-main.3/
- A 2026 optimization report finds optimizer selection and learning-rate tuning produce the largest gains in its GPT-BERT baselines, while tested curriculum, synthetic data, teacher supervision and corpus mixing fail to improve aggregate scores. Thus, before introducing new training objectives, ZhouyiAI should tune its current optimizer/LR with a clean baseline grid. Source: https://aclanthology.org/2026.babylm-main.63/
- A recurrent-LM report finds late-training degradation and partial mitigation by reducing weight updates, but explicitly admits that update count and learning-rate decay trajectory are coupled. ZhouyiAI must separate LR-vs-token, LR-vs-update, and number-of-updates effects instead of copying a “skip every other update” recipe. Source: https://aclanthology.org/2026.babylm-main.1/
- A saturation study finds downstream capability can plateau while training loss continues to improve; the reported saturation point is specific to a 33M model and cannot be transplanted to a 63k character model. We should detect saturation empirically from capability curves and checkpoint selection. Source: https://aclanthology.org/2026.babylm-main.52/

### Revised experiment order

1. Complete the new PR #757 three-arm paired matrix first. It now has all five seed jobs and a five-seed aggregate gate; sparse/full exposure hashes must match per seed. The matrix compares historical MASK/noise Prefix, dense causal Full, and sparse real-prefix Causal Sparse.
2. The aggregation report now distinguishes the Prefix arm's own exposure-matched Bigram baseline from the shared Full/Sparse exposure-matched Bigram baseline. This prevents incorrectly treating a Bigram trained on the sparse/full exposure set as a perfectly matched baseline for the historical Prefix arm.
3. Run a small optimizer/LR grid on the best-performing objective only after the three-arm diagnostic is complete. Keep training target exposures fixed; separately vary optimizer family, peak LR, warmup, and decay horizon. Record both update count and target tokens.
4. Add an induction/copy module as a standalone optional branch, with exact-match links, no-match fallback, link ablation, shuffled-link negative control, and long-range retrieval/compositional tests.
5. Build independent source-family evaluation folds and task-specific skill profiles: local syntax, long-distance syntax, exact repetition, compositional generalization, entity tracking, calibration, and free generation. Never collapse these into one scalar score.
6. Keep the parameter-matched causal Transformer as a competing control, not a presumed winner. Also compare a small recurrent model with more recurrent steps only if inference compute is reported separately.

### Claims and interpretation boundaries

- A lower next-codepoint NLL is evidence of better predictive compression on the measured distribution, not by itself proof of semantic understanding.
- A copy operator can improve repeated-pattern retrieval while leaving novel composition, causal inference, and meaning unresolved.
- A recurrent model can outperform a Transformer on one linguistic skill and lose on another; capability profiles are required.
- Optimizer gains are not architecture gains. Data-cleaning gains are not reasoning gains.
- No universal “beats all AI” claim is scientifically testable with this project's current size and evaluation coverage. The valid objective is measurable, reproducible improvements on declared capability suites and resource budgets.


## 10.13 Final five-seed #755 audit and baseline correction

The five-seed workflow run 47982189097 is now fully complete: all five seed jobs and the aggregate job succeeded. I downloaded the aggregate artifact and independently downloaded/read all five seed ZIP reports. The aggregate summary's Bigram baseline was sourced from the Full arm, so I recomputed and checked each arm's own exposure-matched Bigram baseline directly from its report.

| Seed | Prefix NLL | Prefix-matched Bigram | Full NLL | Full-matched Bigram |
|---:|---:|---:|---:|---:|
| 17 | 7.84581 | 7.60833 | 7.98129 | 7.64315 |
| 23 | 8.01459 | 7.64061 | 8.02491 | 7.64826 |
| 37 | 7.89490 | 7.63023 | 7.98671 | 7.61113 |
| 53 | 7.82459 | 7.54881 | 7.93206 | 7.55355 |
| 71 | 7.83698 | 7.61793 | 7.90759 | 7.62342 |
| **Mean** | **7.88337** | **7.60918** | **7.96651** | **7.61590** |

Lower NLL is better. Each neural arm is worse than its own exposure-matched Bigram baseline in all five seeds. Mean paired NLL disadvantage is 0.27419 bits/codepoint for Prefix and 0.35061 for Full. The Full arm is worse than Prefix in all five paired seeds; mean Full-minus-Prefix difference is +0.08314 bits/codepoint (sample SD 0.04708). A simple paired-t interval over five seeds is approximately [+0.0247, +0.1416] bits/codepoint; interpret cautiously because seeds share the same corpus/dev family and do not represent independent data sources.

Important correction to earlier shorthand: the #755 aggregate artifact's single `matched_bigram_nll` was computed from the Full arm's exposure set. It is not the correct matched Bigram for the historical Prefix arm. The direct report audit above uses Prefix's own `training_exposure_matched_baseline` for Prefix, and Full's own baseline for Full. PR #757's revised summary now explicitly reports Prefix's Bigram separately from the shared Full/Sparse Bigram (Sparse and Full must have identical ordered exposure hashes).

The five-seed result is decisive for this specific recipe and dataset split, not for GRUs in general: both current GRU objectives fail to beat a one-step statistical baseline. The correct next action is not to add more GRU depth. First inspect data/label alignment, baseline construction, train/dev source-family distribution, vocabulary/OOV treatment, and evaluation granularity; then test optimizer/LR and copy/induction mechanisms against the same exposure-matched baselines.

The #757 three-arm workflow (run 47986412594) was triggered by the revised PR head. At the last check, seeds 17 and 23 were in progress and seeds 37, 53, 71 were queued. No #757 results were available yet.


## 10.14 Third adversarial pass: architecture evidence and the next falsification gates

A fresh pass over the primary BabyLM 2026 proceedings reinforces two points: architecture rankings depend on the evaluation suite, and optimization quality can dominate novelty.

- The controlled 432-run token-mixer/objective study reports autoregressive Transformers as the strongest public-evaluation models at both tested 10M- and 100M-word scales. Gated DeltaNet has a task-specific Entity Tracking gain but loses grammar and broad transfer; masked LM is the strongest non-autoregressive baseline. This supports the parameter-matched causal Transformer control in PR #758, but the study's models, data scale, tokenizer and metrics differ substantially from ZhouyiAI's ~63k-parameter Unicode-codepoint setting. It is prior evidence, not a result for this repository. Source: https://aclanthology.org/2026.babylm-main.7/
- BabySteps reports optimizer choice and learning-rate tuning as its largest gains, while curriculum, synthetic data, teacher supervision and corpus mixing did not improve aggregate scores in its setup. The immediate implication is to reserve a controlled optimizer/LR sweep after the architecture/objective frontier, not to assume a new data recipe is the next lever. Source: https://aclanthology.org/2026.babylm-main.63/
- A recurrent StateHead reports a BLiMP advantage over a much larger GPT-2 reference, but weaker reading-time prediction and near/below-chance semantic/entity-tracking results. This is direct evidence against a single scalar “language ability” score: syntax, semantics, discourse tracking and generation must be measured separately. Source: https://aclanthology.org/2026.babylm-main.40/
- A recurrent HRM-derived model reports benefits from repeated shared computation on controlled state tracking, while also showing that a popular entity-tracking benchmark can be invalidated by answer-option artifacts. This supports adding controlled probes with known ground truth and adversarial null models, not blindly optimizing public benchmark scores. Source: https://aclanthology.org/2026.babylm-main.57/
- Looped GPT-BERT finds parameter sharing can trade parameter count for extra computation on selected tasks, but limited physical depth can constrain representational space. If ZhouyiAI later tests recurrent depth, it must report inference FLOPs/latency and compare against an equally compute-matched non-looped control. Source: https://aclanthology.org/2026.babylm-main.70/

### Current repository experiment interpretation

PR #758 adds a three-block causal Transformer with 63,716 parameters (1.63% above the 62,692-parameter Classiang reference), tied token/output embeddings, small-scale embedding initialization, strict causal masking and right-padding invariance tests. It uses 80,620 target exposures and the sparse real-prefix sampler. The first diagnostic run exposed output collapse from unit-scale default embedding initialization; the corrected head initializes token and position embeddings at std=0.02 and pins the PAD row to zero. The failed run is an implementation diagnostic, not evidence against attention.

The Transformer report currently estimates compute analytically, not with a profiler. It uses a three-depth objective and reports a Bigram baseline matched to its own exposures. Exact exposure-hash equality with PR #757's Sparse/Full arms is necessary before treating the comparison as paired. Parameter matching alone is not FLOP matching: attention's quadratic pair cost, recurrent sequential cost, padding, backward pass, and vocabulary projections differ.

At the latest repository check, PR #757 run 47986412594 had seeds 17 and 23 in progress at the historical Prefix stage, and seeds 37, 53 and 71 queued; no artifacts had been uploaded. Therefore there is no three-arm result to interpret yet. PR #758 is open as a draft; this addendum does not assert that its five-seed workflow has completed.

### Updated decision tree (falsifiable, not architecture advocacy)

1. **Data/metric sanity gate:** verify corpus-family partition, codepoint normalization, BOS/EOS/UNK/PAD semantics, target alignment, dev sampling and Bigram implementation independently. Report source-family metrics, not only window-level means.
2. **Objective gate:** use PR #757 to compare historical MASK/noise Prefix, sparse real-prefix causal and dense causal training. Sparse vs dense is the cleanest objective contrast because the selected ordered exposure hashes are required to match.
3. **Mixer gate:** use PR #758 to compare attention against the same sparse real-prefix exposure set. Also compare per-seed exposure hashes, parameter count, analytic compute, wall time and prompt-conditioning behavior. Do not declare a winner from NLL alone.
4. **Optimization gate:** after choosing a stable objective/mixer baseline, run a pre-registered small factorial grid: AdamW vs a second justified optimizer; peak LR × warmup; fixed target exposures; report both optimizer updates and tokens. Keep checkpoint selection on validation only.
5. **Skill gate:** add independently generated grammatical minimal pairs, long-distance dependency, repeated-span retrieval, entity/coreference tracking, semantic continuation and compositional OOD tasks. Include majority, n-gram/Bigram, copy-only, shuffled-copy and no-context null baselines.
6. **Generalization gate:** split by source family and genre; add at least three independent held-out source-family folds. Seeds within one source cohort do not count as independent corpus replication.
7. **Promotion gate:** only promote a model if it beats simple baselines on multiple skill families, retains calibration and generation diversity, replicates across source families, and improves under a declared parameter/compute/inference budget. Keep production defaults unchanged until then.

### Explicit self-refutation

- If the Transformer wins only on next-codepoint NLL but fails semantic, entity and OOD tests, the conclusion is “better local predictive compression,” not “better intelligence.”
- If Bigram remains competitive after fixing data and objective controls, the bottleneck may be corpus predictability or the evaluation target rather than the neural backbone.
- If optimizer tuning closes the gap, previous architecture comparisons were under-tuned and must be rerun.
- If sparse causal beats dense causal, the gain may reflect optimization/update grouping rather than a universal preference for sparse supervision; matched target exposures do not match gradient noise or FLOPs.
- If copy/induction improves repeated-span tasks but not novel recombination, it is a retrieval primitive, not semantic reasoning.
- If the current dev advantage disappears on source-family holdouts, it was source memorization or cohort leakage, not robust language learning.

No model promotion, PR merge, production-default change, or locked-test access is implied by this research addendum.
