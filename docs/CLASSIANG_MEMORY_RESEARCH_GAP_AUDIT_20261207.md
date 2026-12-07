# Classiang Memory Research Gap Audit and Architecture Study

Date: 2026-12-07  
Scope: native Classiang memory research on the #719 → #736 → #748 stack.  
Status: research specification and source audit; no model-promotion claim.

## Executive conclusion

The current experiments establish a narrow result: learned fast-weight memory improves a small synthetic associative-recall task over a query-only classifier, a diagonal scan, and a same-width vanilla GRU. Additive memory is slightly stronger on unique-key recall; sequential delta-rule memory is stronger on repeated-key latest-write-wins retrieval. A dual-timescale prototype now combines both mechanisms over shared Q/K/V projections.

This does **not** establish that any candidate is a generally better sequence model, a long-context language model, or a reliable lifelong memory system. The next step is not to select one winner. It is to establish a controlled mechanism benchmark and test a hybrid memory stack against stronger baselines.

Recommended research direction: a **heterogeneous, confidence-aware memory system** with (1) fast recurrent working memory, (2) gated/error-correcting associative memory, (3) slow consolidated neural memory, (4) explicit episodic/semantic evidence storage, and (5) a learned controller for read/write/update/forget/reconcile. These layers should have distinct responsibilities and explicit interfaces. Do not collapse them into one oversized matrix.

## 1. Current implementation audit

### 1.1 Additive content-addressable memory

File: `prototype/classiang_content_addressable_memory.py`

- Stores a decayed K×V fast-weight matrix plus a positive-key normalizer.
- Uses rank-one additive writes and a causal affine prefix scan.
- Reads are normalized content-addressed retrievals.
- Strength: token-position updates can use the existing associative scan.
- Weakness: conflicting writes under similar keys superpose; normalized retrieval does not guarantee last-write-wins semantics.
- Weakness: the state is a compressed sufficient statistic, not an explicit record of individual facts, provenance, timestamps or versions.
- Weakness: the current positive feature constraint limits the representation and can make overlapping keys interfere.

### 1.2 Delta-rule memory

File: `prototype/classiang_delta_rule_memory.py`

- Corrects the residual between the requested value and the value already stored at the write key.
- A repeated identical one-hot key can overwrite the previous value.
- Strength: better update semantics for repeated-key episodes.
- Weakness: dense, correlated keys are not orthogonal; a correction along one key direction can alter other associations.
- Weakness: the reference implementation loops over tokens. Do not assume linear asymptotic complexity implies good wall-clock throughput.
- Weakness: one scalar write gate and one scalar decay per head are coarse controls; no per-dimension erase/write control or explicit uncertainty state.
- Weakness: it can overwrite an old value without knowing whether the new evidence is more reliable.

### 1.3 Dual-timescale memory

File: `prototype/classiang_dual_timescale_memory.py`

- Shares Q/K/V projections between fast delta-rule state and slow additive trace.
- Gives the two paths separate decay/write projections and learns a read-mixing gate.
- Strength: avoids two unrelated key spaces and introduces distinct retention timescales.
- Unproven: the read gate may learn to suppress one path rather than coordinate complementary memories.
- Unproven: no result yet shows that the combined module beats each component at matched parameters, state size and compute.
- Weakness: both paths still use the same content coordinates; the design does not yet model episodic identity, source reliability, temporal validity, contradiction lineage or structured relations.
- Weakness: the fast sequential path remains on the critical path, even though the slow path is parallel-scanned.

### 1.4 Benchmark audit

File: `prototype/benchmark_classiang_content_addressable_memory.py`

The current benchmark is useful as a mechanism smoke test, but is not a sufficient architecture-selection benchmark.

1. Small fixed universe: 16 one-hot keys and 8 one-hot values.
2. Short horizon: training uses 2–6 writes; evaluation reaches only 12 writes.
3. Limited task semantics: one final query asks for one value; no multi-hop or relational composition.
4. Controlled but narrow collisions: repeated-key episodes exist, but collision rate, key similarity and overwrite depth are not independently swept.
5. No distractor or adversarial interference suite.
6. No stale-fact, source reliability, temporal validity, contradiction or provenance tasks.
7. No query-distance sweep independent of total write count.
8. No actual language-model next-token objective or next-byte NLL.
9. The vanilla GRU is not a strong modern sequence-model baseline.
10. No Gated DeltaNet, Mamba-2/SSD, Titans, Bayesian Layer or full-attention baseline.
11. Equal optimizer steps/examples are not equal FLOPs, memory bandwidth, parameter count or implementation overhead.
12. Three seeds are preliminary; confidence intervals and per-seed dispersion must be reported.
13. Training time alone does not establish inference latency, throughput, memory footprint or scaling.
14. Accuracy alone hides calibration, abstention, false retrieval and error severity.
15. No locked OOD rule families or longer-than-training context extrapolation.

The existing result tables must remain labelled synthetic associative recall. They must not be generalized to natural-language understanding, reasoning or long-term memory.

## 2. Research directions and what each solves

| Direction | Mechanism family | Main problem addressed | Key risk |
|---|---|---|---|
| Error-correcting fast weights | DeltaNet / Gated DeltaNet / Kimi Delta Attention | selective write, erase, overwrite and retention | key interference, recurrent update cost |
| Deep surprise-driven memory | Titans | decide what to memorize from prediction surprise; momentum and decay | inner-loop cost, memory overfitting |
| Unified memory objectives | MIRAS: MONETA, YAAD, MEMORA and related rules | compare memory update objectives under one framework | gains may depend on task and objective |
| Probabilistic memory | Bayesian Layer / probabilistic sequence layers | track uncertainty and collision risk in stored associations | covariance cost and numerical stability |
| State-space sequence memory | Mamba-2 / SSD | efficient long sequence processing | compressed state may lose precise facts |
| Explicit episodic memory | event store / retrieval-augmented memory | preserve source, time, version and exact evidence | retrieval and storage management |
| Learned memory agent | UMA-style joint memory maintenance and QA | learn CRUD/reconcile actions from downstream utility | reward hacking and expensive trajectories |
| Structured relational memory | SymbolGraph / hypergraph / CPG-EI | represent multi-entity, high-order and compositional relations | combinatorial explosion and spurious analogy |
| Continual learning | replay, consolidation, uncertainty-aware plasticity | prevent forgetting and stale-memory reuse | capacity growth and stability/plasticity tradeoff |

### 2.1 Literature anchors

- Titans: Behrouz, Zhong and Mirrokni, *Titans: Learning to Memorize at Test Time* (NeurIPS 2025). Study surprise-driven deep memory, momentum, adaptive decay and hybrid attention/memory layouts.
- MIRAS: Google Research's Titans/MIRAS research line. Compare memory update rules and their objectives instead of treating all fast-weight memories as equivalent.
- Linear attention architecture comparison (2026): compare DeltaNet, Gated DeltaNet, Kimi Delta Attention and Gated DeltaNet-2 on update/erase control, decay, expressivity, throughput and cross-layer routing.
- *Memory by Design: Probabilistic Sequence Layers* (2026): derive sequence memories from Bayesian filtering; mean and covariance jointly represent associations and uncertainty.
- *Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning* (EMNLP 2026): jointly train structured memory maintenance and question answering, including CRUD and raw-context retrieval.
- *From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents* (Findings of ACL 2026): evaluates memory consolidation and mutation; highlights stale/invalid memories and forgetting-aware accuracy.
- *When Continual Learning Moves to Memory* (2026): external memory relocates rather than removes the stability/plasticity problem; representation and retrieval organization both matter.
- MESU, *Bayesian continual learning and forgetting in neural networks* (Nature Communications 2025): uncertainty-aware plasticity and controlled forgetting.

Research links:
- https://arxiv.org/abs/2501.00663
- https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/
- https://academ.us/article/2607.07953/
- https://arxiv.org/abs/2605.31163
- https://aclanthology.org/2026.emnlp-main.1299/
- https://aclanthology.org/2026.findings-acl.1337/
- https://arxiv.org/abs/2604.27003
- https://www.nature.com/articles/s41467-025-64601-w

These papers are research inputs, not evidence that their methods will transfer to Classiang. Reproduce the relevant mechanism and compare under the same data and compute budget.

## 3. Recommended target architecture

Do not promote the current dual-timescale module as the final memory architecture. Evaluate a layered system with typed state and separate write/read policies.

### Layer A — Working memory

- Purpose: current chunk, active query, temporary reasoning state.
- Candidate: #719 native recurrent state mixer / bounded local attention.
- Lifetime: one chunk or active reasoning episode.
- Invariant: causal, resumable, bounded state; no hidden cross-session persistence.

### Layer B — Fast associative memory

- Purpose: recent key/value bindings, recent state changes and short-lived associations.
- Candidates: Gated DeltaNet, Delta-rule, Kimi Delta Attention and optimized chunkwise variants.
- Required controls: independent erase/write/decay gates, key normalization, collision handling and write confidence.
- Lifetime: short/medium horizon.

### Layer C — Slow consolidated neural memory

- Purpose: recurring patterns and compressed regularities that justify consolidation.
- Candidates: Titans surprise-driven deep memory and MIRAS update objectives.
- Required controls: surprise threshold, replay/validation, momentum, decay, anti-overwrite guard and bounded update cost.
- Lifetime: long horizon, but not immutable.

### Layer D — Explicit episodic and semantic evidence memory

- Purpose: exact facts, original spans, source identity, timestamps, versions, contradiction links and retrieval.
- Reuse existing ZPCM/M2 and evidence-governance work; do not create a parallel truth ledger inside Classiang.
- Retrieval must return source-backed records, not only latent vectors.
- Support append-only event history plus versioned current projections.

### Layer E — Structured relational memory

- Purpose: entity/role/temporal/cause relations, multi-hop paths and high-order combinations.
- Reuse SymbolGraph/M57-M58 and CPG-EI hypergraph research.
- Store provenance and uncertainty on every relation.
- Use sparse candidate generation and strict expansion budgets.

### Layer F — Memory controller and evidence arbitration

- Actions: WRITE, ERASE, UPDATE, CONSOLIDATE, RETRIEVE, VERIFY, RECONCILE, DEFER and FORGET.
- Inputs: query relevance, novelty/surprise, source reliability, age, contradiction, uncertainty, retrieval cost and task reward.
- Outputs: action plus reason code, evidence references and calibrated confidence.
- Training: downstream task utility plus memory-quality reward; evaluate with held-out future queries.
- Safety invariant: no unsupported memory update becomes authoritative solely because the model repeated it.

The layers should communicate through typed interfaces. The neural memory is a learned retrieval/compression mechanism; the explicit evidence store remains the authority for source facts.

## 4. V3 benchmark: required task matrix

### A. Capacity and scaling

Sweep key counts 16/64/256/1,024; value widths 8/32/128; write lengths 16/64/256/1,024/4,096; query distance independently from write count. Include memory-state bytes and peak activation memory.

### B. Collision and interference

Control collision rate (0/10/25/50/75%), cosine similarity between keys, repeated-write count, partial key overlap, near-duplicate values and adversarial distractors. Report both target recall and collateral damage to unrelated keys.

### C. Update semantics

Test insert, exact overwrite, partial correction, deletion/erase, retraction, conflicting sources, source-weighted update, stale version and out-of-order event arrival. Query both current truth and historical truth.

### D. Temporal and causal memory

Test recency, event ordering, valid-time vs observation-time, temporal intervals, causal chain retrieval and counterfactual revision. A fact correction must not silently rewrite what was known at an earlier time.

### E. Multi-hop and compositional retrieval

Test 2/3/4-hop chains, role binding, non-adjacent evidence, relation composition, cross-document joins and distractor-rich retrieval. Split by relation template and composition rule, not random rows alone.

### F. Continual learning

Stream changing distributions and measure new-task acquisition, old-task retention, stale-memory reuse, consolidation benefit, forgetting curve and recovery after correction. Include repeated exposure to detect overconfidence.

### G. Calibration and abstention

Report accuracy, NLL, Brier score, ECE, risk-coverage curve, abstention precision, false retrieval rate, unsupported answer rate and source-attribution accuracy. The system must distinguish UNKNOWN, AMBIGUOUS, CONFLICTED and BUDGET_EXHAUSTED.

### H. Systems efficiency

Measure training FLOPs, inference FLOPs/token, prefill throughput, decode throughput, p50/p95 latency, peak RAM/VRAM, state bytes/token, memory bandwidth, chunk size sensitivity and CPU/GPU scaling. Include warmup and repeated measurements.

### I. Real sequence-model validation

After synthetic gates, integrate only as an optional branch into #719 and measure next-byte/token NLL, perplexity, long-context retrieval, prompt sensitivity, generation quality and regression on short-context tasks. Compare against the unchanged #719 parent and matched strong baselines.

## 5. Baselines and ablations

Minimum baseline set:

1. Query-only/no-memory.
2. Diagonal scan / current #719 state mixer.
3. Vanilla GRU as a weak sanity control only.
4. Full softmax attention at feasible lengths.
5. Mamba-2 / SSD.
6. DeltaNet and Gated DeltaNet.
7. Kimi Delta Attention where reproducible code is available.
8. Titans-style surprise-driven memory.
9. At least one MIRAS objective (MONETA or YAAD) and a second objective if budget permits.
10. Bayesian Layer / probabilistic memory.
11. Explicit external key/value store with exact retrieval.
12. Hybrid fast+slow+episodic memory.

Ablate one factor at a time: write rule, erase gate, decay, key normalization, uncertainty/covariance, surprise, momentum, slow memory, explicit evidence store, controller, graph/hypergraph, and yixiang prior. Include parameter-matched, state-matched and FLOP-matched comparisons; no single matching criterion is sufficient.

## 6. Promotion gates

No candidate is promoted based on one aggregate accuracy number.

- Gate 0 — Contract: causality, streaming resume, finite gradients, state validation, determinism and no leakage.
- Gate 1 — Mechanism: exact overwrite, controlled partial update, erase, collision and collateral-interference tests.
- Gate 2 — Scaling: longer contexts and larger key/value spaces; report scaling curves, not a single endpoint.
- Gate 3 — Generalization: unseen key distributions, relation templates, distractors, OOD and multi-hop tests.
- Gate 4 — Reliability: calibration, abstention, provenance, stale-memory rejection and contradiction reconciliation.
- Gate 5 — Efficiency: exact compute/state accounting and strong baseline comparisons.
- Gate 6 — Language model: optional #719 integration; held-out next-token/next-byte NLL and no regressions.
- Gate 7 — CPG-EI contribution: demonstrate independent benefit from compositional/hypergraph/yixiang modules under matched budgets.

Use at least five seeds for promotion studies. Report per-seed results, mean, standard deviation and confidence intervals. Keep the final test locked until the protocol and thresholds are frozen.

## 7. Immediate execution order

1. Treat #748 as a research stack, not a production change. Preserve #719 → #736 → #748 dependency order.
2. Extend the benchmark to include controlled collision, partial-overlap, distractor, temporal update and multi-hop tasks.
3. Add Gated DeltaNet/Mamba-2 and explicit associative-store controls; use reproducible implementations and record exact source commits/licenses.
4. Run parameter-, state- and compute-aware ablations for additive, delta-rule and dual-timescale modules.
5. Implement probabilistic uncertainty as a separate candidate only after the collision protocol is stable.
6. Evaluate Titans/MIRAS-style surprise objectives and memory-controller policies.
7. Test external evidence memory by reusing ZPCM/M2 instead of duplicating its persistence/provenance layer.
8. Integrate the winning *combination of mechanisms*, not necessarily one winning module, into #719 behind an opt-in flag.
9. Promote only after the language-model and regression gates pass.

## 8. Non-goals and scientific safeguards

- Do not claim that a literature method is novel to CPG-EI merely because it is reimplemented.
- Do not claim a new memory principle without a formal distinction and ablation against the closest prior art.
- Do not treat synthetic key/value recall as language understanding.
- Do not let model-generated confidence substitute for source provenance.
- Do not conflate latent neural memory with authoritative historical records.
- Do not change Gold corpus, tokenizer, locked tests, default inference path or existing checkpoints in this research PR.
- Do not merge stacked PRs out of order or bypass repository review/branch protection.

## 9. Current decision

Keep additive, delta-rule and dual-timescale memories as competing research candidates. The dual-timescale architecture is a useful hypothesis, not yet a winner. The most promising direction is a hybrid of efficient recurrent fast memory, uncertainty-aware update rules, slow surprise-driven consolidation, and explicit provenance-bearing episodic/semantic memory coordinated by a learned controller.

The immediate bottleneck is **experimental coverage and baseline strength**, not a lack of another memory module.
