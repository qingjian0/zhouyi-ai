# Classiang causal content-addressable memory experiment v1

## 1. Research question

Can a compact, causal, content-addressable memory improve retrieval of earlier, non-adjacent evidence compared with a diagonal affine recurrent scan, without introducing full pairwise token attention?

This is a targeted architecture experiment, not a claim that the proposed mechanism is novel or that it is already a better language model.

## 2. What the current scan does—and does not do

The current \`CausalParallelScanMixer\` computes a diagonal recurrence:

\`h_t = decay_t ⊙ h_(t-1) + drive_t\`

This gives a fast, exactly causal state update with an associative prefix scan. Its recurrent state dimensions do not directly address one another: the transition is elementwise before the output projection.

The existing \`ClassiangSlotWorkspace\` performs slot-to-slot interaction and per-position slot assignment. It enriches each position's current latent state, but it does not itself perform content-addressed retrieval from every earlier token position. Historical token information must already survive in the recurrent state.

That is a plausible bottleneck for tasks such as “select a, c and e from a, b, c, d, e”, long-distance relation matching, and retrieval of a specific earlier fact among distractors. This is a hypothesis to test—not a proven explanation for the Unicode generation collapse.

## 3. Candidate mechanism

Add a low-dimensional, multi-head fast-weight memory as an optional side path:

\`M_t = λ_t M_(t-1) + g_t k_t v_tᵀ\`

\`z_t = λ_t z_(t-1) + g_t k_t\`

\`r_t = (q_tᵀ M_t) / (q_tᵀ z_t + ε)\`

Here \`q_t\`, \`k_t\` are non-negative normalized content features, \`v_t\` is the value, \`g_t\` is a learned write gate, and \`λ_t\` is a learned per-head retention factor.

Every write is rank one. The state update is still an affine recurrence in the flattened memory matrix, so the existing associative prefix-scan primitive can compute all prefix memories. The module reads from the memory available at the current input position; a causal language-model head at position t predicts the next token, not the current input token.

This is not full softmax attention over a token-by-token score matrix. It has a bounded state of \`heads × key_dim × value_dim\` per stream. Cost grows with this state size and sequence length; throughput must be measured rather than assumed.

## 4. Implementation boundary

The prototype is isolated in \`prototype/classiang_content_addressable_memory.py\` and does not modify:
- the native GRU model or its checkpoints;
- the diagonal scan mixer;
- the shared recurrent-depth model;
- tokenizer IDs, data admission, or Gold/locked-test boundaries;
- any default inference or training path.

It currently supplies a tested memory primitive and trainable projection module. It is not yet wired into a text language model, and synthetic retrieval tests do not demonstrate learned reasoning.

## 4A. Relationship to existing Zhouyi-AI memory and reasoning systems

This experiment is **not a replacement for the repository's existing persistent memory or symbolic retrieval stack**:

- `prototype/zpcm_memory.py` (ZPCM) is an append-only, provenance-preserving SQLite event projection with typed assertions, bounded scopes and durable retrieval. Its purpose is evidence governance and persistent memory, not differentiable token-time recall.
- `prototype/m2_memory_packet.py` and `prototype/m2_memory_lexical_retrieval.py` build bounded evidence packets and perform lexical candidate retrieval. The lexical retriever is deliberately not semantic/vector retrieval.
- `prototype/classiang_native.py` and `prototype/classiang_native_nonpath_mapping.py` operate on evidence-bound SymbolGraphs and typed binary/n-ary relations. The non-path mapping adapter reuses the M57/M58 solver; it is a bounded structural mapping operation, not a learned in-sequence language memory.
- `docs/LONG_CONTEXT_MEMORY_RUNTIME_V1_2026-11-12.md` defines the external-evidence/active-working-set separation, RSS budgets and K0/K1/K2 acceptance. Those budgets remain targets, not achieved measurements.

The proposed fast-weight state is a different layer: a **trainable, short-lived latent memory inside the sequence model**. It carries no durable source references, license provenance, event history or restart persistence. It must never become a second evidence ledger. If eventually integrated, the intended composition is: ZPCM/M2 retrieve source-grounded evidence; the language model's latent memory supports within-sequence contextual recall; the native SymbolGraph/hyperedge stack performs explicit structural composition. These layers must be evaluated independently and end-to-end.

## 4B. Novelty and prior-art boundary

The recurrence in this prototype is a normalized, decayed linear-attention / fast-weight memory form. It is **not a new memory principle**. Its research value is whether this compact realization composes cleanly with Classiang's causal scan and gives useful recall at the project's parameter/state budget.

Relevant prior work makes the limits explicit:
- Test-time regression unifies linear attention, state-space models, fast-weight programmers and other sequence layers as associative recall mechanisms. This prototype belongs to that family; it should not be described as a novel alternative to attention merely because it uses a matrix-shaped recurrent state.
- Mamba-3 uses richer recurrent dynamics, complex-valued updates and MIMO to improve retrieval and state tracking; it is a stronger comparison point than a diagonal scan alone.
- Recent analysis of linear-attention memory finds selective content writes and reads but also cross-fact interference, and shows recall degrades as memory load increases. Capacity and interference therefore need direct measurement.
- Recent synthetic recall work finds linear-attention models may have substantial recall capacity, but ordinary LM training does not reliably teach context copying; explicit recall supervision can improve it. This makes training objective/recall curriculum as important to test as the architecture itself.

The experiment must compare against GRU, diagonal scan, and at least one stronger associative-recall baseline (e.g. a delta-rule / Gated DeltaNet-style update where practical). It must test overwrite, collisions, interference under growing memory load, held-out key/value pairs and longer-than-training sequences. A passing exact one-step unit test is necessary but not evidence of learned recall.

## 5. Required experiments before integration

### A. Mechanism correctness

- Exact retrieval of a matching historical key in the presence of a distractor key.
- Future-token perturbation must not change earlier readouts.
- Chunked streaming with carried memory must match one-shot execution.
- Gradients through query, key, value, write and retention projections must be finite.

### B. Controlled synthetic retrieval

Use randomized key/value streams with increasing sequence length, distractor count and query distance. Include non-adjacent composition and repeated-key overwrite cases. Hold out key/value combinations and sequence lengths at evaluation.

Compare at matched parameter and compute budgets:
1. diagonal affine scan (\`#736\`);
2. native GRU baseline (\`#719\`);
3. fast-weight content-addressable memory;
4. memory plus the existing Classiang slot/hyperedge workspace.

Report exact-match accuracy by distance, distractor count and held-out combination—not only aggregate accuracy. Include no-memory and shuffled-history controls.

### C. Text-model integration gate

Only after A and B pass:
- integrate as an optional branch into the native recurrent language model;
- compare next-byte NLL in bits per original UTF-8 byte, generation prompt sensitivity, repetition and unique-character ratio;
- use identical source rows, train/dev family split, tokenizer, optimizer steps, seed matrix and parameter/compute accounting;
- compare with both the GRU and diagonal-scan models;
- retain separate CC0 and CC-BY-SA artifacts and all current source-use restrictions;
- do not read locked-test or promote semantic Gold data during architecture exploration.

### D. Promotion gate

Do not merge this as the default architecture unless it:
- improves held-out retrieval on multiple seeds and sequence lengths;
- improves or at least does not regress compute-matched text validation;
- shows prompt-conditioned generation on varied in-vocabulary and OOV prompts;
- beats a simple n-gram baseline on the same examples and scoring units;
- has a measured throughput/memory advantage or a clearly justified capability gain.

## 6. Research context

Recent sequence-model research supports testing richer state updates rather than assuming that a simple diagonal recurrence is sufficiently expressive. Mamba-3 studies more expressive recurrent dynamics and multi-input/multi-output state updates; Sequential Parallel Duality in Prefix-Scannable Models broadens the design space beyond the narrow standard associative scan. These results motivate the experiment, but do not validate this implementation.

For the parallel denoising route, recent diffusion-language-model research also identifies a factorization barrier: predicting multiple positions independently can discard dependencies needed for coherent text. That makes dependency-sensitive evaluation essential, but it does not establish the cause of this repository's observed collapse.

References:
- Mamba-3, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html
- Sequential Parallel Duality in Prefix Scannable Models, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/4fef2f009c960581664363987fbe34d5-Abstract-Conference.html
- When i.i.d. Factorization Breaks Language, EMNLP 2026: https://aclanthology.org/2026.emnlp-main.193/
- Breaking the Factorization Barrier in Diffusion Language Models (CoDD), ICML 2026: https://proceedings.mlr.press/v306/li26fd.html
- Wang, Shi and Fox, "Test-time regression: a unifying framework for designing sequence models with associative memory", JMLR 27(169), 2026: https://www.jmlr.org/papers/v27/25-0903.html
- Lee et al., "How Linear Attention Remembers", arXiv:2609.33093, 2026: https://arxiv.org/abs/2609.33093
- Lindqvist and Orvieto, "Eliciting the Recall Capacity of Linear Attention", arXiv:2611.32969, 2026: https://arxiv.org/abs/2611.32969
- Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", ICLR 2025: https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html
- Hatamizadeh, Choi and Kautz, "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention", arXiv:2605.22791, 2026: https://arxiv.org/abs/2605.22791
- Oh et al., "Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration", arXiv:2611.32063, 2026: https://arxiv.org/abs/2611.32063

## 7. First learned-recall result (three-model pilot)

GitHub Actions run `47776794918` completed successfully and uploaded artifact `16039909641`. It trained three seeds (17, 29, 43), 300 optimizer steps × 128 fresh episodes per seed/model. Training episodes contained 2–6 unique key/value writes; evaluation used new random mappings with 2, 4, 6, 8, 10 and 12 writes (1,024 episodes per length).

| Model | Parameters | Recurrent state scalars / stream | Mean accuracy, all lengths | Mean accuracy, 8–12 writes |
|---|---:|---:|---:|---:|
| Content-addressable memory | 2,286 | 144 | 66.02% | 51.23% |
| Diagonal parallel scan | 3,024 | 26 | 36.06% | 28.50% |
| Same-width vanilla GRU control | 4,428 | 26 | 36.37% | 28.20% |

The content-addressable model led both controls on both accuracy aggregates for all three seeds. Its 8/10/12-write accuracies remained non-trivial, but degraded as memory load increased. The memory model also used more recurrent-state scalars (144 versus 26) and took about 1.5 seconds per 300-step run on the hosted CPU runner versus about 0.5 seconds for the controls. These timings are environment-specific.

This is evidence that the learned module can use fresh in-sequence key/value mappings rather than merely pass an algebraic retrieval test. It is **not** a compute-matched result: optimizer steps and examples were matched, not FLOPs or state capacity. The vanilla GRU is a small generic control, not the full repository #719 architecture.

## 8. Query-only control and overwrite follow-up

GitHub Actions run `47776917055` completed successfully and uploaded artifact `16039249734`. It added a query-only classifier that sees the final query token but none of the earlier writes:

| Model | Mean accuracy, all lengths | Mean accuracy, 8–12 writes |
|---|---:|---:|
| Query-only / no memory | 12.33% | 12.11% |
| Diagonal parallel scan | 36.06% | 28.50% |
| Same-width vanilla GRU | 36.37% | 28.20% |
| Content-addressable memory | 66.02% | 51.23% |

The query-only result is near the 12.5% chance level for eight values. This supports the interpretation that the earlier gains come from using the write history, not answer leakage in the query feature.

A repeated-key unit test exposed an important limitation: the additive fast-weight update returns the mean of two conflicting values written under the same key; it does not perform last-write-wins overwrite. A separate sequential delta-rule candidate is now isolated in `prototype/classiang_delta_rule_memory.py`. Its residual update corrects the value currently stored at a key, and a one-hot repeated-key test verifies exact overwrite. Because this state transition depends on the previous memory read, it is not the same diagonal affine recurrence and currently uses a sequential time loop; throughput must be measured rather than presumed.

GitHub Actions run `47777928140` completed successfully and uploaded artifact `16041221742`. It uses three seeds (17, 29, 43), 300 steps × 128 episodes per seed/model/task, 1,024 new episodes at each held-out write count, and five models across both task families.

### v2 result: unique-key associative recall

| Model | Parameters | State scalars | All lengths | 8–12 writes |
|---|---:|---:|---:|---:|
| Query-only / no memory | 216 | 0 | 12.33% | 12.11% |
| Diagonal scan | 3,024 | 26 | 36.06% | 28.50% |
| Vanilla GRU control | 4,428 | 26 | 36.37% | 28.20% |
| Additive content-addressable | 2,286 | 144 | **66.02%** | **51.23%** |
| Delta-rule memory | 2,286 | 128 | 64.23% | 51.33% |

### v2 result: repeated-key, latest-write-wins retrieval

| Model | All lengths | 8–12 writes |
|---|---:|---:|
| Query-only / no memory | 12.75% | 12.60% |
| Diagonal scan | 38.07% | 31.08% |
| Vanilla GRU control | 37.85% | 30.71% |
| Additive content-addressable | 65.67% | 52.01% |
| Delta-rule memory | **70.09%** | **59.03%** |

The delta-rule model's accuracy by write count on repeated-key episodes was 92.81%, 80.53%, 70.12%, 63.80%, 57.42% and 55.86% for 2, 4, 6, 8, 10 and 12 writes. Both memory families degrade as the memory load rises; the delta rule preserves more last-write recall in the harder repeated-key setting. Across the three seeds, its repeated-key long-context average was 59.03% versus 52.01% for additive memory. In unique-key recall the additive model held a small overall lead (66.02% versus 64.23%), while the long-context means were nearly tied (51.23% versus 51.33%).

The no-memory control stays near the 12.5% random baseline for eight values. This supports the conclusion that the gains depend on the write history. The two memory models have the same 2,286 trainable parameters; the delta-rule uses 128 state scalars versus 144 for additive memory. On this short synthetic workload, mean training time was approximately 1.27 seconds for delta-rule and 1.58 seconds for additive memory per 300-step run on the hosted CPU runner. This is a workload-specific measurement, not evidence that sequential delta-rule updates scale faster: the delta rule uses a token loop, while the additive mechanism uses an associative scan.

The comparison matches optimizer steps and examples, not FLOPs, bandwidth or all implementation overhead. The GRU is a small generic control, not the full #719 model. Three seeds and a single small vocabulary/key space are early evidence, not a general capability result.

Do not infer natural-language generation, classical understanding, symbolic reasoning or general intelligence from this synthetic result. Promotion still requires larger key/value spaces, controlled collision rates, distractor and overwrite stress tests, longer-than-training contexts, compute/state accounting, stronger sequence-model baselines (including Gated DeltaNet/Mamba-style comparisons), and a controlled integration into the #719 text model.



## 10. Dual-timescale follow-up — exact head edf0661

The dual-timescale candidate composes a fast sequential delta-rule state with a slower additive associative state. The two paths have independent retention/write controls and a learned read-mixing gate. The benchmark uses the same full key/value dimensions for both paths (16 keys × 8 values); this is not a reduced-width special case.

Exact-head workflow [47779342014](https://github.com/qingjian0/zhouyi-ai/actions/runs/47779342014) passed mechanism tests, compile checks, and the six-model/two-scenario learned-recall benchmark. Artifact: `classiang-associative-recall-edf0661fa23f67c9d49ad2779b954268b219b9ee` (ID `16042260502`).

| Model | Parameters | State scalars | Unique-key all / 8–12 | Repeated-key all / 8–12 |
|---|---:|---:|---:|---:|
| Additive memory | 2,286 | 144 | 66.02% / 51.23% | 65.67% / 52.01% |
| Delta-rule memory | 2,286 | 128 | 64.23% / 51.33% | 70.09% / 59.03% |
| **Dual-timescale memory** | **2,383** | 272 | **71.68% / 58.72%** | **73.25% / 62.79%** |

The dual-timescale model leads both task families and all tested seeds. It adds only 97 trainable parameters over either single-memory candidate, but carries 272 state scalars—more than either single path—and its mean 300-step CPU training time was about 1.95 seconds per run versus 1.16 seconds for additive memory and 0.92 seconds for delta-rule in this short workload. These are environment- and sequence-length-specific measurements, not throughput guarantees.

Per-length mean accuracy for the dual-timescale candidate:

| Writes | Unique keys | Repeated keys |
|---:|---:|---:|
| 2 | 96.8% | 95.6% |
| 4 | 84.1% | 82.3% |
| 6 | 73.0% | 73.2% |
| 8 | 64.6% | 67.8% |
| 10 | 58.2% | 62.2% |
| 12 | 53.4% | 58.3% |

This is the strongest candidate in the current synthetic matrix. It is not yet a production recommendation: the experiment still uses 16 keys, 8 values, three seeds and short contexts; optimizer steps/examples are matched, not FLOPs or memory bandwidth; and the GRU is not the full #719 model. The fast delta path remains sequential, and the combined state is larger.

## 11. Current conclusion and next gates

The evidence now supports keeping three separate candidates:
- Additive content-addressable memory for associative retrieval with parallel prefix scan.
- Delta-rule memory for last-write-wins correction.
- Dual-timescale memory as the best current synthetic-task candidate, combining the two behaviors.

Do not wire any candidate into the text-model default yet. Next run larger key/value spaces (at least 64/128 keys), controlled collision and distractor-load sweeps, longer contexts (16/24/32 writes), more seeds, shuffled-history controls, and explicit FLOP/state/latency/peak-memory accounting. Compare against the full #719 GRU and #736 scan implementations plus a stronger Gated DeltaNet-style baseline. Only then consider an optional #719 language-model integration with prompt-sensitivity, next-byte NLL and free-generation anti-collapse gates.

The PR stack (#719 → #736 → #748) remains Draft; do not merge independently. No locked-test data, semantic Gold status, tokenizer, corpus admission, default inference path, `dev` or `main` content was changed by this research.
