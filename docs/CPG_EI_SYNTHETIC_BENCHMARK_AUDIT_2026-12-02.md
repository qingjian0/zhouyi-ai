# CPG-EI Synthetic Benchmark Audit — 2026-12-02

## Scope and provenance

Fourteen CPG-EI benchmark workflows completed successfully on temporary PR head `d48121ca48feeac8b7a7fe443156292e6f8a8dd2`. A tree comparison against the then-current `dev` base (`ee9a7326f41e930c33a9586e20d30af3fb00f183`) shows that no CPG-EI implementation source was changed in that run; only workflow, M1/M2 performance work, and temporary test-runner annotations differed. The temporary CPG-EI test annotations were reverted before PR #666 was merged.

All fourteen workflow artifacts were downloaded and their ZIP SHA-256 values recomputed locally. These are synthetic Boolean benchmark outputs. They are not observations from the Zhouyi corpus, not evidence of historical source authenticity, and not Gold/training data.

## Findings

### 1. Degree-bounded ANF identifiability

Run [46865011731](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011731) evaluated 512 output systems across Boolean monomial bases of degree 0–8. The unique-solution rate rose from 1.37% at degree 0 to 63.67% at degree 3, but fell to 0% at degree 4 and above. At degree 4–8 every system was consistent, yet mean nullity grew from 35 to 128. This is a concrete identifiability boundary: expanding the hypothesis basis can make every observed system consistent while making the underlying rule non-identifiable. Do not report oracle-in-basis as recovered rule when the system is underdetermined.

### 2. Mixed-operator discovery and structural aliases

Run [46865011745](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011745) searched 3,864 hypotheses, corresponding to 3,388 distinct truth functions and 476 structural aliases. On its locked reporting stratum (80 families / 640 outputs), semantic-function recovery was 99.53%, operator recovery 92.03%, exact-rule recovery 91.56%, while teacher-function identifiability was only 63.75%. This supports keeping semantic equivalence, operator recovery, exact syntax recovery, and identifiability as separate metrics. The family split is a reporting stratum with per-family adaptation, not a cross-family transfer test.

### 3. Held-out-family few-shot symbolic adaptation

Run [46865011450](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011450) used disjoint teacher-family groups and evaluated 960 test-family cases per support size. The target family receives labeled support examples, so this is few-shot adaptation, not zero-shot transfer:

| Support states per target family | Symbolic bit accuracy | Symbolic exact-state accuracy | Majority bit accuracy | Majority exact-state accuracy |
|---:|---:|---:|---:|---:|
| 16 | 88.86% | 43.54% | 78.26% | 12.57% |
| 32 | 97.08% | 80.72% | 78.59% | 12.92% |
| 64 | 99.12% | 93.47% | 78.58% | 12.81% |

The support-size trend is strong within this declared finite Boolean grammar. It does not establish natural-language or Yi-Xue understanding.

### 4. Compositional out-of-grammar stress test

Run [46865011380](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011380) used a target composition excluded from the symbolic candidate grammar. Locked mean bit / exact-state accuracy was 68.95% / 32.29% for symbolic, 46.68% / 14.06% for full polynomial, and 56.84% / 11.98% for the symbolic-support hybrid. The result is a useful stress test, not a claim that the grammar has learned the missing composition: exact-state performance remains limited and the dataset is synthetic.

### 5. Five-seed mixed-operator comparison

Run [46865011555](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011555) covered 5 independent seeds, 40 teacher families and 10,240 rows. On locked report-only states, the full polynomial model averaged 86.15% bit accuracy / 24.92% exact-state accuracy; unary-only averaged 79.98% / 13.75%; training-majority averaged 77.72% / 11.37%. All full-polynomial and unary-only family losses decreased. This supports the value of higher-order features on this synthetic task, not cross-family meta-learning.

### 6. Matched symbolic / trainable baseline and constrained hybrid

Run [46865011550](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011550) compared exhaustive symbolic selection and a trainable full-polynomial classifier on matched per-family splits. On the locked reporting stratum, symbolic achieved 100% bit accuracy and 100% full-truth-table exact rate, with 87.5% operator recovery; teacher-function identifiability was 54.17%. The trainable model achieved 83.40% locked bit accuracy and 13.54% exact-state accuracy. This is not a held-out-family test: each family is independently adapted.

Run [46865011373](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011373) compared three compute-accounted methods on the same corpus: exhaustive symbolic (13.40 s; 99.90% locked bit accuracy, 98.44% full-truth-table exact rate), full polynomial with early stopping (7.71 s; 86.13% / 23.63%), and symbolic-support-constrained hybrid (22.56 s; 90.04% / 41.21%). The hybrid used 1,816 total coefficients versus 16,384 for the full polynomial model, but was slower because symbolic candidate search and constrained fitting add work. This is a quality/compute trade-off, not an unconditional win.

### 7. Optimizer and feature-cache performance

- Run [46865011639](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011639) measured the pre-cache scalar reference at 244.418 s versus NumPy float64 vectorized at 1.896 s (128.90×).
- After scalar fallback feature caching, PR #667 run [46867903689](https://github.com/qingjian0/zhouyi-ai/actions/runs/46867903689) measured scalar at 129.182 s and NumPy vectorized at 2.463 s (52.45×). The scalar fallback itself is about 1.89× faster / 47.1% lower wall time. Training/development/locked bit and exact-state metrics, best epochs and early-stop decisions matched; maximum best-development-loss delta was 2.22e-16. Corpus generation was excluded from both measurements.
- PR #667 (`7ab6f97abc4cf27b6952db79c41cad097a1074d4`) is merged to `dev`: scalar early stopping now pre-encodes train and development feature rows once per fit and reuses them across epochs; the NumPy vectorized implementation remains preferred when NumPy is available, and the stdlib fallback remains available without NumPy. Feature-encoding counts are now reported by each fitter rather than inferred from backend names.
- New scalar-cache comparison artifact `15595974956`, ZIP SHA-256 `6e35a276c52da90a09ae705e3368cf26c22b670373652e3d8190fa9d63e956da`.
- Run [46865011506](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011506): pre-encoded feature caching reduced feature encodings from 3,276,800 to 32,768 and measured 1.82× speedup; model weights were identical. Traced peak allocation rose slightly from 1,168,040 to 1,217,232 bytes, so the cache has a small memory cost.
- Run [46865011551](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011551): paired Python/NumPy hybrid end-to-end speedup was only 1.12×. Predictions and locked metrics were identical and selected epochs matched 64/64, but exact weight digests matched only 9/64. Keep this distinct from the 52.45× current isolated optimizer result (128.90× was the historical pre-cache scalar comparison); floating-point weight identity is not established for the paired hybrid path.

### 8. Early stopping and adaptive learning-rate result

Run [46865011493](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011493) reported 86.13% locked bit accuracy / 23.63% exact-state accuracy, with 5/8 families early-stopped and 439.625 mean epochs. Run [46865011588](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011588) had the same locked metrics but averaged 462.875 epochs, 2.25 learning-rate reductions and only 4/8 early-stopped families. The adaptive schedule did not demonstrate an efficiency or accuracy win in this comparison; do not make it the default based on this run.

Run [46865011394](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011394) provides the standalone trainable polynomial baseline: 85.52% locked bit accuracy / 20.90% exact-state accuracy, with loss decreasing for all families.

Run [46865011870](https://github.com/qingjian0/zhouyi-ai/actions/runs/46865011870) shows symbolic sample-efficiency recovery rates of 91.67%, 95.83%, 100%, and 100% at 16, 32, 64, and 128 support states respectively; operator recovery remained 87.5% and teacher-function identifiability 54.17%. The trainable model's locked bit accuracy was 82.86%, 84.06%, 85.79%, and 85.52% at those support sizes.

## Artifact integrity manifest

Each ZIP was downloaded from the corresponding GitHub Actions artifact and locally SHA-256 checked:

| Experiment | Run ID | Artifact ID | ZIP SHA-256 |
|---|---:|---:|---|
| Degree-bounded ANF identifiability | 46865011731 | 15596195747 | `493f059d11269e4f142ad10261c2c3f1dccd2922b4440c835f7d0196c810f0cf` |
| Early stopping | 46865011493 | 15595955958 | `92da7a9edd484b78d6617c5d9cddf67e21828e683b5adbae2e64d165584d7919` |
| Pre-encoded feature cache | 46865011506 | 15594004594 | `53ce2929d0f5b931214ff7b110cc5c7e8b86a3c7575fc65fd0143e8567ddb0c2` |
| Trainable polynomial baseline | 46865011394 | 15593639941 | `bdf0fd54d922b2c3999ff1912290ace69c5ca8904b02e8bd17c98b0b4db5f3a1` |
| Compositional OOD | 46865011380 | 15596250501 | `3b980e2f38171a82a855dfd0d2af8cfbf72817ea5ffb5be4b933ce06b06eeae6` |
| Matched baseline comparison | 46865011550 | 15596026132 | `8d8b5298c99d530c9df125eb8a29c9185a6abb1c64aec8a5388e39ef4d755c3c` |
| Sample efficiency | 46865011870 | 15595506337 | `0e15977a835e9cdb55e8eeaa3e59c5ff789a1cecd30c21a33c5f851f607e7bd4` |
| Mixed-operator discovery | 46865011745 | 15595453798 | `deef36483b6f141e790f18fbfa3df2927a6d7a7c8bdcc75585d253abd5434e68` |
| Held-out-family few-shot symbolic | 46865011450 | 15594139407 | `f060d066731df8de148a03c7d18b1a0e0199ff9680c14cba2f46e468b7576185` |
| Compute-accounted hybrid | 46865011373 | 15594119342 | `9568573ae30345224c4a86039288b736832ee7a3cd224dd722411e769df7aaea` |
| Paired NumPy hybrid | 46865011551 | 15595775574 | `eeda4cdfd1b5fe9726bc4c75b739152400ba20430d0356341dadea940631c430` |
| Mixed-operator multi-seed v3 | 46865011555 | 15594948816 | `0691f54e2e744a59267c9cc6a25b60927af010cd2b0fa6cedc05075140232290` |
| Vectorized optimizer speed (pre-cache scalar reference) | 46865011639 | 15594244809 | `8492057c209c05bc712b1c91534d3669e16ee1171ca6bd59964e87ab3b7efc05` |
| Vectorized optimizer speed (cached scalar fallback) | 46867903689 | 15595974956 | `6e35a276c52da90a09ae705e3368cf26c22b670373652e3d8190fa9d63e956da` |
| Adaptive learning-rate schedule | 46865011588 | 15595367226 | `b806c83ea988bd90f82c140ffd63ab77a0dd2a89fdf755690a07aaaec6009fbc` |

## Decision boundary

These results justify retaining the synthetic CPG-EI benchmark suite, explicit identifiability metrics, the NumPy vectorized early-stopping path, and the symbolic-support hybrid as a research candidate. They do not justify claims about Yi-Xue understanding, real Zhouyi text comprehension, causal discovery, open-world relation induction, or Transformer superiority. No artifact is admitted as Gold or training data, and no M1 source, rights, or reviewer gates are affected.

## Follow-up: scalar fallback feature caching (PR #667)

PR #667 ran on the same synthetic optimizer corpus and completed all required validation, including the four CPG-EI slow diagnostics, the full four-shard unit suite, compute-accounted hybrid, NumPy hybrid, paired hybrid, and all triggered CPG-EI benchmark workflows. The implementation and tests were merged to `dev` as `7ab6f97abc4cf27b6952db79c41cad097a1074d4`.

The 128.90× figure is retained only as the historical pre-cache scalar comparison. The current comparison is 52.45× against the improved scalar fallback; the fallback itself now takes 129.182 s instead of 244.418 s. The feature-cache change did not alter training labels, early-stopping selection, or locked evaluation.