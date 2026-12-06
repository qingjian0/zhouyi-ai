# CPG-EI native zero-shot compositional benchmark V3

## Why V3 exists

V2 reached 100% validation accuracy but only 75% locked-test accuracy. Its 24-example test had one held-out primitive triple whose six permutations all belonged to class 2; both learned models missed that entire triple. V2 source families were identity/provenance-disjoint but reused the same semantic feature inventory. V3 addresses both weaknesses. V2 locked-test compositions are excluded entirely from V3 training, validation and test.

## V3 protocol

- Eight primitive relation types are observed individually during training.
- Training uses 31 primitive triples (372 examples) across source-A and source-B.
- Six validation triples (36 examples) are held out and belong to source-C.
- Twelve fresh locked-test triples (72 examples) are held out and belong to source-D.
- Validation labels are balanced: 12 examples per class. Locked-test labels are balanced: 24 per class.
- All 28 primitive pairs and all eight primitive identities remain represented in training.
- The seven V1/V2 held-out triples are excluded from the entire V3 experiment to prevent reusing their evaluated labels as training data.
- Family feature pairings are compositional: training observes (domain-A, material-A) and (domain-B, material-B); validation uses the unseen cross-pair (domain-A, material-B); locked test uses (domain-B, material-A). Each factor is observed in training, but the held-out pairing is not.
- The target is a fixed, explicit nonlinear, order-sensitive synthetic rule. Test labels are never used for fitting or selection.

## Models and selection

Compare native `NativeStructureEncoder` against a one-hidden-layer tanh MLP. Each model's learning rate is selected on validation accuracy, with validation log loss as tie-breaker, then refitted on the full training set. The symbolic oracle is only a synthetic-rule ceiling.

Report train loss, validation and locked-test accuracy, macro-F1, log loss, calibration error, confusion matrices, and per-composition metrics across three seeds.

## V3 measured results

The exact CI artifact for commit `43427fed7aa13783e778b8ade9666a6859ca4e8d` completed successfully. All three seeds used 100 final-fit epochs and the locked test contained 72 examples.

| Split / metric | Native Classiang (seed 17 / 29 / 43) | Ordinary MLP (seed 17 / 29 / 43) |
|---|---:|---:|
| Validation accuracy | 88.89% / 83.33% / 83.33% | 83.33% / 83.33% / 83.33% |
| Validation macro-F1 | 0.8821 / 0.8302 / 0.8302 | 0.8279 / 0.8364 / 0.8324 |
| Locked-test accuracy | 86.11% / 83.33% / 83.33% | 83.33% / 83.33% / 84.72% |
| Locked-test macro-F1 | 0.8502 / 0.8249 / 0.8249 | 0.8246 / 0.8240 / 0.8381 |
| Locked-test log loss | 2.0187 / 2.0941 / 2.0073 | 2.9637 / 2.4412 / 2.9094 |

Across seeds, mean locked-test accuracy is 84.26% for native Classiang and 83.80% for MLP; mean macro-F1 is 0.8334 and 0.8289 respectively. Native Classiang has lower mean log loss (2.0401 vs 2.7714), but its mean calibration error (0.1454) is not better than MLP (0.1417). These small aggregate differences do not establish a robust native-architecture advantage.

### Composition-level failure pattern

The per-composition report reveals a systematic generalization gap rather than uniformly distributed errors:

- Native Classiang scores 0/6 on composition `0-3-6` for all three seeds.
- Native Classiang scores 2/6, 0/6 and 0/6 on `0-2-5` for seeds 17, 29 and 43.
- The MLP also scores 0/6 on `0-3-6` for every seed and 0/6, 0/6 and 1/6 on `0-2-5`.
- Both models score 6/6 on each of the other ten held-out compositions in every seed.

Training loss approaches zero for both models (native final losses 0.000698, 0.000540, 0.000557; MLP 0.001689, 0.002676, 0.001976), while the same two composition families remain difficult. This is evidence of a repeatable compositional blind spot, not proof that the models have inferred the generating rule. The symbolic oracle reaches 100% by construction.

### Train-only rule-recovery diagnostic

A separate, explicitly structured diagnostic searches the 3^7 coefficient space for a mod-3 polynomial over the seven terms `1, a, b, c, a*b, a*c, b*c`. It uses training labels only and does not inspect validation or locked-test labels. On this split it finds exactly one training-consistent coefficient vector: `(1, 2, 1, 2, 1, 1, 0)`. Applying that recovered rule yields 100% validation accuracy and 100% locked-test accuracy.

This is not a neutral architecture baseline: the hypothesis class is deliberately aligned with the synthetic generator family. Its purpose is diagnostic. It establishes that the training set contains enough information to identify the generating rule, while the neural models fail to recover it reliably. The result points to a representation, inductive-bias or optimization gap in the learned models rather than an information-theoretic impossibility in this split.

## Interpretation and next research gate

V3 is a useful improvement over V2's 75% locked-test accuracy, but the native model's mean accuracy advantage over the matched MLP is only 0.46 percentage points. The stable failure on `0-3-6` and weak transfer on `0-2-5` are the main result. Do not claim reliable zero-shot reasoning or learned general symbolic composition from this benchmark.

The next experiment should diagnose the two failing triples before expanding the benchmark: inspect their primitive-wise and ordered-pair feature coverage, run controlled ablations for family/domain/material factors and relation order, and compare the neural models against the train-only rule-recovery diagnostic. Any revised split or rule must be preregistered and evaluated on a newly locked test set; do not tune against these locked labels.

## Run

```bash
python -m prototype.cpg_ei_native_zero_shot_benchmark --seeds 17,29,43 --epochs 100 --output native-zero-shot-composition-benchmark.json
python -m unittest tests.test_cpg_ei_native_zero_shot_benchmark -v
```

A green workflow proves execution, not model superiority. This is synthetic compositional-transfer evidence only; it does not establish ancient-text semantics, Gold-level cognition, or full foundation-model capability.
