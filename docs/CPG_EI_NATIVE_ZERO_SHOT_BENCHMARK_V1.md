# CPG-EI native zero-shot compositional benchmark V2

## Purpose and claim boundary

This benchmark tests whether the native role-bound Classiang structure encoder transfers a learned synthetic composition rule to unseen ordered triples in a held-out source family. It compares the native encoder with a conventional one-hidden-layer MLP. This is a controlled synthetic mechanism experiment, not ancient-text semantics, reviewed Gold, or proof of full foundation-model cognition.

## Split protocol

- Eight typed primitive relations are individually visible during training.
- Training uses two source families and all ordered length-three sequences except seven held-out primitive triples.
- Validation uses a third source family and six permutations each of three withheld triples (18 examples).
- Locked test uses a fourth source family and six permutations each of four other withheld triples (24 examples).
- All 28 primitive pairs remain represented in training, isolating transfer to unseen three-way combinations.
- The train graph contains only the two training source families. Validation and test graphs are used only after fitting.
- Labels come from an explicit nonlinear order-sensitive synthetic rule. Test labels are never passed to optimizers or model selection.

## Models and selection

- Native Classiang: `NativeStructureEncoder`, trained through its feature-cache and backpropagation path.
- Ordinary baseline: one-hidden-layer tanh MLP over position-wise one-hot inputs.
- Symbolic oracle: the known synthetic rule ceiling, not a learned competitor.
- Each model's learning rate is selected using validation accuracy, with validation log loss as tie-breaker. The selected configuration is retrained on the full training set. Locked-test labels are not used for selection.

Metrics include train loss, validation and locked-test accuracy, macro-F1, log loss, five-bin calibration error, and confusion matrices across three seeds.

## Execution

```bash
python -m prototype.cpg_ei_native_zero_shot_benchmark --seeds 17,29,43 --epochs 100 --output native-zero-shot-composition-benchmark.json
python -m unittest tests.test_cpg_ei_native_zero_shot_benchmark -v
```

CI uploads the JSON result. A green workflow establishes execution, not model superiority.

## V1 result

The first V1 experiment (five primitives, one six-example held-out triple, three seeds) found native Classiang at 0.50 validation and locked-test accuracy for all seeds, while the ordinary MLP reached 1.00. Native training loss remained around 0.68–0.73; MLP loss fell to around 0.009–0.011. This exposed underfitting in the current native encoder training configuration. V2 increases the primitive inventory and test coverage, and uses validation-only hyperparameter selection.


## V2 executed result (2026-12-06)

GitHub Actions run [47598065151](https://github.com/qingjian0/zhouyi-ai/actions/runs/47598065151), artifact `native-zero-shot-composition-benchmark`, benchmark commit `b7ec687db3a3f192d92da810c44ca0328297adf0`:

| Seed | Native locked accuracy | Native macro-F1 | Native log loss | MLP locked accuracy | MLP macro-F1 | MLP log loss |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0.75 | 0.764 | 1.693 | 0.75 | 0.789 | 1.908 |
| 29 | 0.75 | 0.764 | 0.466 | 0.75 | 0.789 | 3.254 |
| 43 | 0.75 | 0.789 | 0.877 | 0.75 | 0.789 | 0.324 |

Both learned models reached 1.00 validation accuracy for all three seeds, but only 0.75 locked-test accuracy. The V2 test contained four held-out triples; one triple, (1,4,7), has class 2 for all six permutations under the synthetic rule. The models failed to transfer that entire triple, accounting for six of the 24 errors. This shows why the aggregate 75% score must be read alongside per-composition confusion and class balance.

V2's source-family split is identity/provenance-disjoint, but its family graphs share the same semantic feature inventory; it does not test a domain-feature distribution shift. V3 therefore adds held-out cross-combinations of individually observed domain and attribute factors, and uses a fresh, larger, class-balanced locked-test set. V2 locked labels are not used to select V3 hyperparameters or test compositions.

CI run 47598065151 completed successfully: all four unit-test shards, Classiang CPU/training smoke, native lifecycle smoke, weak-bridge isolation, security/process integration, and orchestrator smoke passed. Research diagnostics also passed. Conditional RSS benchmarks were skipped by their workflow conditions.
