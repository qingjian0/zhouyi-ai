# Native Classiang verified-parallel decoder: first measured result

Date: 2026-12-07 (UTC workflow timestamp: 2026-12-06)

## Protocol

- Exact greedy-token equality with `generate_stream()` was asserted for every measured trial.
- CPU-only hosted runner; PyTorch 2.15.0+cpu; 1 CPU thread.
- Native Classiang configuration: dimension 16, one GRU layer, four Classiang slots, 64-token maximum prompt chunk, parallel horizon 4; 27,231 parameters.
- Seeds: 17 and 29; three fixed Chinese prompts; one warm-up; three timing repeats for each seed/prompt/method; 18 timing trials per method.
- New tokens: at most 32. The measurements are for this small pilot configuration and environment only.

## Results

| Method | Median latency | P95 latency | Tokens/s | Median-latency ratio vs serial |
|---|---:|---:|---:|---:|
| Serial greedy | 13.63 ms | 15.86 ms | 2,319.9 | 1.000x |
| Verified parallel, block 2 | 16.28 ms | 24.65 ms | 1,887.0 | 1.195x |
| Verified parallel, block 4 | 18.36 ms | 22.17 ms | 1,712.5 | 1.348x |

The mean draft acceptance rate was 1.04% for both block sizes. The verifier averaged 31.67 corrected draft tokens per request, so most speculative blocks were rejected and replaced through the causal path.

## Interpretation and decision

- All generated token tensors matched serial greedy exactly in this benchmark; the nine dedicated regression tests also passed.
- This first CPU pilot did **not** show a speedup. Verified decoding was slower than serial greedy for both tested block sizes.
- Keep this API as an experimental correctness-preserving decoder and a research baseline. Do not make it the default or claim lower latency / higher throughput.
- Before reconsidering promotion, improve draft acceptance, then rerun a matched multi-seed benchmark on target hardware with identical prompts, checkpoints, generation budgets, and warm-up/repeat policy.

The result artifact is `native-classiang-verified-parallel-benchmark` from workflow run [47709145975](https://github.com/qingjian0/zhouyi-ai/actions/runs/47709145975), artifact ID `16012007684`.

Claim boundary: this validates exact greedy output equivalence and records a negative performance result on one hosted CPU pilot; it is not a general performance conclusion for every device or model size.


## Frozen-trunk proposal-head distillation — exact-head result

Dedicated workflow [#47712871720](https://github.com/qingjian0/zhouyi-ai/actions/runs/47712871720) completed successfully on exact head `c3d8ac381b71e7dbe87eb727b5e579028994e953`. It uploaded artifact `native-classiang-verified-parallel-benchmark` (ID `16014680226`).

The experiment downloaded the exact admitted 64×2 checkpoints and 619-row license-isolated train/dev corpus. It trained only `parallel_token_heads.*` for one epoch (seed 17; AdamW lr 1e-4; reverse KL weight 1.0 + total-variation weight 0.1). The frozen causal GRU/Classiang trunk hashes matched exactly before and after in both cohorts; the parallel-head hashes changed. Both distilled checkpoints reloaded with the corrected full-model parameter count of 223,119, and both passed exact serial-greedy output-equivalence checks.

### Matched results

All timing measurements use one fixed trained checkpoint per cohort, three fixed Chinese prompts, 32 new tokens maximum, one warm-up, three repeats and 18 timed trials per method. The two seed labels repeat trials and do not reinitialize weights.

| Cohort | Block | Draft acceptance: base → distilled | Speed ratio: base → distilled | Distilled throughput |
|---|---:|---:|---:|---:|
| CC0-1.0 | 2 | 28.13% → 27.08% | 0.874× → 0.909× | 1,344.8 tokens/s |
| CC0-1.0 | 4 | 28.13% → 27.08% | 0.824× → 0.840× | 1,243.0 tokens/s |
| CC-BY-SA-4.0 | 2 | 35.42% → 40.63% | 0.920× → 0.953× | 1,351.9 tokens/s |
| CC-BY-SA-4.0 | 4 | 35.42% → 40.63% | 0.873× → 0.912× | 1,285.8 tokens/s |

A speed ratio below 1.0× means the verified speculative decoder is still slower than serial greedy. Distillation slightly improves the within-run ratio for every cohort/block combination, but CC0 draft acceptance falls by 1.04 percentage points while CC-BY-SA improves by 5.21 points. It is a cohort-dependent result, not a general acceptance gain. The remaining latency penalty is about 4.7%–15.9% by paired median speed ratio.

Checkpoint SHA-256:
- CC0 base: `a77142cd6b6be03f3da7568b9eb46a257a195ba34b1049f18f656fb4f2c68061`; distilled: `66bbed100229515f75d563b2a4ce9c669dd3521a731ae4636673c562e16605ab`.
- CC-BY-SA base: `f28ecbbbe2ee7f661300f4270d542469f63b487c7a9ba79fbd6da26e23a1fa2b`; distilled: `b7e14e35cb8b16dc9dba6583a8ca91e4cbd2b1f9d658590e62f9e54258ecb4a1`.

**Decision:** retain as an experimental correctness-preserving path only. Do not make it the default decoder or claim a speedup. The pilot is CPU-runner- and prompt-specific; both checkpoints remain unsupervised non-Gold pretraining candidates, locked test was not opened, and no semantic-quality claim is supported. More work is needed to improve acceptance and verify end-to-end speed on target hardware.
