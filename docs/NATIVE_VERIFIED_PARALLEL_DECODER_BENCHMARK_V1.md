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
