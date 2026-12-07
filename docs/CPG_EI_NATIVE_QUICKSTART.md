# CPG-EI native cycle quickstart

From a clean checkout with the repository's Python dependencies installed:

```bash
python -m prototype.cpg_ei_native_demo
python -m unittest tests.test_cpg_ei_native_demo tests.test_cpg_ei_native_cycle -v
```

The deterministic demo exercises the existing Yixiang state/transition encoding,
SROK hypothesis proposer, typed CSG-GCR coordinator, native Classiang model,
and shared CPG interop contract in one executable path.

## What the demo proves

- The modules can be composed through the existing `run_cpg_ei_native_cycle`
  entry point.
- Yixiang state and transition features reach the native model context.
- Candidate outputs retain evidence references and an immutable prediction
  commit digest.
- The result is reproducible for the fixed fixture and seed.

## What it does not prove

The fixture is synthetic, not a classical-text Gold record or a semantic
reasoning result. It does not enable E09/E12-A6 persistence, establish training
rights, open locked-test data, or demonstrate hardware parallel speedup.
Candidates remain `HYPOTHESIS_ONLY`. The demo intentionally does not create
another evidence ledger, lifecycle manager, or candidate registry.

For production evidence persistence, use the existing
`NativeLifecycleServices` path and supply evaluator feedback bound to the
exact evidence slice; do not synthesize evaluator feedback.
