# ANC latent optimal control

## Research motivation

2026 work on test-time control treats reasoning as finite-horizon optimal
control over latent states; recurrent-dynamics research separately highlights
that test-time depth can become unstable. This prototype tests a compact bridge:
use a contractively parameterized latent transition, finite-horizon Riccati
planning, and bounded controls inside the ANC latent workspace.

Primary references:
- Beyond Test-Time Memory: State-Space Optimal Control for LLM Reasoning
  (ICML 2026): https://proceedings.mlr.press/v306/wang26jt.html
- Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning
  (ICML 2026): https://proceedings.mlr.press/v306/yang26t.html
- ATLAS: Learning to Optimally Memorize the Context at Test Time
  (ICML 2026): https://proceedings.mlr.press/v306/behrouz26b.html

## Implemented primitive

ANCLatentOptimalController uses a learned transition matrix projected to an
operator norm no greater than the configured contraction limit, a learned
control map, positive diagonal state/control costs, and a finite-horizon
Riccati recursion. It returns bounded controls, predicted latent states,
planning cost, terminal error, and an explicit stability-bound report.

## Evidence boundary

This is a differentiable LQR-style latent controller primitive. It is not yet
integrated into ANCSequenceTransition or trained on language/reasoning data.
The contraction certificate applies to the parameterized open-loop linear
transition; it does not certify the complete nonlinear ANC model or task
success. Benchmark against no-control, greedy one-step, and unconstrained
planning controls before any capability claim.

Run:

    python -m unittest tests.test_anc_latent_control -v
