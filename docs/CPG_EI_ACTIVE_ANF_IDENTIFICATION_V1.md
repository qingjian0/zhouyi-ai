# CPG-EI active ANF identification v1

## Why this experiment exists

The degree-bounded ANF audit found a sharp identifiability boundary on 8-input Boolean systems with 128 training observations per output:

- degree 3: 93 coefficients, but 36.3% of systems are inconsistent with the restricted class;
- degree 4: 163 coefficients, rank 128 and nullity 35; every system is consistent, but none is uniquely identified;
- degree 5: 219 coefficients, nullity 91; 88.9% of teacher functions lie in the class, but the training system is still underdetermined.

A fit to the observed data therefore does not distinguish a correct rule from an observationally equivalent alternative.

## Method

Reuse the existing degree-bounded GF(2) solver and mixed-operator corpus. For each family/output and degree d in {3,4,5}:

1. Build the affine solution space using training states only.
2. Rank development queries by whether their monomial feature row increases GF(2) rank.
3. An independent row yields exactly one bit of information for a uniform affine solution space; ties use deterministic state-mask order.
4. Reveal the selected development target, update the affine system, and reject the declared degree class immediately if it becomes inconsistent.
5. Once no independent query remains, use remaining development rows as falsification checks.
6. Report identified-and-development-validated, ambiguous, model-class-rejected, or budget-exhausted outcomes.

The locked split is never read by the implementation or used for selection.

## Key distinction

A uniquely fitted low-degree model is not automatically correct. The AND(x0,x1) test demonstrates this: three training states uniquely fit the degree-1 all-zero model, but the held-out development query (1,1) falsifies it. Therefore, unique coefficient recovery is reported only after all permitted development queries agree.

## Reproducibility

- 64 independent synthetic teacher families, 8 inputs, 8 outputs.
- 128 train / 64 active-development / 64 locked states per family.
- Seed 20261114.
- Degrees 3, 4, 5.
- Exact train/dev split and source generator reused from the degree-bounded ANF study.
- Machine-readable report and CI tests uploaded as a workflow artifact.

## Claim boundary

This is active identification over finite synthetic Boolean functions with a declared ANF degree bound. It does not demonstrate cross-family transfer, natural-language reasoning, Yi-Xue understanding, causal discovery, or open-world rule induction.
