# Finite Boolean SCM oracle

A dependency-free exact executor for finite acyclic Boolean structural causal models.

Supports structural equations as truth tables, topological execution, do(X=x) equation replacement, exact abduction over compatible exogenous states, individual counterfactuals preserving the same exogenous state, and three-valued counterfactual determinacy.

It does not discover causal graphs, infer identifiability from observational data, or assign probabilities to enumerated states. Uniform state counts are logical compatibility counts, not real-world probabilities.

Run tests: `python -m unittest discover -s tests -v`
