# ANC shared latent bridge v1

Status: executable research prototype with gradient-path tests. It is not a
Gold-trained result, a language-model capability result, or an AGI claim.

## Motivation

The ANC-Ω language model already exposes pooled causal text states, and the
native Classiang substrate represents evidence-reviewed symbols and relations.
Before this change, those paths met at orchestration boundaries but had no
trainable shared representation.

## Implementation

`prototype/anc_shared_latent.py` adds:

- `ANCSharedLatentBridge`: encodes typed symbol and relation records from a
  `SymbolGraph` into the language model width using a trainable UTF-8 byte
  embedding, ordered role-to-participant grounding, and graph fusion. Reversing
  source/target assignments changes the latent; sample-specific IDs do not.
- `anc_joint_structure_loss`: applies the existing symmetric contrastive
  structure-alignment objective to pooled causal text states and graph latents.
- strict graph validation requiring reviewed evidence before encoding.
- a separate bridge module so existing GRU and ANC language checkpoints remain
  loadable and parameter-count comparisons remain explicit.

Example training integration:

```python
output = language_model(input_ids)
loss_lm = causal_language_loss(output["logits"], input_ids)
loss_joint = anc_joint_structure_loss(
    language_model, output, reviewed_graph_batch, bridge,
)
loss = loss_lm + alignment_weight * loss_joint
optimizer = torch.optim.AdamW(
    list(language_model.parameters()) + list(bridge.parameters()),
    lr=learning_rate,
)
```

The bridge must be trained jointly with the language model and included in the
optimizer. This PR adds the differentiable path and tests; it does not claim a
Gold corpus has been admitted or that full joint training has run.

## Acceptance tests

```bash
python -m unittest tests.test_anc_shared_latent -v
```

Tests check output shape, reviewed-evidence gating, single-pair rejection, and
backpropagation into both the text projection and graph byte encoder.

## Next experiment

Use the existing M19/M2 rights-gated admission pipeline to construct paired
text-span / SymbolGraph examples. Split by source family and group before
training. Compare:

1. LM-only causal loss;
2. LM plus fixed graph encoder;
3. LM plus trainable shared bridge;
4. shuffled graph-text pair control.

Report held-out language NLL, structure retrieval Recall@1/5, calibration,
training FLOPs, inference latency, and parameter counts. Keep the locked test
split unopened until the experiment and selection rule are frozen.


## Joint optimization primitives

`prototype/anc_shared_latent_training.py` adds an executable optimization step
and held-out retrieval evaluator:

- `joint_training_step` combines causal next-byte loss and symmetric graph-text
  contrastive alignment, checks paired batch cardinality, verifies that the
  optimizer owns every trainable language and bridge parameter, clips gradients,
  and reports both loss terms and gradient norm.
- `evaluate_structure_retrieval` reports paired Recall@1 and Recall@5 and
  restores train/eval modes even if evaluation raises.
- Tests verify both model paths actually update, optimizer omissions fail fast,
  paired-batch mismatches are rejected, and retrieval metrics remain bounded.

These are training primitives, not yet a complete M19/M2 corpus-to-paired-graph
loader. No real Gold joint-training run is claimed. A future data adapter must
preserve exact text-span provenance, graph evidence lineage, source-family
disjointness, and locked validation/test hashes before calling this API.

## Research context and design constraints (2026-12-20)

Recent work changes the next experiment design:

- UMA trains one policy to maintain structured external memory and answer questions jointly, rather than treating memory as passive retrieval: https://aclanthology.org/2026.emnlp-main.1299/ . ANC should therefore measure whether graph-latent updates improve later task outcomes, not merely whether embeddings align.
- LatentMem uses role-conditioned latent memories and task-level learning signals: https://arxiv.org/abs/2602.03036 . ANC's graph bridge currently shares one graph representation; role-conditioned memory is a useful ablation, not an established ANC advantage.
- ActiveMem organizes experiences as dependency-aware execution trees and learns expansion/retrieval/pruning: https://arxiv.org/abs/2609.33244 . This motivates a later comparison between flat ZPCM retrieval and dependency-aware episode graphs.
- AgentCL separates dependent, conventional, and independent task streams to distinguish real transfer from incidental retrieval: https://arxiv.org/abs/2606.02461 . ANC evaluation should adopt the same separation and report negative transfer, not only average recall.
- SimpleMem studies semantic compression and intent-aware retrieval efficiency: https://proceedings.mlr.press/v306/liu26dx.html . ANC should report memory bytes/tokens and retrieval latency alongside task quality.

These works establish relevant prior art. The proposed ANC research hypothesis is the specific integration of evidence-lineage-constrained graph latents, implicit multiscale state, and outcome-trained memory policy. That combination is not claimed as novel until a prior-art comparison and controlled experiments establish it.

## Required experiment controls

For every paired-latent experiment, publish the source-family split manifest and hashes, keep the locked test set unopened during model selection, and include: (a) LM-only, (b) frozen graph encoder, (c) trainable shared bridge, (d) shuffled text-graph pairs, (e) role-permuted graphs, and (f) source-family-held-out transfer. Report causal NLL, Recall@1/5, calibration, negative-transfer rate, parameter count, optimizer steps, estimated FLOPs, wall-clock latency, and memory footprint. A gain in contrastive retrieval alone does not establish improved language reasoning.

## Latent specialist workspace

A separate `prototype/anc_latent_workspace.py` primitive now implements iterative continuous-state collaboration across specialist representations. Specialist states attend into a shared multi-slot workspace, then receive a recurrently gated workspace summary. The interface supports per-example specialist masks, rejects empty active sets and non-finite inputs, and is permutation-equivariant with respect to specialist ordering.

This direction is informed by Latent Collaboration in Multi-Agent Systems (LatentMAS, ICML 2026): https://proceedings.mlr.press/v306/zou26k.html . The ANC implementation is a compact trainable workspace primitive, not a reproduction of LatentMAS and not evidence that independently trained agents exist. Its value must be measured against text-mediated exchange, simple mean pooling, and single-specialist baselines under equal compute.

New tests cover gradient flow, specialist permutation equivariance, masked-agent isolation, input validation, and constructor contracts. CI now executes this test module on both branch pushes and matching pull requests.

## Role-conditioned latent memory policy

`prototype/anc_role_memory.py` adds a trainable memory primitive inspired by the role-aware latent-memory direction in LatentMem and task-feedback memory learning in UMA:

- role embeddings condition query projection, retrieval, and writes;
- retrieval uses a masked attention distribution over a bounded latent memory bank;
- a learned write gate blends a GRU-updated candidate into the selected writable slot;
- a learned halting head emits a task-conditioned stop probability;
- tests cover role sensitivity, gradient flow, masked-slot isolation, bounded halting, and invalid inputs.

This is a differentiable policy primitive only. It has not been trained with task-level reward or future-task outcomes. The next required loop must train write/retrieval/halting decisions against delayed task success and compare against role-agnostic retrieval, no-write memory, and random-write controls. Report retention, adaptation, transfer, negative transfer, memory bytes, and inference cost.

Relevant prior art:
- LatentMem, EMNLP 2026: https://aclanthology.org/2026.emnlp-main.457/
- UMA, EMNLP 2026: https://aclanthology.org/2026.emnlp-main.1299/
- LatCom, cross-agent latent compression: https://arxiv.org/abs/2609.37017

## Delayed-outcome memory policy learning

`prototype/anc_memory_feedback.py` adds:
- Bernoulli sampling for memory-write and halt/continue actions;
- per-example memory commit/rollback based on the sampled write action;
- a REINFORCE objective using externally measured episode rewards and a detached baseline;
- entropy regularization and a complete optimizer update helper with gradient clipping.

The task reward is an input from an evaluator, not a synthetic reward invented by the module. Unit tests verify the gradient direction for positive/negative action advantages, deterministic sampling, per-example commit isolation, and an actual optimizer parameter update.

This is a trainable policy-gradient component, not evidence of continual-learning gains. A proper experiment must run controlled task streams with delayed rewards and compare learned write/stop actions against role-agnostic, fixed-write, no-write, and random-write baselines. Required measures include forward transfer, backward transfer, retention, forgetting, negative transfer, memory footprint, and inference cost.
