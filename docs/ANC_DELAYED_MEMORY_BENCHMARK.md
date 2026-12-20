# ANC delayed-outcome memory controller benchmark

This experiment closes the first environment loop for the role-conditioned
memory policy. It is a synthetic controller benchmark, not an LM capability
or AGI claim.

## Environment and reward

A stream contains role/key tasks with different recurrence profiles. A bounded
FIFO memory stores role/key pairs. A hit yields +1 downstream utility; a write
costs 0.025. A write earns value only through later task hits, while occupying
a slot can evict a useful item. Training and test streams use disjoint seeds.

## Controls

- always-write, never-write, and random-write;
- learned role-agnostic Bernoulli write policy;
- learned role-conditioned Bernoulli write policy.

Learned controllers use REINFORCE with an episode-return baseline. The held-out
test stream is never used for policy updates. Metrics include utility per task,
hit rate, write rate, memory occupancy, and role-specific write rates.

## Interpretation boundary

This isolates role-conditioned write decisions in a small synthetic memory
controller. It does not train the neural ANCRoleMemoryPolicy, use reviewed Gold
language/graph pairs, or establish natural-language transfer or AGI. The next
gate is a held-out compositional task environment with measured outcomes,
followed by ablations and then a rights-audited paired-corpus experiment.

Run commands:

    python -m prototype.anc_delayed_memory_benchmark --seed 777 --episodes 160
    python -m unittest tests.test_anc_delayed_memory_benchmark -v
