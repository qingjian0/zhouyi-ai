"""Synthetic delayed-outcome benchmark for ANC memory-write policies.

Environment-level controller benchmark only; it is not a language-model or AGI
capability claim. Rewards arise from held-out future task utility: remembering
a role/key helps when that pair recurs; writes consume bounded memory and cost.
"""
from __future__ import annotations
import argparse, json, math, random
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class StreamConfig:
    role_probabilities: tuple[float, ...] = (0.55, 0.30, 0.15)
    hot_key_probabilities: tuple[float, ...] = (0.82, 0.42, 0.12)
    keys_per_role: int = 8
    memory_slots: int = 12
    write_cost: float = 0.025
    steps: int = 1200

def generate_stream(config: StreamConfig, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    stream = []
    for _ in range(config.steps):
        role = rng.choices(range(len(config.role_probabilities)), weights=config.role_probabilities, k=1)[0]
        key = 0 if rng.random() < config.hot_key_probabilities[role] else rng.randrange(1, config.keys_per_role)
        stream.append((role, key))
    return stream

def run_policy(stream, config, policy, probabilities=None, seed=0):
    rng = random.Random(seed)
    memory = deque(maxlen=config.memory_slots)
    hits = writes = reward = 0.0
    role_steps = [0] * len(config.role_probabilities)
    role_writes = [0] * len(config.role_probabilities)
    for role, key in stream:
        role_steps[role] += 1
        item = (role, key)
        hit = item in memory
        hits += int(hit)
        if policy == "always": write = True
        elif policy == "never": write = False
        elif policy == "random": write = rng.random() < 0.5
        elif policy in ("learned_global", "learned_role"):
            if probabilities is None: raise ValueError("learned policy requires probabilities")
            p = probabilities[0] if policy == "learned_global" else probabilities[role]
            write = rng.random() < p
        else: raise ValueError(f"unknown policy: {policy}")
        writes += int(write)
        role_writes[role] += int(write)
        reward += float(hit) - config.write_cost * int(write)
        if write:
            if item in memory: memory.remove(item)
            memory.append(item)
    total = max(1, len(stream))
    return {
        "utility_per_step": reward / total, "hit_rate": hits / total,
        "write_rate": writes / total, "memory_occupancy": len(memory) / config.memory_slots,
        "role_write_rates": [role_writes[i] / max(1, role_steps[i]) for i in range(len(role_steps))],
    }

def train_role_policy(config, *, seed, episodes=160, learning_rate=0.12, role_conditioned=True):
    """REINFORCE write controller trained from delayed episode utility."""
    if episodes < 2 or learning_rate <= 0: raise ValueError("episodes must be >= 2 and learning_rate must be positive")
    rng = random.Random(seed)
    n = len(config.role_probabilities) if role_conditioned else 1
    logits, baseline = [0.0] * n, 0.0
    for episode in range(episodes):
        stream = generate_stream(config, seed + 1009 * (episode + 1))
        memory = deque(maxlen=config.memory_slots)
        trajectory, total_reward = [], 0.0
        for role, key in stream:
            idx = role if role_conditioned else 0
            p = 1.0 / (1.0 + math.exp(-logits[idx]))
            action = int(rng.random() < p)
            hit = int((role, key) in memory)
            total_reward += hit - config.write_cost * action
            trajectory.append((idx, action, p))
            if action:
                item = (role, key)
                if item in memory: memory.remove(item)
                memory.append(item)
        episode_return = total_reward / max(1, len(stream))
        advantage = episode_return - baseline
        baseline = 0.9 * baseline + 0.1 * episode_return
        gradients, counts = [0.0] * n, [0] * n
        for idx, action, p in trajectory:
            gradients[idx] += advantage * (action - p)
            counts[idx] += 1
        for idx in range(n):
            if counts[idx]: logits[idx] = max(-6.0, min(6.0, logits[idx] + learning_rate * gradients[idx] / counts[idx]))
    return [1.0 / (1.0 + math.exp(-v)) for v in logits]

def benchmark(seed=777, episodes=160):
    config = StreamConfig()
    test_stream = generate_stream(config, seed + 9_999_991)
    global_p = train_role_policy(config, seed=seed, episodes=episodes, role_conditioned=False)
    role_p = train_role_policy(config, seed=seed, episodes=episodes, role_conditioned=True)
    results = {name: run_policy(test_stream, config, name, seed=seed+i) for i, name in enumerate(("always", "never", "random"))}
    results["learned_global"] = run_policy(test_stream, config, "learned_global", global_p, seed=seed+3)
    results["learned_role"] = run_policy(test_stream, config, "learned_role", role_p, seed=seed+4)
    return {
        "benchmark": "anc_delayed_memory_write_v1", "seed": seed, "episodes": episodes,
        "train_test_seeds_disjoint": True,
        "config": {"steps": config.steps, "roles": len(config.role_probabilities), "memory_slots": config.memory_slots, "write_cost": config.write_cost},
        "learned_probabilities": {"global": global_p, "role_conditioned": role_p},
        "results": results,
        "role_conditioning_utility_delta": results["learned_role"]["utility_per_step"] - results["learned_global"]["utility_per_step"],
        "scope_note": "Synthetic controller benchmark only; not LM training, language capability, or AGI evidence.",
    }

def benchmark_sweep(start_seed=777, seeds=5, episodes=160):
    """Aggregate independent train/test seed pairs; report dispersion and wins."""
    if seeds < 2:
        raise ValueError("seeds must be >= 2")
    runs = [benchmark(start_seed + 101 * i, episodes) for i in range(seeds)]
    names = tuple(runs[0]["results"])
    metrics = ("utility_per_step", "hit_rate", "write_rate", "memory_occupancy")
    aggregate = {}
    for name in names:
        aggregate[name] = {}
        for metric in metrics:
            values = [run["results"][name][metric] for run in runs]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            aggregate[name][metric] = {
                "mean": mean, "sample_std": math.sqrt(variance),
                "standard_error": math.sqrt(variance / len(values)),
            }
    deltas = [run["role_conditioning_utility_delta"] for run in runs]
    wins = sum(delta > 0 for delta in deltas)
    return {
        "benchmark": "anc_delayed_memory_write_v1_multiseed",
        "start_seed": start_seed, "seeds": seeds, "episodes_per_seed": episodes,
        "train_test_seeds_disjoint": all(run["train_test_seeds_disjoint"] for run in runs),
        "aggregate": aggregate,
        "role_conditioned_minus_global_utility": {
            "mean": sum(deltas) / len(deltas),
            "positive_seed_fraction": wins / len(deltas),
            "paired_deltas": deltas,
        },
        "scope_note": runs[0]["scope_note"],
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=160)
    args = parser.parse_args()
    print(json.dumps(benchmark_sweep(args.seed, args.seeds, args.episodes), sort_keys=True))

if __name__ == "__main__": main()
