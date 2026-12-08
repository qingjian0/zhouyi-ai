"""Domain-stratified metrics for diagnosing causal generation collapse.

These metrics separate learned next-token diversity from decoding diversity.
They are descriptive diagnostics, not a standalone measure of language quality.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import unicodedata
from typing import Iterable, Mapping, Sequence


def _normalise_distribution(values: Sequence[float]) -> list[float]:
    probabilities = [float(value) for value in values]
    if not probabilities or any(not math.isfinite(x) or x < 0 for x in probabilities):
        raise ValueError("probabilities must be a non-empty finite non-negative sequence")
    total = sum(probabilities)
    if total <= 0:
        raise ValueError("probability mass must be positive")
    return [value / total for value in probabilities]


def _entropy(probabilities: Sequence[float]) -> float:
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def _js_divergence(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("distribution widths must match")
    midpoint = [(a + b) / 2.0 for a, b in zip(left, right)]
    return 0.5 * sum(
        p * math.log(p / m) for p, m in zip(left, midpoint) if p > 0
    ) + 0.5 * sum(
        q * math.log(q / m) for q, m in zip(right, midpoint) if q > 0
    )


def distribution_metrics(distributions: Sequence[Sequence[float]]) -> dict:
    """Summarise next-token distributions before any decoding policy is applied."""
    if not distributions:
        return {
            "prompt_count": 0, "distinct_top1_count": 0,
            "mean_normalized_entropy": 0.0, "mean_pairwise_jsd_nats": 0.0,
            "mean_target_nll_nats": None, "target_top1_accuracy": None,
        }
    normalized = [_normalise_distribution(row) for row in distributions]
    width = len(normalized[0])
    if any(len(row) != width for row in normalized):
        raise ValueError("all distributions must have the same vocabulary width")
    entropies = [_entropy(row) / math.log(width) if width > 1 else 0.0 for row in normalized]
    top1 = [max(range(width), key=row.__getitem__) for row in normalized]
    jsd = [
        _js_divergence(normalized[i], normalized[j])
        for i in range(len(normalized)) for j in range(i + 1, len(normalized))
    ]
    return {
        "prompt_count": len(normalized),
        "distinct_top1_count": len(set(top1)),
        "mean_normalized_entropy": sum(entropies) / len(entropies),
        "mean_pairwise_jsd_nats": sum(jsd) / len(jsd) if jsd else 0.0,
        "top1_ids": top1,
    }


def continuation_metrics(
    token_sequences: Sequence[Sequence[int]],
    texts: Sequence[str],
    *,
    unk_token_id: int | None = None,
    eos_token_id: int | None = None,
    ngram_sizes: Sequence[int] = (2, 3, 4),
) -> dict:
    """Measure repetition and surface degeneracy independently of next-token entropy."""
    if len(token_sequences) != len(texts):
        raise ValueError("token_sequences and texts must have equal lengths")
    if any(size < 1 for size in ngram_sizes):
        raise ValueError("ngram sizes must be positive")
    if not token_sequences:
        return {
            "generation_count": 0, "distinct_suffix_count": 0,
            "ngram_repeat_excess_rate": {str(n): 0.0 for n in ngram_sizes},
            "longest_repeated_span_tokens": 0, "unique_token_ratio": 0.0,
            "unique_character_ratio": 0.0, "whitespace_ratio": 0.0,
            "punctuation_ratio": 0.0, "unk_token_rate": 0.0,
            "eos_generation_rate": 0.0,
        }
    all_tokens = [int(token) for seq in token_sequences for token in seq]
    text_all = "".join(texts)
    repeats = {}
    for size in ngram_sizes:
        total = 0
        excess = 0
        for sequence in token_sequences:
            grams = [
                tuple(int(token) for token in sequence[i:i + size])
                for i in range(max(0, len(sequence) - size + 1))
            ]
            counts = Counter(grams)
            total += len(grams)
            excess += sum(count - 1 for count in counts.values() if count > 1)
        repeats[str(size)] = excess / total if total else 0.0

    longest = 0
    for sequence in token_sequences:
        tokens = [int(token) for token in sequence]
        for size in range(1, len(tokens) // 2 + 1):
            seen = set()
            for start in range(0, len(tokens) - size + 1):
                gram = tuple(tokens[start:start + size])
                if gram in seen:
                    longest = max(longest, size)
                seen.add(gram)

    chars = list(text_all)
    punctuation = sum(unicodedata.category(ch).startswith("P") for ch in chars)
    whitespace = sum(ch.isspace() for ch in chars)
    total_chars = len(chars)
    return {
        "generation_count": len(token_sequences),
        "distinct_suffix_count": len({tuple(map(int, seq)) for seq in token_sequences}),
        "ngram_repeat_excess_rate": repeats,
        "longest_repeated_span_tokens": longest,
        "unique_token_ratio": len(set(all_tokens)) / len(all_tokens) if all_tokens else 0.0,
        "unique_character_ratio": len(set(chars)) / total_chars if total_chars else 0.0,
        "whitespace_ratio": whitespace / total_chars if total_chars else 0.0,
        "punctuation_ratio": punctuation / total_chars if total_chars else 0.0,
        "unk_token_rate": (
            sum(token == unk_token_id for token in all_tokens) / len(all_tokens)
            if all_tokens and unk_token_id is not None else 0.0
        ),
        "eos_generation_rate": (
            sum(eos_token_id in seq for seq in token_sequences) / len(token_sequences)
            if eos_token_id is not None else 0.0
        ),
    }


def stratified_generation_report(
    rows: Sequence[Mapping],
    *,
    unk_token_id: int | None = None,
    eos_token_id: int | None = None,
) -> dict:
    """Aggregate prompt distributions and generated suffixes independently per stratum.

    Each row requires: stratum, probabilities, generated_token_ids, generated_text.
    Optional target_id supports next-token NLL and top-1 accuracy.
    """
    groups = defaultdict(list)
    for row in rows:
        required = ("stratum", "probabilities", "generated_token_ids", "generated_text")
        if any(key not in row for key in required):
            raise ValueError(f"each row must include {required}")
        groups[str(row["stratum"])].append(row)
    report = {}
    for stratum, items in sorted(groups.items()):
        distributions = [_normalise_distribution(item["probabilities"]) for item in items]
        distribution = distribution_metrics(distributions)
        targets = [item.get("target_id") for item in items]
        valid = [(p, int(t)) for p, t in zip(distributions, targets) if t is not None]
        if valid:
            if any(target < 0 or target >= len(prob) for prob, target in valid):
                raise ValueError("target_id outside distribution vocabulary")
            predicted = [max(range(len(prob)), key=prob.__getitem__) for prob, _ in valid]
            confidences = [prob[index] for (prob, _), index in zip(valid, predicted)]
            accuracies = [float(index == target) for index, (_, target) in zip(predicted, valid)]
            bin_count = 10
            bins = [[] for _ in range(bin_count)]
            for confidence, accuracy in zip(confidences, accuracies):
                bins[min(bin_count - 1, int(confidence * bin_count))].append((confidence, accuracy))
            ece = sum(
                len(bucket) / len(valid) * abs(
                    sum(item[0] for item in bucket) / len(bucket)
                    - sum(item[1] for item in bucket) / len(bucket)
                )
                for bucket in bins if bucket
            )
            predicted_counts = Counter(predicted)
            target_counts = Counter(target for _, target in valid)
            def normalized_count_entropy(counts):
                if len(valid) <= 1 or len(distribution.get("top1_ids", [])) <= 1:
                    width = len(valid[0][0])
                else:
                    width = len(valid[0][0])
                probabilities = [count / len(valid) for count in counts.values()]
                return _entropy(probabilities) / math.log(width) if width > 1 else 0.0
            distribution["mean_target_nll_nats"] = sum(
                -math.log(max(prob[target], 1e-30)) for prob, target in valid
            ) / len(valid)
            distribution["target_top1_accuracy"] = sum(accuracies) / len(valid)
            distribution["mean_top1_confidence"] = sum(confidences) / len(valid)
            distribution["top1_calibration_ece_10bin"] = ece
            distribution["multiclass_brier_score"] = sum(
                sum((prob[index] - float(index == target)) ** 2 for index in range(len(prob)))
                for prob, target in valid
            ) / len(valid)
            distribution["predicted_top1_class_histogram"] = {
                str(key): value for key, value in sorted(predicted_counts.items())
            }
            distribution["target_class_histogram"] = {
                str(key): value for key, value in sorted(target_counts.items())
            }
            distribution["predicted_top1_class_entropy_normalized"] = normalized_count_entropy(predicted_counts)
            distribution["target_class_entropy_normalized"] = normalized_count_entropy(target_counts)
            distribution["target_count"] = len(valid)
        else:
            distribution["mean_target_nll_nats"] = None
            distribution["target_top1_accuracy"] = None
            distribution["mean_top1_confidence"] = None
            distribution["top1_calibration_ece_10bin"] = None
            distribution["multiclass_brier_score"] = None
            distribution["predicted_top1_class_histogram"] = {}
            distribution["target_class_histogram"] = {}
            distribution["predicted_top1_class_entropy_normalized"] = None
            distribution["target_class_entropy_normalized"] = None
            distribution["target_count"] = 0
        continuations = continuation_metrics(
            [item["generated_token_ids"] for item in items],
            [str(item["generated_text"]) for item in items],
            unk_token_id=unk_token_id, eos_token_id=eos_token_id,
        )
        report[stratum] = {
            "distribution": distribution,
            "continuations": continuations,
            "prompt_ids": [str(item.get("prompt_id", index)) for index, item in enumerate(items)],
            "source_families": sorted({str(item.get("source_family_id", "unknown")) for item in items}),
        }
    return {"strata": report, "stratum_count": len(report), "prompt_count": len(rows)}
