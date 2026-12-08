#!/usr/bin/env python3
"""Audit train/dev text leakage with deterministic exact and character-shingle checks.

This is a screening tool, not a semantic duplicate detector. A zero-candidate
result does not prove that paraphrases or semantically equivalent passages are
absent; it only reports the checks and thresholds used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def char_ngrams(value: str, size: int) -> set[str]:
    return {value[index:index + size] for index in range(len(value) - size + 1)}


def audit(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    *,
    ngram_size: int = 5,
    jaccard_threshold: float = 0.15,
    min_chars: int = 100,
) -> dict[str, Any]:
    if ngram_size < 1 or min_chars < 1:
        raise ValueError("ngram_size and min_chars must be positive")
    if not 0.0 <= jaccard_threshold <= 1.0:
        raise ValueError("jaccard_threshold must be in [0, 1]")

    train_texts = [normalize_text(str(row.get("text", ""))) for row in train_rows]
    dev_texts = [normalize_text(str(row.get("text", ""))) for row in dev_rows]

    train_hashes: dict[str, list[int]] = defaultdict(list)
    train_span_hashes: dict[str, list[int]] = defaultdict(list)
    train_ngrams = []
    for index, (row, text) in enumerate(zip(train_rows, train_texts)):
        train_hashes[hashlib.sha256(text.encode("utf-8")).hexdigest()].append(index)
        span_hash = row.get("source_span_sha256")
        if isinstance(span_hash, str) and span_hash:
            train_span_hashes[span_hash].append(index)
        train_ngrams.append(char_ngrams(text, ngram_size) if len(text) >= min_chars else set())

    exact_text_matches = []
    exact_span_hash_matches = []
    containment_matches = []
    near_duplicate_candidates = []

    for dev_index, (row, text) in enumerate(zip(dev_rows, dev_texts)):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for train_index in train_hashes.get(digest, []):
            exact_text_matches.append({"dev_index": dev_index, "train_index": train_index})

        span_hash = row.get("source_span_sha256")
        if isinstance(span_hash, str) and span_hash:
            for train_index in train_span_hashes.get(span_hash, []):
                exact_span_hash_matches.append({"dev_index": dev_index, "train_index": train_index})

        if len(text) < min_chars:
            continue
        dev_grams = char_ngrams(text, ngram_size)
        for train_index, train_text in enumerate(train_texts):
            if len(train_text) < min_chars:
                continue
            if text in train_text or train_text in text:
                containment_matches.append({
                    "dev_index": dev_index,
                    "train_index": train_index,
                    "dev_chars": len(text),
                    "train_chars": len(train_text),
                })
            train_gram_set = train_ngrams[train_index]
            union = len(dev_grams | train_gram_set)
            score = len(dev_grams & train_gram_set) / union if union else 0.0
            if score >= jaccard_threshold:
                near_duplicate_candidates.append({
                    "dev_index": dev_index,
                    "train_index": train_index,
                    "char_ngram_jaccard": score,
                })

    return {
        "train_records": len(train_rows),
        "dev_records": len(dev_rows),
        "train_source_families": sorted({str(row.get("source_family_id", "")) for row in train_rows}),
        "dev_source_families": sorted({str(row.get("source_family_id", "")) for row in dev_rows}),
        "source_family_overlap": sorted(
            {str(row.get("source_family_id", "")) for row in train_rows}
            & {str(row.get("source_family_id", "")) for row in dev_rows}
        ),
        "exact_normalized_text_matches": exact_text_matches,
        "exact_source_span_hash_matches": exact_span_hash_matches,
        "cross_split_containment_matches": containment_matches,
        "char_ngram_near_duplicate_candidates": near_duplicate_candidates,
        "near_duplicate_method": {
            "normalization": "Unicode NFKC followed by removal of all whitespace",
            "ngram_size": ngram_size,
            "jaccard_threshold": jaccard_threshold,
            "minimum_normalized_chars": min_chars,
            "warning": "Heuristic screening only; it does not detect paraphrases or semantic equivalence.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--ngram-size", type=int, default=5)
    parser.add_argument("--jaccard-threshold", type=float, default=0.15)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = audit(
        load_jsonl(args.train),
        load_jsonl(args.dev),
        ngram_size=args.ngram_size,
        jaccard_threshold=args.jaccard_threshold,
        min_chars=args.min_chars,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
