"""Trainable polynomial-feature baseline for mixed Boolean relations.

This baseline fits one multi-output logistic model per teacher family using
Boolean monomial features. It is trainable, but it is not a deep neural model,
an explicit operator classifier, or a zero-shot family-transfer experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from prototype.cpg_ei_generic_learner import (
    RelationalTransitionModel, TransitionExample, evaluate,
)
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


def run_trainable_baseline(
    corpus: dict, *, epochs: int = 120, learning_rate: float = 0.1,
    l2: float = 1e-4,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    manifest = corpus["manifest"]
    input_dim = manifest["input_dim"]
    output_dim = manifest["output_dim"]
    rows_by_family: dict[str, list[dict]] = defaultdict(list)
    for row in corpus["rows"]:
        rows_by_family[row["family_id"]].append(row)

    family_results = []
    model_bundle_items = []
    for family_id in sorted(rows_by_family):
        rows = rows_by_family[family_id]
        split_rows = {
            split: [row for row in rows if row["state_split"] == split]
            for split in ("train", "development", "locked")
        }
        examples = {
            split: [
                TransitionExample(tuple(row["state"]), tuple(row["target"]))
                for row in selected
            ]
            for split, selected in split_rows.items()
        }
        model = RelationalTransitionModel.create(
            input_dim=input_dim, output_dim=output_dim,
            min_arity=1, max_arity=input_dim,
        )
        losses = model.train(
            examples["train"], epochs=epochs,
            learning_rate=learning_rate, l2=l2,
        )
        model_bundle_items.append({
            "family_id": family_id,
            "family_split": rows[0]["family_split"],
            "teacher_digest": rows[0]["teacher_digest"],
            "supports": [list(support) for support in model.supports],
            "weights": [[float(value) for value in head] for head in model.weights],
        })
        family_results.append({
            "family_id": family_id,
            "family_split": rows[0]["family_split"],
            "train_examples": len(examples["train"]),
            "training": evaluate(model, examples["train"]),
            "development": evaluate(model, examples["development"]),
            "locked": evaluate(model, examples["locked"]),
            "initial_train_loss": losses[0],
            "final_train_loss": losses[-1],
            "loss_decreased": losses[-1] < losses[0],
        })

    def summarize(split: str) -> dict[str, float]:
        selected = [item[split] for item in family_results]
        if not selected:
            return {"families": 0}
        return {
            "families": len(selected),
            "mean_bit_accuracy": sum(x["bit_accuracy"] for x in selected) / len(selected),
            "mean_exact_state_accuracy": sum(
                x["exact_state_accuracy"] for x in selected
            ) / len(selected),
        }

    report = {
        "benchmark_id": "zhouyi-cpg-ei-trainable-polynomial-baseline-v1",
        "dataset_id": manifest["dataset_id"],
        "corpus_sha256": manifest["corpus_sha256"],
        "model": {
            "type": "multi-output logistic regression over complete Boolean monomial basis",
            "input_dim": input_dim,
            "output_dim": output_dim,
            "min_arity": 1,
            "max_arity": input_dim,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2": l2,
            "initialization": "all-zero weights",
        },
        "evaluation_protocol": (
            "Independent per-family supervised fitting. Train states update model "
            "weights; development and locked states are evaluation-only. This is "
            "not cross-family meta-learning or zero-shot transfer."
        ),
        "development_summary": summarize("development"),
        "locked_summary": summarize("locked"),
        "all_families_loss_decreased": all(
            item["loss_decreased"] for item in family_results
        ),
        "family_results": family_results,
        "claim_boundary": (
            "A trainable linear classifier over a fixed exhaustive Boolean "
            "monomial basis. It does not learn the feature basis, explicitly "
            "classify operator semantics, establish open-world relation discovery, "
            "or demonstrate natural-language reasoning."
        ),
    }
    if checkpoint_path is not None:
        checkpoint = Path(checkpoint_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "format": "zhouyi-ai.cpg-ei-mixed-operator-model-bundle",
            "schema_version": 1,
            "dataset_id": manifest["dataset_id"],
            "corpus_sha256": manifest["corpus_sha256"],
            "seed": manifest["seed"],
            "model": report["model"],
            "trained_family_count": len(model_bundle_items),
            "models": model_bundle_items,
            "training_data_profile": "deterministic_synthetic_boolean_relation_teachers",
            "claim_boundary": (
                "A bundle of independently supervised per-family relational transition models. "
                "It is a research prototype trained on synthetic Boolean relation tasks only; "
                "it is not trained on classical texts, is not a language model, and does not "
                "demonstrate cross-family zero-shot transfer or natural-language reasoning."
            ),
        }
        canonical = json.dumps(
            bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        bundle_digest = hashlib.sha256(canonical).hexdigest()
        bundle["bundle_sha256"] = bundle_digest
        checkpoint.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report["checkpoint"] = {
            "path": str(checkpoint),
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "bundle_sha256": bundle_digest,
            "trained_family_count": len(model_bundle_items),
        }
    return report


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load and digest-verify a serialized synthetic CPG-EI model bundle."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != "zhouyi-ai.cpg-ei-mixed-operator-model-bundle":
        raise ValueError("unsupported CPG-EI model bundle")
    if payload.get("schema_version") != 1 or not isinstance(payload.get("models"), list):
        raise ValueError("invalid CPG-EI model bundle schema")
    claimed = payload.get("bundle_sha256")
    body = dict(payload)
    body.pop("bundle_sha256", None)
    canonical = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    if not isinstance(claimed, str) or hashlib.sha256(canonical).hexdigest() != claimed:
        raise ValueError("CPG-EI model bundle digest mismatch")
    return payload


def load_model_from_bundle(path: str | Path, family_id: str) -> RelationalTransitionModel:
    """Restore one family model for local CPU inference."""
    bundle = load_model_bundle(path)
    matches = [row for row in bundle["models"] if row.get("family_id") == family_id]
    if len(matches) != 1:
        raise ValueError("family_id must identify exactly one model in the bundle")
    item = matches[0]
    model_cfg = bundle["model"]
    input_dim = model_cfg["input_dim"]
    output_dim = model_cfg["output_dim"]
    supports = tuple(tuple(index for index in support) for support in item["supports"])
    weights = item["weights"]
    if (len(weights) != output_dim or any(len(head) != len(supports) + 1 for head in weights)
            or any(not isinstance(value, (int, float)) for head in weights for value in head)):
        raise ValueError("serialized model weights do not match the declared dimensions")
    return RelationalTransitionModel(
        input_dim=input_dim, output_dim=output_dim,
        supports=supports, weights=[[float(value) for value in head] for head in weights],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=8)
    parser.add_argument("--input-dim", type=int, default=8)
    parser.add_argument("--output-dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="write the trained model bundle")
    args = parser.parse_args()
    corpus = generate_mixed_corpus(
        family_count=args.families, input_dim=args.input_dim,
        output_dim=args.output_dim, seed=args.seed,
    )
    report = run_trainable_baseline(
        corpus, epochs=args.epochs,
        learning_rate=args.learning_rate, l2=args.l2,
        checkpoint_path=args.checkpoint,
    )
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded + "\n", encoding="utf-8")
    print(json.dumps({
        key: value for key, value in report.items()
        if key != "family_results"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
