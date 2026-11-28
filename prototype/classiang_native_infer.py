"""Command-line inference for the native Classiang relational-composition model.

This is a candidate-compatibility inference interface. Explicit relation order is
an inference hypothesis, not a claim of historically adjudicated truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

from prototype.classiang_native_learning import graph_from_json
from prototype.classiang_native_operator_model import (
    NativeCompositionQuery,
    NativeRelationalCompositionModel,
)


def infer(
    *, graph_path: str | Path, checkpoint_path: str | Path,
    relation_ids: Sequence[str], context: Sequence[str] = (),
) -> dict:
    if len(relation_ids) < 2:
        raise ValueError("at least two --relation-id values are required for composition")
    graph = graph_from_json(graph_path)
    model = NativeRelationalCompositionModel.load(checkpoint_path)
    result = model.predict_query(
        graph, NativeCompositionQuery(tuple(relation_ids), tuple(context)),
    )
    result["checkpoint_sha256"] = hashlib.sha256(
        Path(checkpoint_path).read_bytes()
    ).hexdigest()
    result["graph_sha256"] = hashlib.sha256(
        Path(graph_path).read_bytes()
    ).hexdigest()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--relation-id", action="append", required=True,
        help="Ordered relation ID; provide at least two and repeat once per hop to preserve composition order",
    )
    parser.add_argument(
        "--context", action="append", default=[],
        help="Context feature; repeat for multiple explicit context values",
    )
    args = parser.parse_args(argv)
    result = infer(
        graph_path=args.graph, checkpoint_path=args.checkpoint,
        relation_ids=args.relation_id, context=args.context,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
