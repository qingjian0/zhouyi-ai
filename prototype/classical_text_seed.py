"""Build a fast, provenance-preserving source-text seed from pinned candidates.

This is deliberately a source-text package, not adjudicated semantic Gold.
The generated split files retain exact text hashes and byte ranges into M1
work documents. Formal Classiang training still requires the existing
schema-v3 source-rights receipts and semantic Gold admission path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXCLUDED_WORKS = {
    "zhouyi_jing": "mixed base-text/commentary records and unresolved record-boundary defects",
    "zhouyi_shiyi": "derived from the mixed Zhouyi source; requires layer and witness review",
    "guliangzhuan": "upstream README traces source transcription to Wikisource; CC BY-SA lineage is excluded from this CC0-only seed",
}

FAMILY_OVERRIDES = {
    "daxue": "liji_daxue_textual_family",
    "liji": "liji_daxue_textual_family",
    "zuozhuan": "chunqiu_sanzhuan_textual_family",
    "gongyangzhuan": "chunqiu_sanzhuan_textual_family",
    "guliangzhuan": "chunqiu_sanzhuan_textual_family",
}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _family_for(work_id: str) -> str:
    return FAMILY_OVERRIDES.get(work_id, f"work:{work_id}")


def _split_families(family_ids: list[str]) -> dict[str, str]:
    ordered = sorted(
        set(family_ids),
        key=lambda item: hashlib.sha256(("zhouyi-ai-source-family-v1:" + item).encode("utf-8")).hexdigest(),
    )
    if len(ordered) < 3:
        raise ValueError("at least three independent source families are required for train/dev/locked_test")
    test_count = max(1, round(len(ordered) * 0.10))
    dev_count = max(1, round(len(ordered) * 0.10))
    train_count = len(ordered) - test_count - dev_count
    if train_count < 1:
        raise ValueError("not enough source families for three disjoint splits")
    assigned = {}
    for family in ordered[:train_count]:
        assigned[family] = "train"
    for family in ordered[train_count:train_count + dev_count]:
        assigned[family] = "dev"
    for family in ordered[train_count + dev_count:]:
        assigned[family] = "locked_test"
    return assigned


def build_source_text_seed(candidate_dir: Path, output_dir: Path) -> dict:
    candidate_path = candidate_dir / "candidate_manifest.json"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"candidate manifest not found: {candidate_path}")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    works = candidate.get("works")
    if not isinstance(works, list) or not works:
        raise ValueError("candidate manifest must contain a non-empty works list")

    exclusions = dict(EXCLUDED_WORKS)
    exclusions["non_gujilab_or_non_cc0_source_family"] = "kept in the candidate/M1 pack; this seed is limited to Gujilab CC0-declared records"
    exclusions["shuowen_placeholder_record"] = "record contains unresolved □ glyph placeholder"
    included = []
    used_works = set()
    families = []
    source_notes = {}
    seen_record_ids = set()

    for work in works:
        work_id = work.get("work_id")
        if work_id in EXCLUDED_WORKS:
            continue
        if work.get("source_family") != "gujilab":
            continue
        license_note = str(work.get("upstream_license_declaration", ""))
        if "CC0-1.0" not in license_note:
            continue
        records = work.get("records")
        if not isinstance(records, list):
            continue
        for record in records:
            path = Path(record["text_path"])
            if not path.is_file():
                raise FileNotFoundError(f"candidate text file not found: {path}")
            raw = path.read_bytes()
            digest = sha256_bytes(raw)
            if digest != record.get("text_sha256"):
                raise ValueError(f"candidate text SHA-256 mismatch: {path}")
            text = raw.decode("utf-8", errors="strict")
            if not text.strip():
                continue
            if work_id == "shuowen_jiezi" and "□" in text:
                exclusions["shuowen_placeholder_record"] += 1
                continue
            m1_id = record.get("m1_document_id")
            start = record.get("m1_byte_start")
            end = record.get("m1_byte_end")
            span_digest = record.get("m1_span_sha256")
            if not isinstance(m1_id, str) or not m1_id:
                raise ValueError(f"candidate record has no M1 document ID: {work_id}/{record.get('upstream_record_id')}")
            if (
                isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end <= start or end - start != len(raw)
            ):
                raise ValueError(f"candidate record has invalid M1 byte offsets: {work_id}/{record.get('upstream_record_id')}")
            if span_digest != digest:
                raise ValueError(f"candidate record M1 span digest mismatch: {work_id}/{record.get('upstream_record_id')}")
            upstream_record_id = record.get("upstream_record_id")
            if not isinstance(upstream_record_id, str) or not upstream_record_id:
                raise ValueError(f"candidate record has no stable upstream ID: {work_id}")
            record_key = f"{work_id}:{upstream_record_id}"
            if record_key in seen_record_ids:
                raise ValueError(f"duplicate candidate record key: {record_key}")
            seen_record_ids.add(record_key)
            family = _family_for(work_id)
            family_ids = record.get("upstream_metadata", {})
            item = {
                "source_text_id": record_key,
                "work_id": work_id,
                "work_title": work.get("title"),
                "source_family_id": family,
                "upstream_record_id": upstream_record_id,
                "source_title": record.get("source_title"),
                "chapter": record.get("chapter"),
                "subchapter": record.get("subchapter"),
                "section": record.get("section"),
                "text": text,
                "text_sha256": digest,
                "utf8_bytes": len(raw),
                "m1_document_id": m1_id,
                "source_byte_start": start,
                "source_byte_end": end,
                "source_span_sha256": span_digest,
                "source_uri": f"{work.get('upstream_url')}#record={upstream_record_id}",
                "upstream_commit": work.get("upstream_commit"),
                "license_id": "CC0-1.0",
                "rights_basis": "upstream Gujilab output dataset declares CC0-1.0; source-lineage caveats are retained by work",
                "annotation_status": "source_text_only_not_semantically_annotated",
                "semantic_gold_admitted": False,
                "training_eligible": False,
            }
            included.append(item)
            families.append(family)
            used_works.add(work_id)
            source_notes[work_id] = {
                "title": work.get("title"),
                "upstream_commit": work.get("upstream_commit"),
                "upstream_url": work.get("upstream_url"),
                "layer_status": work.get("layer_status"),
            }

    if not included:
        raise ValueError("no eligible Gujilab source-text records were found")
    family_splits = _split_families(families)
    grouped = {"train": [], "dev": [], "locked_test": []}
    for item in included:
        grouped[family_splits[item["source_family_id"]]].append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest = {}
    for split_name in ("train", "dev", "locked_test"):
        rows = sorted(grouped[split_name], key=lambda row: (row["work_id"], row["upstream_record_id"]))
        if not rows:
            raise ValueError(f"source-family split is empty: {split_name}")
        payload = b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            for row in rows
        )
        path = output_dir / f"{split_name}.jsonl"
        path.write_bytes(payload)
        split_manifest[split_name] = {
            "path": path.name,
            "sha256": sha256_bytes(payload),
            "record_count": len(rows),
            "utf8_bytes": len(payload),
            "source_families": sorted({row["source_family_id"] for row in rows}),
            "works": sorted({row["work_id"] for row in rows}),
        }

    family_to_split = {}
    for split_name, rows in grouped.items():
        for family in {row["source_family_id"] for row in rows}:
            if family in family_to_split:
                raise ValueError(f"source family leaked across splits: {family}")
            family_to_split[family] = split_name

    manifest = {
        "schema_version": 1,
        "dataset_id": "zhouyi-ai.provisional-classical-source-text-seed-v1",
        "release_tier": "provisional_source_text_seed",
        "status": "candidate_source_text_package_ready",
        "upstream_source": "gujilab/chinese-classical-corpus",
        "upstream_commit": "09a6873e46760f20027e20bf48814f5c5cc05d66",
        "source_license_declaration": "CC0-1.0",
        "record_count": len(included),
        "work_count": len(used_works),
        "source_family_count": len(family_to_split),
        "split_policy": "deterministic_source_family_disjoint_v1",
        "splits": split_manifest,
        "source_family_assignments": dict(sorted(family_to_split.items())),
        "included_works": dict(sorted(source_notes.items())),
        "exclusions": exclusions,
        "formal_semantic_gold_admitted": False,
        "training_eligible": False,
        "next_admission_requirements": [
            "retain exact source text and M1 byte anchors",
            "complete source-object-specific rights review and schema-v3 receipts",
            "add evidence-grounded claims/annotations and adjudication before calling records semantic Gold",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, default=Path(".cache/upstream-classical-gold"))
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/upstream-classical-gold/source_text_seed"))
    args = parser.parse_args(argv)
    manifest = build_source_text_seed(args.candidate_dir, args.output_dir)
    print(json.dumps({
        "manifest": str(args.output_dir / "manifest.json"),
        "record_count": manifest["record_count"],
        "work_count": manifest["work_count"],
        "source_family_count": manifest["source_family_count"],
        "split_counts": {key: item["record_count"] for key, item in manifest["splits"].items()},
        "formal_semantic_gold_admitted": False,
        "training_eligible": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
