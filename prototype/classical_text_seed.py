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


def _work_family_split_groups(rows: list[dict]) -> dict[str, str]:
    """Keep every witness of one canonical work and every shared source family together."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            low, high = sorted((a, b))
            parent[high] = low

    row_keys = []
    for row in rows:
        work_id = row.get("canonical_work_id") or row.get("work_id")
        family_id = row.get("source_family_id")
        if not isinstance(work_id, str) or not work_id:
            raise ValueError("source-text row lacks canonical work identity")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError("source-text row lacks source-family identity")
        work_key, family_key = f"work:{work_id}", f"family:{family_id}"
        union(work_key, family_key)
        row_keys.append((work_id, family_id, work_key))

    return {
        family_id: find(work_key)
        for _, family_id, work_key in row_keys
    }


def _write_license_splits(rows: list[dict], output_dir: Path) -> tuple[dict, dict]:
    if not rows:
        raise ValueError("cannot write an empty license cohort")
    family_groups = _work_family_split_groups(rows)
    group_splits = _split_families(list(set(family_groups.values())))
    grouped = {"train": [], "dev": [], "locked_test": []}
    for row in rows:
        grouped[group_splits[family_groups[row["source_family_id"]]]].append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest = {}
    for split_name in ("train", "dev", "locked_test"):
        split_rows = sorted(
            grouped[split_name],
            key=lambda row: (row["work_id"], row["upstream_record_id"]),
        )
        if not split_rows:
            raise ValueError(f"source-family split is empty: {split_name}")
        payload = b"".join(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            for row in split_rows
        )
        path = output_dir / f"{split_name}.jsonl"
        path.write_bytes(payload)
        split_manifest[split_name] = {
            "path": path.name,
            "sha256": sha256_bytes(payload),
            "record_count": len(split_rows),
            "utf8_bytes": len(payload),
            "source_families": sorted({row["source_family_id"] for row in split_rows}),
            "canonical_works": sorted({row.get("canonical_work_id") or row["work_id"] for row in split_rows}),
            "works": sorted({row["work_id"] for row in split_rows}),
        }

    family_to_split = {}
    work_to_split = {}
    for split_name, split_rows in grouped.items():
        for family in {row["source_family_id"] for row in split_rows}:
            if family in family_to_split:
                raise ValueError(f"source family leaked across splits: {family}")
            family_to_split[family] = split_name
        for work_id in {row.get("canonical_work_id") or row["work_id"] for row in split_rows}:
            if work_id in work_to_split:
                raise ValueError(f"canonical work leaked across splits: {work_id}")
            work_to_split[work_id] = split_name
    return split_manifest, dict(sorted(family_to_split.items()))


def build_source_text_seed(candidate_dir: Path, output_dir: Path, *,
                            nopuzzle_witness_manifest: Path | None = None) -> dict:
    candidate_path = candidate_dir / "candidate_manifest.json"
    if not candidate_path.is_file():
        raise FileNotFoundError(f"candidate manifest not found: {candidate_path}")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    works = candidate.get("works")
    if not isinstance(works, list) or not works:
        raise ValueError("candidate manifest must contain a non-empty works list")

    if nopuzzle_witness_manifest is not None:
        witness_path = Path(nopuzzle_witness_manifest)
        witness = json.loads(witness_path.read_text(encoding="utf-8"))
        if witness.get("status") != "m1_candidate_evidence_only" or witness.get("m1_ingested") is not True:
            raise ValueError("NoPuzzle witness manifest must contain M1-ingested candidate evidence")
        if witness.get("license_id") != "CC-BY-SA-4.0" or witness.get("source_family_id") != "nopuzzle_zhiyi_wikisource":
            raise ValueError("unexpected NoPuzzle source family or license")
        if witness.get("ocr_used") is not False or witness.get("normalization_performed") is not False:
            raise ValueError("NoPuzzle text seed requires direct, unnormalized, non-OCR source text")
        records = []
        for layer in witness.get("layers", []):
            if not layer.get("m1_manifest_verified"):
                raise ValueError(f"NoPuzzle layer lacks verified M1 manifest: {layer.get('layer_id')}")
            for record in layer.get("records", []):
                records.append({
                    "upstream_record_id": f"{layer['layer_id']}:{record['upstream_record_id']}",
                    "source_title": layer.get("title") or "周易",
                    "chapter": record.get("locator"),
                    "section": record.get("upstream_record_id"),
                    "text_path": record["text_path"],
                    "text_sha256": record["text_sha256"],
                    "utf8_bytes": record["utf8_bytes"],
                    "m1_document_id": record["m1_document_id"],
                    "m1_byte_start": record["m1_byte_start"],
                    "m1_byte_end": record["m1_byte_end"],
                    "m1_span_sha256": record["m1_span_sha256"],
                    "upstream_series_id": layer.get("layer_id"),
                })
        if len(records) != witness.get("record_count") or witness.get("layer_count") != len(witness.get("layers", [])):
            raise ValueError("NoPuzzle witness manifest layer/record counts do not match")
        works.append({
            "work_id": "zhouyi",
            "catalog_work_id": "zhouyi",
            "canonical_work_id": "zhouyi",
            "title": "周易（武英殿十三經注疏本，NoPuzzle/Wikisource 固定修订文本）",
            "source_family": "nopuzzle_zhiyi",
            "source_family_id": witness["source_family_id"],
            "upstream_license_declaration": "CC BY-SA 4.0 (NoPuzzle/zhiyi repository and fixed-revision Wikisource text)",
            "upstream_attribution": witness.get("attribution", []),
            "upstream_commit": witness["source_commit"],
            "upstream_url": witness["source_repository"],
            "upstream_processing_note": "12 preserved text layers; direct UTF-8 extraction; no OCR and no normalization",
            "records": records,
            "gold_admitted": False,
            "training_eligible": False,
        })

    exclusions = dict(EXCLUDED_WORKS)
    exclusions["non_reusable_or_unlicensed_source_family"] = "other discovery sources remain quarantined or discovery-only"
    exclusions["shuowen_placeholder_record"] = 0
    cohorts = {
        "CC0-1.0": {"records": [], "works": set(), "source_notes": {}},
        "CC-BY-SA-4.0": {"records": [], "works": set(), "source_notes": {}},
    }
    seen_record_ids = set()

    for work in works:
        work_id = work.get("work_id")
        if work_id in EXCLUDED_WORKS:
            continue
        if work.get("seed_include") is False:
            exclusions["alternate_ect_witness_not_seeded"] = exclusions.get("alternate_ect_witness_not_seeded", 0) + len(work.get("records") or [])
            continue
        source_family = work.get("source_family")
        license_note = str(work.get("upstream_license_declaration", ""))
        if source_family == "gujilab" and "CC0-1.0" in license_note:
            license_id = "CC0-1.0"
            rights_basis = (
                "Gujilab output dataset declares CC0-1.0; the exact source-lineage caveat "
                "remains recorded on the work and must be preserved in downstream releases."
            )
        elif "CC BY-SA 4.0" in license_note and source_family in {"ect_krp", "nopuzzle_zhiyi"}:
            license_id = "CC-BY-SA-4.0"
            rights_basis = (
                f"{source_family} upstream source declares CC BY-SA 4.0; preserve its "
                "specific attribution and share-alike obligations, and keep this license "
                "cohort physically separate."
            )
        else:
            continue

        records = work.get("records")
        if not isinstance(records, list):
            continue
        cohort = cohorts[license_id]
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
            record_key = f"{license_id}:{work_id}:{upstream_record_id}"
            if record_key in seen_record_ids:
                raise ValueError(f"duplicate candidate record key: {record_key}")
            seen_record_ids.add(record_key)

            family = work.get("source_family_id") or _family_for(work_id)
            item = {
                "source_text_id": record_key,
                "work_id": work.get("catalog_work_id") or work_id,
                "canonical_work_id": work.get("canonical_work_id") or work.get("catalog_work_id") or work_id,
                "catalog_work_id": work.get("catalog_work_id") or work_id,
                "source_candidate_id": work_id,
                "work_title": work.get("title"),
                "source_family_id": family,
                "upstream_record_id": upstream_record_id,
                "upstream_series_id": record.get("upstream_series_id"),
                "source_title": record.get("source_title") or work.get("title"),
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
                "license_id": license_id,
                "rights_basis": rights_basis,
                "upstream_attribution": work.get("upstream_attribution", []),
                "upstream_processing_note": work.get("upstream_processing_note"),
                "annotation_status": "source_text_only_not_semantically_annotated",
                "semantic_gold_admitted": False,
                "training_eligible": False,
                # Byte-LM pretraining is a distinct use and is denied by default.
                # A later review must bind its decision to these exact source fields.
                "unsupervised_pretraining_permitted": False,
                "unsupervised_pretraining_review_id": None,
                "unsupervised_pretraining_review_source_text_sha256": None,
                "unsupervised_pretraining_review_license_id": None,
                "unsupervised_pretraining_review_source_uri": None,
                "unsupervised_pretraining_review_upstream_commit": None,
            }
            cohort["records"].append(item)
            cohort["works"].add(work_id)
            cohort["source_notes"][work_id] = {
                "title": work.get("title"),
                "upstream_commit": work.get("upstream_commit"),
                "upstream_url": work.get("upstream_url"),
                "layer_status": work.get("layer_status"),
                "license_id": license_id,
                "upstream_attribution": work.get("upstream_attribution", []),
            }

    cc0 = cohorts["CC0-1.0"]
    cc_by_sa = cohorts["CC-BY-SA-4.0"]
    if not cc0["records"]:
        raise ValueError("no eligible CC0-declared Gujilab source-text records were found")

    output_dir.mkdir(parents=True, exist_ok=True)
    split_manifest, family_to_split = _write_license_splits(cc0["records"], output_dir)
    licensed_sets = {}
    licensed_family_to_split = {}
    if cc_by_sa["records"]:
        if len(cc_by_sa["works"]) < 3:
            raise ValueError("at least three independent CC BY-SA source families are required for a split")
        licensed_dir = output_dir / "cc_by_sa_4.0"
        licensed_splits, licensed_family_to_split = _write_license_splits(
            cc_by_sa["records"], licensed_dir
        )
        licensed_sets["CC-BY-SA-4.0"] = {
            "source_license": "CC BY-SA 4.0",
            "source_repository": "multiple pinned repositories; see included_works",
            "source_commit": None,
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "attribution_required": True,
            "share_alike_required": True,
            "record_count": len(cc_by_sa["records"]),
            "work_count": len(cc_by_sa["works"]),
            "source_family_count": len(licensed_family_to_split),
            "splits": licensed_splits,
            "source_family_assignments": licensed_family_to_split,
            "included_works": dict(sorted(cc_by_sa["source_notes"].items())),
            "semantic_gold_admitted": False,
            "training_eligible": False,
        }
    total_records = len(cc0["records"]) + len(cc_by_sa["records"])
    total_works = len(cc0["works"]) + len(cc_by_sa["works"])
    manifest = {
        "schema_version": 1,
        "dataset_id": "zhouyi-ai.provisional-classical-source-text-seed-v1",
        "release_tier": "provisional_source_text_seed",
        "status": "candidate_source_text_package_ready",
        "upstream_source": "gujilab/chinese-classical-corpus",
        "upstream_commit": "09a6873e46760f20027e20bf48814f5c5cc05d66",
        "source_license_declaration": "CC0-1.0 (primary cohort)",
        "license_cohort_sources": {
            "CC0-1.0": {
                "repository": "https://github.com/gujilab/chinese-classical-corpus",
                "commit": "09a6873e46760f20027e20bf48814f5c5cc05d66",
            },
            "CC-BY-SA-4.0": {
                "repository": "https://github.com/direct-phonology/ect-krp",
                "commit": "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                "attribution_and_share_alike_required": True,
            },
        },
        "record_count": len(cc0["records"]),
        "work_count": len(cc0["works"]),
        "source_family_count": len(family_to_split),
        "split_policy": "deterministic_canonical_work_and_source_family_disjoint_v2",
        "splits": split_manifest,
        "source_family_assignments": family_to_split,
        "included_works": dict(sorted(cc0["source_notes"].items())),
        "licensed_sets": licensed_sets,
        "total_record_count_across_license_sets": total_records,
        "total_work_count_across_license_sets": total_works,
        "total_source_family_count_across_license_sets": len(family_to_split) + len(licensed_family_to_split),
        "exclusions": exclusions,
        "formal_semantic_gold_admitted": False,
        "training_eligible": False,
        "unsupervised_pretraining_admission": {
            "policy": "deny_by_default",
            "permitted_by_default": False,
            "required_row_fields": [
                "unsupervised_pretraining_permitted",
                "unsupervised_pretraining_review_id",
                "unsupervised_pretraining_review_source_text_sha256",
                "unsupervised_pretraining_review_license_id",
                "unsupervised_pretraining_review_source_uri",
                "unsupervised_pretraining_review_upstream_commit",
            ],
            "review_bindings_must_match_current_source_snapshot": True,
        },
        "next_admission_requirements": [
            "retain exact source text and M1 byte anchors",
            "preserve CC BY-SA attribution and share-alike notices in its isolated license cohort",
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
    parser.add_argument("--nopuzzle-witness-manifest", type=Path, default=None,
                        help="optional M1-verified NoPuzzle/zhiyi text-layer manifest")
    args = parser.parse_args(argv)
    manifest = build_source_text_seed(args.candidate_dir, args.output_dir,
                                      nopuzzle_witness_manifest=args.nopuzzle_witness_manifest)
    print(json.dumps({
        "manifest": str(args.output_dir / "manifest.json"),
        "record_count": manifest["record_count"],
        "work_count": manifest["work_count"],
        "total_record_count_across_license_sets": manifest["total_record_count_across_license_sets"],
        "total_work_count_across_license_sets": manifest["total_work_count_across_license_sets"],
        "licensed_sets": {key: {"records": value["record_count"], "works": value["work_count"]} for key, value in manifest["licensed_sets"].items()},
        "source_family_count": manifest["source_family_count"],
        "split_counts": {key: item["record_count"] for key, item in manifest["splits"].items()},
        "formal_semantic_gold_admitted": False,
        "training_eligible": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
