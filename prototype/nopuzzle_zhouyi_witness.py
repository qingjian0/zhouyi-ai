"""Stage the pinned NoPuzzle/zhiyi Zhouyi witness as text-only M1 candidates.

This adapter extracts field-preserving UTF-8 text layers from the two archived
source assets. It is an M1 evidence importer, not a Gold or training admission
path. It performs no network access, OCR, normalization, or model calls.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


UPSTREAM_REPOSITORY = "https://github.com/NoPuzzle/zhiyi"
UPSTREAM_COMMIT = "9c88a30a2f625286fa8bae5127d16765199cf917"
LICENSE_ID = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SOURCE_FILES = {
    "classical-text.json": {
        "path": "data/classical-text.json",
        "expected_git_blob": "3e4d207f65d444d4b4cbf5ca86dedc3430d3ab6d",
    },
    "classical-wings.json": {
        "path": "data/classical-wings.json",
        "expected_git_blob": "e03f84205989972509e361f789509111345f46b2",
    },
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _git_blob_sha1(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha1(header + raw).hexdigest()


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-")
    return cleaned[:100] or "record"


def _validate_page(record: dict[str, Any]) -> None:
    revision_id = record.get("revisionId")
    revision_url = record.get("revisionUrl")
    if isinstance(revision_id, bool) or not isinstance(revision_id, int) or revision_id < 1:
        raise ValueError("source page has an invalid revisionId")
    if not isinstance(revision_url, str) or not revision_url.startswith("https://zh.wikisource.org/"):
        raise ValueError("source page has an invalid Wikisource revisionUrl")
    if parse_qs(urlparse(revision_url).query).get("oldid") != [str(revision_id)]:
        raise ValueError("source page revisionUrl does not match revisionId")
    if (record.get("review") or {}).get("status") != "source-recorded":
        raise ValueError("source page is not marked source-recorded")


def _part(field: str, value: Any, position: str | None = None) -> list[dict[str, str]]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    elif isinstance(value, dict) and isinstance(value.get("original"), str):
        values = [value]
    else:
        raise ValueError(f"unsupported text field shape: {field}")
    result = []
    for item in values:
        if isinstance(item, str):
            text = item
            item_position = position
        elif isinstance(item, dict) and isinstance(item.get("original"), str):
            text = item["original"]
            item_position = str(item.get("position") or position or "")
        else:
            raise ValueError(f"invalid text segment in field: {field}")
        if text:
            result.append({
                "field": field,
                "position": item_position or "",
                "text": text,
            })
    return result


def _record_entry(
    record: dict[str, Any],
    parts: list[dict[str, str]],
    *,
    record_id: str,
    locator: str,
) -> dict[str, Any] | None:
    if not parts:
        return None
    _validate_page(record)
    return {
        "record_id": str(record_id),
        "locator": locator,
        "page_title": str(record.get("pageTitle") or ""),
        "revision_id": record["revisionId"],
        "revision_url": record["revisionUrl"],
        "segments": parts,
    }


def _layer(
    layer_id: str,
    title: str,
    source_filename: str,
    source_payload: dict[str, Any],
    source_bytes: bytes,
    entries: list[dict[str, Any]],
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
) -> dict[str, Any]:
    if not entries:
        raise ValueError(f"source layer {layer_id} is empty")
    source_spec = SOURCE_FILES[source_filename]
    source_digest = _sha256(source_bytes)
    source_id = str(source_payload["source"]["id"])
    source_path = source_spec["path"]
    upstream_file_url = (
        f"{UPSTREAM_REPOSITORY}/blob/{UPSTREAM_COMMIT}/{source_path}"
    )
    document_id = (
        f"upstream-candidate:nopuzzle-zhiyi:{layer_id}:{source_digest[:16]}"
    )
    source_name = f"{upstream_file_url}#layer={layer_id}&license={LICENSE_ID}"

    layer_dir = output_dir / "candidate_text" / layer_id
    layer_dir.mkdir(parents=True, exist_ok=True)
    document_parts: list[bytes] = []
    record_artifacts: list[dict[str, Any]] = []
    document_offset = 0

    for entry in entries:
        segment_bytes = []
        segment_metadata = []
        relative_offset = 0
        for segment in entry["segments"]:
            raw_segment = segment["text"].encode("utf-8")
            if segment_bytes:
                relative_offset += 1
            start = relative_offset
            end = start + len(raw_segment)
            segment_bytes.append(raw_segment)
            segment_metadata.append({
                "field": segment["field"],
                "position": segment["position"],
                "text": segment["text"],
                "relative_byte_start": start,
                "relative_byte_end": end,
                "m1_byte_start": None,
                "m1_byte_end": None,
                "span_sha256": _sha256(raw_segment),
            })
            relative_offset = end

        record_bytes = b"\n".join(segment_bytes)
        if not record_bytes:
            continue
        if document_parts:
            document_offset += 1
        record_start = document_offset
        record_end = record_start + len(record_bytes)
        record_digest = _sha256(record_bytes)
        filename = (
            f"{_safe_component(entry['record_id'])}-{record_digest[:12]}.txt"
        )
        text_path = layer_dir / filename
        text_path.write_bytes(record_bytes)

        for segment in segment_metadata:
            segment["m1_byte_start"] = record_start + segment["relative_byte_start"]
            segment["m1_byte_end"] = record_start + segment["relative_byte_end"]

        document_parts.extend(([b"\n"] if document_parts else []) + [record_bytes])
        document_offset = record_end
        record_artifacts.append({
            "upstream_record_id": entry["record_id"],
            "locator": entry["locator"],
            "source_page_title": entry["page_title"],
            "source_revision_id": entry["revision_id"],
            "source_revision_url": entry["revision_url"],
            "text_path": str(text_path),
            "text_sha256": record_digest,
            "utf8_bytes": len(record_bytes),
            "m1_document_id": document_id if ingestor is not None else None,
            "m1_byte_start": record_start,
            "m1_byte_end": record_end,
            "m1_span_sha256": record_digest,
            "segments": segment_metadata,
            "gold_admitted": False,
            "training_eligible": False,
        })

    document_bytes = b"".join(document_parts)
    if ingestor is not None:
        result = ingestor.ingest(
            document_id,
            source_name,
            io.BytesIO(document_bytes),
        )
        if not result.complete or result.next_byte_offset != len(document_bytes):
            raise RuntimeError(f"M1 ingestion did not complete for {layer_id}")
        SQLiteEvidenceRefResolver(ingestor.database).verify_document_manifest(document_id)

    return {
        "layer_id": layer_id,
        "title": title,
        "source_family_id": "nopuzzle_zhiyi_wikisource",
        "source_document_id": source_id,
        "source_repository": UPSTREAM_REPOSITORY,
        "source_commit": UPSTREAM_COMMIT,
        "source_file": source_path,
        "source_file_git_blob_sha1": source_spec["expected_git_blob"],
        "source_file_sha256": source_digest,
        "source_file_url": upstream_file_url,
        "source_edition": source_payload["source"].get("edition"),
        "source_page_record_count": len(record_artifacts),
        "m1_document_id": document_id if ingestor is not None else None,
        "m1_document_bytes": len(document_bytes),
        "m1_manifest_verified": ingestor is not None,
        "records": record_artifacts,
        "gold_admitted": False,
        "training_eligible": False,
    }


def build_nopuzzle_witness_manifest(
    source_dir: Path,
    output_dir: Path,
    *,
    ingestor: SQLiteEvidenceIngestor | None = None,
) -> dict[str, Any]:
    """Extract 12 separate text layers and optionally ingest each into M1."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    source_bytes: dict[str, bytes] = {}
    payloads: dict[str, dict[str, Any]] = {}

    for filename, spec in SOURCE_FILES.items():
        raw = (source_dir / filename).read_bytes()
        actual_git_blob = _git_blob_sha1(raw)
        if actual_git_blob != spec["expected_git_blob"]:
            raise ValueError(f"pinned Git blob mismatch for {filename}")
        payload = json.loads(raw.decode("utf-8"))
        if payload.get("schemaVersion") != 1:
            raise ValueError(f"unsupported schema version in {filename}")
        source = payload.get("source") or {}
        if source.get("licenseUrl") != LICENSE_URL:
            raise ValueError(f"unexpected license declaration in {filename}")
        source_bytes[filename] = raw
        payloads[filename] = payload

    scripture = payloads["classical-text.json"]
    wings = payloads["classical-wings.json"]
    scripture_records = scripture.get("records")
    wing_hexagrams = wings.get("hexagrams")
    treatises = wings.get("treatises")
    if not isinstance(scripture_records, list) or len(scripture_records) != 64:
        raise ValueError("classical-text.json must contain 64 hexagram records")
    if not isinstance(wing_hexagrams, list) or len(wing_hexagrams) != 64:
        raise ValueError("classical-wings.json must contain 64 hexagram records")
    if not isinstance(treatises, list) or len(treatises) != 5:
        raise ValueError("classical-wings.json must contain five treatises")

    layers: list[dict[str, Any]] = []

    base_entries = []
    daxiang_entries = []
    special_use_entries = []
    for record in scripture_records:
        record_id = str(record["id"])
        name = str(record["name"])
        base_parts = _part("judgmentOriginal", record.get("judgmentOriginal"))
        base_parts += _part("lineTexts", record.get("lineTexts"))
        entry = _record_entry(
            record, base_parts, record_id=record_id, locator=f"hexagram:{name}:jing"
        )
        if entry:
            base_entries.append(entry)

        daxiang_parts = _part("imageText", record.get("imageText"))
        entry = _record_entry(
            record, daxiang_parts, record_id=record_id,
            locator=f"hexagram:{name}:daxiang",
        )
        if entry:
            daxiang_entries.append(entry)

        use_parts = _part("specialUseText", record.get("specialUseText"))
        entry = _record_entry(
            record, use_parts, record_id=record_id,
            locator=f"hexagram:{name}:special-use",
        )
        if entry:
            special_use_entries.append(entry)

    layers.extend([
        _layer("zhouyi_jing_base", "周易经文：卦辞与六爻", "classical-text.json",
               scripture, source_bytes["classical-text.json"], base_entries,
               output_dir, ingestor),
        _layer("zhouyi_daxiang", "周易大象文本见证", "classical-text.json",
               scripture, source_bytes["classical-text.json"], daxiang_entries,
               output_dir, ingestor),
        _layer("zhouyi_special_use", "用九、用六文本见证", "classical-text.json",
               scripture, source_bytes["classical-text.json"], special_use_entries,
               output_dir, ingestor),
    ])

    wing_layer_specs = [
        ("zhouyi_tuan", "彖传逐卦文本", "tuanParagraphs"),
        ("zhouyi_xiaoxiang", "小象逐爻文本", "smallImageTexts"),
        ("zhouyi_special_use_xiang", "用九、用六象传文本", "specialUseImageText"),
        ("zhouyi_wenyan", "文言传文本", "wenyanParagraphs"),
    ]
    for layer_id, title, field in wing_layer_specs:
        entries = []
        for record in wing_hexagrams:
            parts = _part(field, record.get(field))
            entry = _record_entry(
                record, parts,
                record_id=str(record["id"]),
                locator=f"hexagram:{record['name']}:{layer_id}",
            )
            if entry:
                entries.append(entry)
        layers.append(_layer(
            layer_id, title, "classical-wings.json", wings,
            source_bytes["classical-wings.json"], entries, output_dir, ingestor,
        ))

    for treatise in treatises:
        entries = []
        for page in treatise.get("pages") or []:
            parts = _part("paragraphs", page.get("paragraphs"))
            entry = _record_entry(
                page, parts,
                record_id=str(page["id"]),
                locator=f"treatise:{treatise['slug']}:{page.get('label', page['id'])}",
            )
            if entry:
                entries.append(entry)
        slug = _safe_component(treatise["slug"]).replace("-", "_")
        layers.append(_layer(
            f"zhouyi_{slug}", str(treatise["title"]), "classical-wings.json",
            wings, source_bytes["classical-wings.json"], entries, output_dir,
            ingestor,
        ))

    if len(layers) != 12:
        raise ValueError(f"expected 12 separated text layers, got {len(layers)}")
    record_count = sum(layer["source_page_record_count"] for layer in layers)
    manifest = {
        "schema_version": "nopuzzle-zhouyi-m1-candidate-v1",
        "status": "m1_candidate_evidence_only",
        "source_repository": UPSTREAM_REPOSITORY,
        "source_commit": UPSTREAM_COMMIT,
        "source_family_id": "nopuzzle_zhiyi_wikisource",
        "license_id": LICENSE_ID,
        "license_url": LICENSE_URL,
        "attribution": [
            "NoPuzzle/zhiyi",
            "Chinese Wikisource contributors for the fixed-revision transcriptions",
        ],
        "text_only": True,
        "ocr_used": False,
        "normalization_performed": False,
        "m1_ingested": ingestor is not None,
        "layer_count": len(layers),
        "record_count": record_count,
        "m1_document_count": sum(bool(layer["m1_document_id"]) for layer in layers),
        "m1_manifest_verified_count": sum(bool(layer["m1_manifest_verified"]) for layer in layers),
        "gold_admitted": False,
        "training_eligible": False,
        "layers": layers,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path,
        default=Path("data/external/cc-by-sa-4.0/nopuzzle-zhiyi"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(".cache/upstream-classical-gold/nopuzzle-zhiyi"),
    )
    parser.add_argument(
        "--m1-db", type=Path,
        default=Path(".cache/upstream-classical-gold/m1-evidence.sqlite3"),
    )
    parser.add_argument(
        "--skip-m1", action="store_true",
        help="Extract candidate text layers without writing to the M1 database.",
    )
    args = parser.parse_args(argv)
    ingestor = None
    if not args.skip_m1:
        args.m1_db.parent.mkdir(parents=True, exist_ok=True)
        ingestor = SQLiteEvidenceIngestor(args.m1_db)
    manifest = build_nopuzzle_witness_manifest(
        args.source_dir, args.output_dir, ingestor=ingestor
    )
    print(json.dumps({
        "manifest": str(args.output_dir / "manifest.json"),
        "layer_count": manifest["layer_count"],
        "record_count": manifest["record_count"],
        "m1_document_count": manifest["m1_document_count"],
        "m1_manifest_verified_count": manifest["m1_manifest_verified_count"],
        "gold_admitted": False,
        "training_eligible": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
