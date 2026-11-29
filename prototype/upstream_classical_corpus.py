"""Selective, provenance-preserving staging of upstream classical texts.

This is an acquisition adapter, not a Gold-label generator. Gujilab CC0-declared
records are staged as candidate text and optionally ingested into the existing
M1 evidence store. Cinaclassics files are quarantined because that repository
does not publish an explicit data license in its usage notice. Ten Wings are
obtained from a separately structured JSON source but quarantined under
CC BY-NC-SA 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Callable
from urllib.parse import quote
from urllib.request import urlopen

from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


GUJILAB_COMMIT = "09a6873e46760f20027e20bf48814f5c5cc05d66"
CINACLASSICS_COMMIT = "f8e24c00427b3d8b0ea0872734b0ce1d1dedb113"
MUYEN_COMMIT = "8ff4ffc8802ee9afd075da875cc3d39e8706be82"

GUJILAB_BASE = (
    "https://raw.githubusercontent.com/gujilab/chinese-classical-corpus/"
    + GUJILAB_COMMIT + "/"
)
CINACLASSICS_BASE = (
    "https://raw.githubusercontent.com/cinagroup/cinaclassics/"
    + CINACLASSICS_COMMIT + "/"
)
MUYEN_BASE = (
    "https://raw.githubusercontent.com/muyen/decoding-iching/"
    + MUYEN_COMMIT + "/"
)

# One source file per work where the upstream corpus already provides it.
# The exact CINA Markdown bytes are quarantined pending a rights assessment.
WORK_SOURCES = {
    "zhouyi_jing": {
        "title": "周易经", "kind": "gujilab_json",
        "path": "output/wujing/zhouyi.json",
        "layer_status": "mixed_base_and_commentarial_layers",
    },
    "zhouyi_shiyi": {
        "title": "周易十翼", "kind": "restricted_json",
        "path": "data/yizhuan/yizhuan_complete.json",
        "layer_status": "standalone_ten_wings_json; internal wing keys are separated; source and textual witness still require review",
    },
    "shangshu": {
        "title": "尚书", "kind": "gujilab_json",
        "path": "output/wujing/shangshu.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
    },
    "shijing": {
        "title": "诗经", "kind": "gujilab_json",
        "path": "output/wujing/shijing.json",
        "layer_status": "candidate_requires_edition_and_poem_review",
    },
    "lunyu": {
        "title": "论语", "kind": "gujilab_json",
        "path": "output/sishu/lunyu.json",
        "layer_status": "candidate_requires_edition_review",
    },
    "mengzi": {
        "title": "孟子", "kind": "gujilab_json",
        "path": "output/sishu/mengzi.json",
        "layer_status": "candidate_requires_edition_review",
    },
    "liji": {
        "title": "礼记", "kind": "gujilab_json",
        "path": "output/wujing/liji.json",
        "layer_status": "candidate_requires_chapter_and_layer_review",
    },
    "zuozhuan": {
        "title": "左传", "kind": "gujilab_json",
        "path": "output/wujing/zuozhuan.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
    },
    "xunzi": {
        "title": "荀子", "kind": "cinaclassics_markdown",
        "path": "子藏/诸子/荀子.md",
        "layer_status": "candidate_rights_pending",
    },
    "laozi": {
        "title": "老子", "kind": "cinaclassics_markdown",
        "path": "道藏/藏外/马王堆帛书之老子乙本.md",
        "layer_status": "candidate_rights_and_witness_review",
    },
    "zhuangzi": {
        "title": "庄子", "kind": "cinaclassics_markdown",
        "path": "道藏/藏外/庄子.md",
        "layer_status": "candidate_rights_and_textual_layer_review",
    },
    "mozi": {
        "title": "墨子", "kind": "cinaclassics_markdown",
        "path": "子藏/诸子/墨子.md",
        "layer_status": "candidate_rights_and_edition_review",
    },
    "hanfeizi": {
        "title": "韩非子", "kind": "cinaclassics_markdown",
        "path": "子藏/法家/韩非子.md",
        "layer_status": "candidate_rights_and_edition_review",
    },
    "guan_zi": {
        "title": "管子", "kind": "cinaclassics_markdown",
        "path": "子藏/法家/管子.md",
        "layer_status": "candidate_rights_and_textual_layer_review",
    },
    "lvshi_chunqiu": {
        "title": "吕氏春秋", "kind": "cinaclassics_markdown",
        "path": "子藏/诸子/吕氏春秋.md",
        "layer_status": "candidate_rights_and_edition_review",
    },
}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _safe_component(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._")
    return value[:100] or "record"


def _download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def _gujilab_url(path: str) -> str:
    return GUJILAB_BASE + quote(path, safe="/")


def _cinaclassics_url(path: str) -> str:
    return CINACLASSICS_BASE + quote(path, safe="/")


def _muyen_url(path: str) -> str:
    return MUYEN_BASE + quote(path, safe="/")


def parse_gujilab_records(raw: bytes) -> list[dict]:
    """Decode upstream JSON without altering the content strings."""
    try:
        records = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Gujilab source must be valid UTF-8 JSON") from exc
    if not isinstance(records, list):
        raise ValueError("Gujilab source must contain a JSON array")
    checked = []
    seen_ids = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        record_id = record.get("id")
        source = record.get("source")
        content = record.get("content")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"record {index} has no stable upstream id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate upstream record id: {record_id}")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"record {record_id} has no source title")
        if not isinstance(content, str) or not content:
            raise ValueError(f"record {record_id} has no source content")
        seen_ids.add(record_id)
        checked.append(record)
    return checked


def stage_gujilab_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    url = _gujilab_url(spec["path"])
    raw = fetcher(url)
    raw_digest = sha256_bytes(raw)
    records = parse_gujilab_records(raw)
    raw_dir = output_dir / "upstream_raw" / "gujilab"
    text_dir = output_dir / "candidate_text" / "gujilab" / work_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / (_safe_component(Path(spec["path"]).name))
    raw_path.write_bytes(raw)

    artifacts = []
    for record in records:
        text = record["content"]
        text_bytes = text.encode("utf-8")
        text_digest = sha256_bytes(text_bytes)
        record_key = _safe_component(record["id"])
        text_path = text_dir / f"{record_key}-{text_digest[:12]}.txt"
        text_path.write_bytes(text_bytes)
        document_id = (
            f"upstream-candidate:gujilab:{work_id}:"
            f"{_safe_component(record['id'])}:{text_digest[:16]}"
        )
        if ingestor is not None:
            ingestor.ingest(
                document_id,
                f"{url}#record={record['id']}",
                io.BytesIO(text_bytes),
            )
        artifacts.append({
            "upstream_record_id": record["id"],
            "source_title": record["source"],
            "chapter": record.get("chapter"),
            "subchapter": record.get("subchapter"),
            "section": record.get("section"),
            # Preserve every other upstream metadata field without treating
            # upstream assertions as verified edition or authorship facts.
            # The raw source JSON and its digest remain the byte-exact witness.
            "upstream_metadata": {
                key: value
                for key, value in record.items()
                if key not in {"id", "source", "content"}
            },
            "text_path": str(text_path),
            "text_sha256": text_digest,
            "utf8_bytes": len(text_bytes),
            "m1_document_id": document_id if ingestor is not None else None,
            "gold_admitted": False,
        })
    return {
        "work_id": work_id,
        "title": spec["title"],
        "status": "upstream_candidate_requires_review",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": GUJILAB_COMMIT,
        "upstream_raw_path": str(raw_path),
        "upstream_raw_sha256": raw_digest,
        "upstream_license_declaration": "CC0-1.0 (upstream dataset declaration; project-level rights review still required)",
        "records": artifacts,
        "gold_admitted": False,
        "training_eligible": False,
    }


def stage_cinaclassics_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    url = _cinaclassics_url(spec["path"])
    raw = fetcher(url)
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Cinaclassics file is not valid UTF-8: {spec['path']}") from exc
    digest = sha256_bytes(raw)
    target_dir = output_dir / "rights_pending" / "cinaclassics" / work_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(spec["path"]).name
    target.write_bytes(raw)
    return {
        "work_id": work_id,
        "title": spec["title"],
        "status": "quarantined_rights_pending",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": CINACLASSICS_COMMIT,
        "upstream_raw_path": str(target),
        "upstream_raw_sha256": digest,
        "upstream_license_declaration": "not_found_in_repository_usage_notice",
        "rights_action": "quarantined_only_not_ingested_not_training_eligible",
        "gold_admitted": False,
        "training_eligible": False,
    }


def stage_restricted_json_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Quarantine a separately structured source whose license is restrictive."""
    url = _muyen_url(spec["path"])
    raw = fetcher(url)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Ten Wings source must be valid UTF-8 JSON") from exc
    expected_wings = {
        "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
        "xici_upper", "xici_lower", "wenyan", "shuogua", "xugua", "zagua",
    }
    wings = payload.get("wings") if isinstance(payload, dict) else None
    if (
        not isinstance(wings, dict)
        or set(wings) != expected_wings
        or payload.get("total_wings") != 10
    ):
        raise ValueError("Ten Wings source must contain the ten separately keyed wings")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("content"), str)
        or not item["content"].strip()
        for item in wings.values()
    ):
        raise ValueError("each Ten Wings entry must contain non-empty source content")
    digest = sha256_bytes(raw)
    target_dir = output_dir / "rights_pending" / "muyen-decoding-iching" / work_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(spec["path"]).name
    target.write_bytes(raw)
    return {
        "work_id": work_id,
        "title": spec["title"],
        "status": "quarantined_license_restricted",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": MUYEN_COMMIT,
        "upstream_raw_path": str(target),
        "upstream_raw_sha256": digest,
        "upstream_license_declaration": "CC BY-NC-SA 4.0",
        "source_attribution_declared_by_upstream": payload.get("source"),
        "separately_keyed_wings": sorted(wings),
        "rights_action": "quarantined_only_not_m1_ingested_not_training_eligible",
        "gold_admitted": False,
        "training_eligible": False,
    }


def build_candidate_manifest(
    output_dir: Path,
    *,
    include_work_ids: set[str] | None = None,
    ingestor: SQLiteEvidenceIngestor | None = None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    selected = include_work_ids or set(WORK_SOURCES)
    unknown = selected - set(WORK_SOURCES)
    if unknown:
        raise ValueError(f"unknown work IDs: {', '.join(sorted(unknown))}")
    works = []
    for work_id, spec in WORK_SOURCES.items():
        if work_id not in selected:
            continue
        if spec["kind"] == "blocked":
            works.append({
                "work_id": work_id,
                "title": spec["title"],
                "status": "blocked_upstream_layer_separation",
                "reason": spec["reason"],
                "related_upstream_url": _gujilab_url(spec["path"]),
                "gold_admitted": False,
                "training_eligible": False,
            })
        elif spec["kind"] == "gujilab_json":
            works.append(stage_gujilab_work(
                work_id, spec, output_dir, ingestor, fetcher
            ))
        elif spec["kind"] == "cinaclassics_markdown":
            works.append(stage_cinaclassics_work(
                work_id, spec, output_dir, fetcher
            ))
        elif spec["kind"] == "restricted_json":
            works.append(stage_restricted_json_work(
                work_id, spec, output_dir, fetcher
            ))
        else:
            raise ValueError(f"unsupported source kind for {work_id}")
    return {
        "schema_version": "1.0",
        "dataset_id": "zhouyi-ai.upstream-classical-gold-candidates-v1",
        "status": "candidate_acquisition_only",
        "policy": {
            "upstream_text_is_gold": False,
            "gold_admitted": False,
            "training_eligible": False,
            "m1_ingest_only_for_cc0_declared_candidate_text": True,
            "cinaclassics_rights_pending_is_quarantined_and_not_m1_ingested": True,
            "muyen_cc_by_nc_sa_is_quarantined_and_not_m1_ingested": True,
            "require_edition_textual_layer_and_rights_review": True,
            "require_existing_m1_m2_m19_m62_admission_path": True,
            "never_promote_without_independent_review_and_adjudication": True,
        },
        "upstream_revisions": {
            "gujilab_chinese_classical_corpus": GUJILAB_COMMIT,
            "cinagroup_cinaclassics": CINACLASSICS_COMMIT,
            "muyen_decoding_iching": MUYEN_COMMIT,
        },
        "works": works,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(".cache/upstream-classical-gold"),
    )
    parser.add_argument(
        "--m1-db", type=Path,
        default=Path(".cache/upstream-classical-gold/m1-evidence.sqlite3"),
    )
    parser.add_argument(
        "--skip-m1", action="store_true",
        help="Stage source files only; do not write candidate text into M1.",
    )
    parser.add_argument(
        "--only", nargs="*", choices=sorted(WORK_SOURCES),
        help="Optional subset of work IDs; defaults to all 15 candidates.",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ingestor = None
    if not args.skip_m1:
        args.m1_db.parent.mkdir(parents=True, exist_ok=True)
        ingestor = SQLiteEvidenceIngestor(args.m1_db)
    manifest = build_candidate_manifest(
        args.output_dir,
        include_work_ids=set(args.only) if args.only else None,
        ingestor=ingestor,
    )
    manifest_path = args.output_dir / "candidate_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    counts = {}
    for work in manifest["works"]:
        counts[work["status"]] = counts.get(work["status"], 0) + 1
    print(json.dumps({
        "manifest": str(manifest_path),
        "works": len(manifest["works"]),
        "statuses": counts,
        "gold_admitted": 0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
