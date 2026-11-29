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
from collections import Counter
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
ECT_KRP_COMMIT = "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"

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
ECT_KRP_BASE = (
    "https://raw.githubusercontent.com/direct-phonology/ect-krp/"
    + ECT_KRP_COMMIT + "/jsonl/"
)

# One source file per work where the upstream corpus already provides it.
# The exact CINA Markdown bytes are quarantined pending a rights assessment.
WORK_SOURCES = {
    "zhouyi_jing": {
        "title": "周易经", "kind": "gujilab_json",
        "path": "output/wujing/zhouyi.json",
        "layer_status": "mixed_base_and_commentarial_layers; merged_and_duplicate_hexagram_records_detected; edition_witness_metadata_missing",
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
    "zhongyong": {
        "title": "中庸", "kind": "gujilab_json",
        "path": "output/sishu/zhongyong.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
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
        "title": "荀子", "kind": "ect_krp_jsonl",
        "path": "KR3a0002.jsonl",
        "series_id": "KR3a0002",
        "layer_status": "received Xunzi corpus; source preprocessing removes paratext, but inline Yang Liang annotation traces require review",
    },
    "laozi": {
        "title": "老子（道德经通行本）", "kind": "ect_krp_jsonl",
        "path": "KR5c0057.jsonl",
        "series_id": "KR5c0057",
        "layer_status": "received Dao De Jing text; keep distinct from the separately available Mawangdui B witness",
    },
    "zhuangzi": {
        "title": "庄子", "kind": "ect_krp_jsonl",
        "path": "KR5c0126.jsonl",
        "series_id": "KR5c0126",
        "layer_status": "received Zhuangzi text; inner/outer/miscellaneous chapter boundaries represented by upstream records",
    },
    "mozi": {
        "title": "墨子", "kind": "ect_krp_jsonl",
        "path": "KR3j0002.jsonl",
        "series_id": "KR3j0002",
        "layer_status": "received Mozi text; chapter/juan boundaries represented by upstream records",
    },
    "hanfeizi": {
        "title": "韩非子", "kind": "ect_krp_jsonl",
        "path": "KR3c0005.jsonl",
        "series_id": "KR3c0005",
        "layer_status": "received Han Feizi text; chapter/juan boundaries represented by upstream records",
    },
    "guan_zi": {
        "title": "管子", "kind": "ect_krp_jsonl",
        "path": "KR3c0001.jsonl",
        "series_id": "KR3c0001",
        "layer_status": "received Guanzi text; chapter/juan boundaries represented by upstream records",
    },
    "lvshi_chunqiu": {
        "title": "吕氏春秋", "kind": "ect_krp_jsonl",
        "path": "KR3j0009.jsonl",
        "series_id": "KR3j0009",
        "layer_status": "received Lüshi Chunqiu text; twelve ji and other chapter boundaries represented by upstream records",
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


def parse_ect_krp_jsonl(raw: bytes, expected_series: str) -> list[dict]:
    """Validate pinned Early Chinese Text Corpus JSONL without rewriting text."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("ECT-KRP source must be valid UTF-8 JSONL") from exc
    checked = []
    seen_ids = set()
    for line_number, line in enumerate(decoded.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ECT-KRP line {line_number} is invalid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"ECT-KRP line {line_number} must be an object")
        record_id, series, content = record.get("id"), record.get("series"), record.get("text")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"ECT-KRP line {line_number} has no stable id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate ECT-KRP record id: {record_id}")
        if series != expected_series or not record_id.startswith(expected_series + "_"):
            raise ValueError(f"ECT-KRP record {record_id} belongs to an unexpected series")
        if not isinstance(content, str) or not content:
            raise ValueError(f"ECT-KRP record {record_id} has no source text")
        seen_ids.add(record_id)
        checked.append(record)
    if not checked:
        raise ValueError("ECT-KRP source contains no records")
    return checked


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


HEXAGRAM_NAMES = (
    "乾", "坤", "屯", "蒙", "需", "讼", "师", "比", "小畜", "履", "泰", "否",
    "同人", "大有", "谦", "豫", "随", "蛊", "临", "观", "噬嗑", "贲", "剥", "复",
    "无妄", "大畜", "颐", "大过", "坎", "离", "咸", "恒", "遁", "大壮", "晋", "明夷",
    "家人", "睽", "蹇", "解", "损", "益", "夬", "姤", "萃", "升", "困", "井",
    "革", "鼎", "震", "艮", "渐", "归妹", "丰", "旅", "巽", "兑", "涣", "节",
    "中孚", "小过", "既济", "未济",
)
TEN_WING_TITLES = (
    "彖传上", "彖传下", "象传上", "象传下", "文言",
    "系辞上", "系辞下", "说卦", "序卦", "杂卦",
)
_BRACKETED_HEXAGRAM = re.compile(r"^\s*《([^》]{1,3})》\s*[：:]")
_PLAIN_HEXAGRAM = re.compile(
    r"^\s*(乾|坤|屯|蒙|需|讼|师|比|小畜|履|泰|否|同人|大有|谦|豫|随|蛊|临|观|"
    r"噬嗑|贲|剥|复|无妄|大畜|颐|大过|坎|离|咸|恒|遁|大壮|晋|明夷|家人|睽|"
    r"蹇|解|损|益|夬|姤|萃|升|困|井|革|鼎|震|艮|渐|归妹|丰|旅|巽|兑|涣|"
    r"节|中孚|小过|既济|未济|遯)\s*[：:]"
)
_CHAPTER_TITLE = re.compile(r"^\s*\d+[.．、]\s*([^\s（(]+)")


def audit_zhouyi_source_records(records: list[dict]) -> dict:
    """Audit record boundaries, hexagram coverage, Ten-Wing layering and witness metadata."""
    occurrences: list[tuple[str, str]] = []
    merged_records = []
    metadata_mismatches = []
    explicit_wings = set()
    markers = {"彖": 0, "象": 0, "文言": 0}
    edition_fields = {
        "edition", "edition_id", "witness", "witness_id",
        "page_locator", "page", "source_url", "imprint",
    }
    present_fields = set()
    for record in records:
        record_id = record.get("id", "")
        content = record.get("content", "")
        chapter = str(record.get("chapter", ""))
        chapter_match = _CHAPTER_TITLE.match(chapter)
        metadata_title = chapter_match.group(1) if chapter_match else chapter.strip() or None
        if metadata_title in TEN_WING_TITLES:
            explicit_wings.add(metadata_title)
        titles = []
        for line in content.splitlines():
            match = _BRACKETED_HEXAGRAM.match(line)
            if match:
                title = match.group(1)
                if title == "习坎":
                    title = "坎"
                elif title == "遯":
                    title = "遁"
                if title in HEXAGRAM_NAMES:
                    titles.append(title)
                continue
            match = _PLAIN_HEXAGRAM.match(line)
            if match:
                title = match.group(1)
                titles.append("遁" if title == "遯" else title)
        occurrences.extend((title, record_id) for title in titles)
        if len(titles) > 1:
            merged_records.append({
                "record_id": record_id,
                "metadata_chapter": metadata_title,
                "embedded_hexagrams": titles,
            })
        if metadata_title in HEXAGRAM_NAMES and titles and titles[0] != metadata_title:
            metadata_mismatches.append({
                "record_id": record_id,
                "metadata_chapter": metadata_title,
                "first_embedded_hexagram": titles[0],
            })
        for key in edition_fields:
            if record.get(key) not in (None, ""):
                present_fields.add(key)
        for marker in markers:
            markers[marker] += len(re.findall(rf"《{marker}》曰", content))
    counts = Counter(title for title, _ in occurrences)
    duplicates = {
        title: [record_id for found, record_id in occurrences if found == title]
        for title, count in counts.items() if count > 1
    }
    found = set(counts)
    missing = [title for title in HEXAGRAM_NAMES if title not in found]
    missing_wings = [title for title in TEN_WING_TITLES if title not in explicit_wings]
    return {
        "status": (
            "requires_record_repair_and_witness_review"
            if duplicates or merged_records or metadata_mismatches or missing
            or edition_fields - present_fields
            else "candidate_requires_independent_human_review"
        ),
        "record_count": len(records),
        "hexagram_title_occurrences": len(occurrences),
        "unique_hexagrams": len(found),
        "missing_hexagrams": missing,
        "duplicate_hexagrams": duplicates,
        "merged_records": merged_records,
        "metadata_mismatches": metadata_mismatches,
        "explicit_ten_wing_chapters": sorted(explicit_wings),
        "ten_wing_titles_not_separate": missing_wings,
        "embedded_wing_markers": markers,
        "missing_edition_witness_fields": sorted(edition_fields - present_fields),
        "gold_admitted": False,
        "training_eligible": False,
    }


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
            # Preserve upstream metadata for later provenance review without
            # promoting upstream assertions to verified edition/authorship facts.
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
    result = {
        "work_id": work_id,
        "title": spec["title"],
        "source_family": "gujilab",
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
    if work_id == "zhouyi_jing":
        result["source_quality_audit"] = audit_zhouyi_source_records(records)
    return result


def _ect_krp_url(path: str) -> str:
    return ECT_KRP_BASE + quote(path, safe="/")


def stage_ect_krp_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Stage a cleaned, CC BY-SA 4.0 Kanseki-derived text as an M1 candidate."""
    url = _ect_krp_url(spec["path"])
    raw = fetcher(url)
    records = parse_ect_krp_jsonl(raw, spec["series_id"])
    raw_digest = sha256_bytes(raw)
    raw_dir = output_dir / "upstream_raw" / "ect_krp"
    text_dir = output_dir / "candidate_text" / "ect_krp" / work_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / Path(spec["path"]).name
    raw_path.write_bytes(raw)
    artifacts = []
    for record in records:
        text = record["text"]
        text_bytes = text.encode("utf-8")
        text_digest = sha256_bytes(text_bytes)
        record_key = _safe_component(record["id"])
        text_path = text_dir / f"{record_key}-{text_digest[:12]}.txt"
        text_path.write_bytes(text_bytes)
        document_id = (
            f"upstream-candidate:ect-krp:{work_id}:"
            f"{record_key}:{text_digest[:16]}"
        )
        if ingestor is not None:
            ingestor.ingest(
                document_id,
                f"{url}#record={record['id']}",
                io.BytesIO(text_bytes),
            )
        artifacts.append({
            "upstream_record_id": record["id"],
            "upstream_series_id": record["series"],
            "text_path": str(text_path),
            "text_sha256": text_digest,
            "utf8_bytes": len(text_bytes),
            "m1_document_id": document_id if ingestor is not None else None,
            "gold_admitted": False,
        })
    return {
        "work_id": work_id,
        "title": spec["title"],
        "source_family": "ect_krp",
        "status": "upstream_candidate_requires_review",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": ECT_KRP_COMMIT,
        "upstream_raw_path": str(raw_path),
        "upstream_raw_sha256": raw_digest,
        "upstream_license_declaration": "CC BY-SA 4.0 (ECT-KRP README and LICENSE)",
        "upstream_attribution": [
            "Early Chinese Texts from the Kanseki Repository (direct-phonology/ect-krp)",
            "Kanseki Repository (kanripo)",
        ],
        "upstream_processing_note": (
            "Upstream says it removes paratext, punctuation, whitespace and non-Chinese "
            "characters. This is a candidate transcription, not proof that every inline "
            "annotation or textual-layer issue has been resolved."
        ),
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
        elif spec["kind"] == "ect_krp_jsonl":
            works.append(stage_ect_krp_work(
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
            "m1_ingest_for_cc0_or_cc_by_sa_declared_candidate_text": True,
            "ect_krp_cc_by_sa_requires_attribution_and_share_alike": True,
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
            "ect_krp": ECT_KRP_COMMIT,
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
        help="Optional subset of work IDs; defaults to all 16 candidates.",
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
