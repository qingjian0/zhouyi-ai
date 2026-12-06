"""Audit and segment explicit markers in the pinned ECT-KRP Zhouyi text.

The source is immutable. All offsets are within the decoded JSONL text field,
not the serialized JSONL blob. Candidate labels are not Gold or training labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SOURCE_REPOSITORY = "direct-phonology/ect-krp"
SOURCE_COMMIT = "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
SOURCE_PATH = "jsonl/KR1a0001.jsonl"
SOURCE_BLOB_SHA1 = "f21bd5ab1edadc61ab4a9eb1c6b2953c99e1bece"
TRIGRAMS = set("乾坤震巽坎離艮兌")
MARKERS = (
    ("彖曰", "tuan_marker_delimited_commentary_candidate"),
    ("象曰", "xiang_marker_delimited_commentary_candidate"),
    ("文言曰", "wenyan_marker_delimited_commentary_candidate"),
)
TEN_WINGS = {
    65: ("xi_ci_shang", "繫辭上傳", "天尊地卑乾坤定矣"),
    66: ("xi_ci_xia", "繫辭下傳", "八卦成列象在其中矣"),
    67: ("shuo_gua", "說卦傳", "昔者聖人之作易也"),
    68: ("xu_gua", "序卦傳", "有天地然後萬物生焉"),
    69: ("za_gua", "雜卦傳", "乾剛坤柔比樂師憂"),
}


def git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def utf8_prefix_lengths(characters: list[str]) -> list[int]:
    offsets = [0]
    total = 0
    for character in characters:
        total += len(character.encode("utf-8"))
        offsets.append(total)
    return offsets


def split_explicit_marker_segments(text: str) -> list[dict[str, Any]]:
    """Return contiguous half-open ranges in decoded-field codepoint coordinates."""
    characters = list(text)
    hits: list[tuple[int, str, str]] = []
    index = 0
    marker_chars = [(marker, role, list(marker)) for marker, role in MARKERS]
    while index < len(characters):
        matched = None
        for marker, role, pattern in marker_chars:
            if characters[index:index + len(pattern)] == pattern:
                matched = (marker, role, len(pattern))
                break
        if matched is None:
            index += 1
            continue
        marker, role, marker_length = matched
        hits.append((index, marker, role))
        index += marker_length

    boundaries: list[tuple[int, str | None, str]] = [(0, None, "pre_commentary_marker_text_candidate")]
    boundaries.extend((position, marker, role) for position, marker, role in hits)
    segments: list[dict[str, Any]] = []
    for ordinal, (start, marker, role) in enumerate(boundaries, 1):
        end = boundaries[ordinal][0] if ordinal < len(boundaries) else len(characters)
        if end <= start:
            raise ValueError("empty or overlapping marker segment")
        segments.append({
            "segment_ordinal": ordinal,
            "candidate_layer": role,
            "boundary_marker": marker,
            "codepoint_start": start,
            "codepoint_end": end,
            "text_codepoint_count": end - start,
        })
    return segments


def build_zhouyi_ect_structure(
    raw: bytes,
    *,
    expected_blob_sha1: str = SOURCE_BLOB_SHA1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    actual_blob = git_blob_sha1(raw)
    if actual_blob != expected_blob_sha1:
        raise ValueError(f"pinned Git blob SHA-1 mismatch: expected {expected_blob_sha1}, got {actual_blob}")
    text = raw.decode("utf-8", errors="strict")
    source_records: list[tuple[int, dict[str, Any]]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict) or not isinstance(value.get("text"), str):
            raise ValueError(f"line {line_number}: expected a JSON object with string text")
        source_records.append((line_number, value))
    if len(source_records) != 69:
        raise ValueError(f"expected 69 source records; found {len(source_records)}")

    structures: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    marker_counts = {marker: 0 for marker, _ in MARKERS}
    anomalies: list[dict[str, Any]] = []

    for ordinal, (line_number, row) in enumerate(source_records, 1):
        source_record_id = str(row.get("id") or f"KR1a0001_{ordinal:03d}")
        value = row["text"]
        characters = list(value)
        byte_prefix = utf8_prefix_lengths(characters)
        common = {
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "path": SOURCE_PATH,
            "blob_sha": actual_blob,
            "record_locator": {"type": "jsonl_line", "line": line_number},
            "unit_locator": {"type": "jsonl_field", "line": line_number, "field_pointer": "/text"},
        }
        structure: dict[str, Any] = {
            "schema_version": "1.0.0",
            "work_id": "zhouyi_jing",
            "source_record_id": source_record_id,
            "record_ordinal": ordinal,
            "source": common,
            "decoded_field_codepoint_count": len(characters),
            "decoded_field_utf8_byte_length": byte_prefix[-1],
            "source_file_byte_offsets": None,
            "admission": {"gold_status": "not_reviewed", "training_eligible": False},
        }

        if ordinal <= 64:
            expected_symbol = chr(0x4DC0 + ordinal - 1)
            positions = [i for i, character in enumerate(characters) if character == expected_symbol]
            if len(positions) != 1:
                raise ValueError(f"{source_record_id}: expected hexagram symbol {expected_symbol} exactly once")
            symbol_position = positions[0]
            prefix_anomaly = None
            if symbol_position == 0:
                if len([c for c in characters if 0x4DC0 <= ord(c) <= 0x4DFF]) != 1:
                    raise ValueError(f"{source_record_id}: unexpected extra hexagram symbol")
            elif (
                symbol_position == 2
                and characters[1] == "）"
                and 0x4DC0 <= ord(characters[0]) <= 0x4DFF
                and [c for c in characters if 0x4DC0 <= ord(c) <= 0x4DFF] == [characters[0], expected_symbol]
            ):
                prefix_anomaly = {
                    "kind": "unexpected_leading_hexagram_symbol",
                    "leading_symbol": characters[0],
                    "separator": characters[1],
                    "expected_symbol": expected_symbol,
                    "expected_symbol_codepoint_position": symbol_position,
                    "handling": "preserved_without_source_text_correction",
                }
                anomalies.append({"source_record_id": source_record_id, **prefix_anomaly})
            else:
                raise ValueError(f"{source_record_id}: unexpected symbol position or prefix form")

            remainder = characters[symbol_position + 1:]
            if len(remainder) < 5 or remainder[0] not in TRIGRAMS or remainder[1] != "下" or remainder[2] not in TRIGRAMS or remainder[3] != "上":
                raise ValueError(f"{source_record_id}: expected explicit lower/upper trigram prefix")
            lower_trigram, upper_trigram = remainder[0], remainder[2]
            tuan_count = value.count("彖曰")
            xiang_count = value.count("象曰")
            wenyan_count = value.count("文言曰")
            if tuan_count != 1 or xiang_count < 1:
                raise ValueError(f"{source_record_id}: expected one 彖曰 and at least one 象曰 marker")
            if wenyan_count > 1:
                raise ValueError(f"{source_record_id}: unexpected repeated 文言曰 marker")
            for marker, _ in MARKERS:
                marker_counts[marker] += value.count(marker)
            structure.update({
                "record_type": "hexagram_entry_candidate",
                "hexagram_sequence": ordinal,
                "hexagram_symbol_candidate": expected_symbol,
                "hexagram_symbol_codepoint": f"U+{ord(expected_symbol):04X}",
                "hexagram_symbol_codepoint_position": symbol_position,
                "lower_trigram_candidate": lower_trigram,
                "upper_trigram_candidate": upper_trigram,
                "leading_symbol_anomaly": prefix_anomaly,
                "explicit_marker_counts": {"彖曰": tuan_count, "象曰": xiang_count, "文言曰": wenyan_count},
                "structure_status": "sequence_and_prefix_verified" if prefix_anomaly is None else "sequence_verified_with_source_prefix_anomaly",
            })
            local_segments = split_explicit_marker_segments(value)
        else:
            wing = TEN_WINGS.get(ordinal)
            if wing is None:
                raise ValueError(f"{source_record_id}: missing expected Ten Wings mapping")
            key, title, prefix = wing
            if not value.startswith(prefix):
                raise ValueError(f"{source_record_id}: Ten Wings opening signature mismatch")
            structure.update({
                "record_type": "ten_wings_chapter_candidate",
                "ten_wings_key_candidate": key,
                "chapter_title_candidate": title,
                "opening_signature": prefix,
                "structure_status": "opening_signature_match",
            })
            local_segments = [{
                "segment_ordinal": 1,
                "candidate_layer": "ten_wings_chapter_text_candidate",
                "boundary_marker": None,
                "codepoint_start": 0,
                "codepoint_end": len(characters),
                "text_codepoint_count": len(characters),
            }]

        structures.append(structure)
        for local in local_segments:
            start, end = local["codepoint_start"], local["codepoint_end"]
            segment_id = f"{source_record_id}:seg:{local['segment_ordinal']:02d}"
            segments.append({
                "schema_version": "1.0.0",
                "segment_id": segment_id,
                "work_id": "zhouyi_jing",
                "source_record_id": source_record_id,
                "record_ordinal": ordinal,
                "segment_ordinal": local["segment_ordinal"],
                "source": common,
                "candidate_layer": local["candidate_layer"],
                "boundary_marker": local["boundary_marker"],
                "offset_space": "decoded_field_utf8",
                "range_convention": "half_open",
                "decoded_field_codepoint_start": start,
                "decoded_field_codepoint_end": end,
                "decoded_field_utf8_byte_start": byte_prefix[start],
                "decoded_field_utf8_byte_end": byte_prefix[end],
                "decoded_field_utf8_byte_length": byte_prefix[end] - byte_prefix[start],
                "source_file_byte_offsets": None,
                "attribution": "unassigned",
                "admission": {"gold_status": "not_reviewed", "training_eligible": False},
            })

    unique_symbols = {item["hexagram_symbol_candidate"] for item in structures if item["record_type"] == "hexagram_entry_candidate"}
    if len(unique_symbols) != 64:
        raise ValueError(f"expected 64 unique hexagram symbols; found {len(unique_symbols)}")
    report = {
        "schema_version": "1.0.0",
        "report_id": "zhouyi-ai.ect-kr1a0001-marker-segmentation-v1",
        "source": {
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "path": SOURCE_PATH,
            "blob_sha": actual_blob,
            "source_records": len(source_records),
        },
        "summary": {
            "hexagram_entry_candidates": 64,
            "ten_wings_chapter_candidates": 5,
            "explicit_marker_segments": len(segments),
            "unique_hexagram_symbols": len(unique_symbols),
            "leading_symbol_anomaly_count": len(anomalies),
            "decoded_field_marker_counts": marker_counts,
            "candidate_layer_counts": {
                role: sum(1 for segment in segments if segment["candidate_layer"] == role)
                for role in sorted({segment["candidate_layer"] for segment in segments})
            },
            "source_file_byte_offsets_calculated": False,
            "gold_admitted": 0,
            "training_eligible": 0,
        },
        "anomalies": anomalies,
        "policy": {
            "source_text_copied": False,
            "source_text_modified": False,
            "commentary_attribution_assigned": False,
            "source_file_byte_offsets_claimed": False,
            "gold_admitted": False,
            "training_eligible": False,
        },
    }
    return structures, segments, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", required=True, type=Path)
    parser.add_argument("--output-records", required=True, type=Path)
    parser.add_argument("--output-segments", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    args = parser.parse_args()
    structures, segments, report = build_zhouyi_ect_structure(args.source_file.read_bytes())
    for path in (args.output_records, args.output_segments, args.output_report):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output_records.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in structures),
        encoding="utf-8",
    )
    args.output_segments.write_text(
        "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in segments),
        encoding="utf-8",
    )
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
