"""Reproducibly acquire M67 page-image derivatives for AI-assisted source verification.

This utility downloads only the two already-registered Commons page derivatives.
It does not OCR, transcribe, assign folio/column locators, ingest M1/M2 evidence,
create reviews, or admit Gold. Page images remain optional AI-review witnesses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.request import Request, urlopen


FILE_STEM = (
    "Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu"
)
THUMB_BASE = (
    "https://thumb.wikimedia.org/wikipedia/commons/thumb/d/d2/"
)
ALLOWED_PAGES = (9, 10)
MAX_PAGE_IMAGE_BYTES = 20 * 1024 * 1024
PARENT_DJVU_SHA1_METADATA = "fc08090cca7b480ca657a82c6697ce7cd1f055f0"


def page_image_url(page_number: int) -> str:
    """Return the fixed 1920px Commons derivative URL for a registered page."""
    if page_number not in ALLOWED_PAGES:
        raise ValueError(
            f"Unsupported M67 page {page_number}; allowed pages: {ALLOWED_PAGES}"
        )
    return (
        f"{THUMB_BASE}{FILE_STEM}/"
        f"page{page_number}-1920px-{FILE_STEM}.jpg"
    )


def _read_jpeg(page_number: int, opener: Callable = urlopen) -> tuple[bytes, str]:
    url = page_image_url(page_number)
    request = Request(
        url,
        headers={
            "User-Agent": (
                "zhouyi-ai-m67-source-audit/1.0 "
                "(https://github.com/qingjian0/zhouyi-ai)"
            )
        },
    )
    with opener(request, timeout=45) as response:
        payload = response.read(MAX_PAGE_IMAGE_BYTES + 1)
        content_type = response.headers.get_content_type()

    if len(payload) > MAX_PAGE_IMAGE_BYTES:
        raise ValueError(
            f"Page {page_number} image exceeds {MAX_PAGE_IMAGE_BYTES} byte limit"
        )
    if content_type != "image/jpeg":
        raise ValueError(
            f"Expected image/jpeg for page {page_number}, got {content_type!r}"
        )
    if len(payload) < 4 or not payload.startswith(b"\xff\xd8") or not payload.endswith(b"\xff\xd9"):
        raise ValueError(f"Page {page_number} response is not a complete JPEG")
    return payload, url


def download_page(
    page_number: int,
    output_dir: Path,
    opener: Callable = urlopen,
) -> dict:
    """Download and hash one page derivative; return an evidence metadata row."""
    payload, url = _read_jpeg(page_number, opener=opener)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"m67-sibu-congkan-djvu-page-{page_number}-1920px.jpg"
    target = output_dir / filename
    target.write_bytes(payload)

    return {
        "digital_page_number": page_number,
        "page_numbering_system": (
            "Wikisource DJVU page URL suffix; not an original printed folio number"
        ),
        "source_uri": url,
        "local_file": filename,
        "content_type": "image/jpeg",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "parent_djvu_commons_sha1_metadata_only": PARENT_DJVU_SHA1_METADATA,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_leaf_locator_verified": False,
        "djvu_zero_based_page_index_verified": False,
        "column_mapping_status": "not_mapped",
        "transcription_status": "not_started",
        "ai_review_status": "not_reviewed",
        "m1_ingestion_status": "not_ingested",
        "m2_gold_spans": 0,
        "gold_admitted": False,
        "training_eligible": False,
    }


def build_manifest(rows: list[dict]) -> dict:
    return {
        "schema_version": "m67-scan-page-acquisition-v1",
        "manifest_id": "zhouyi-ai.m67.sibu-congkan.page-9-10.acquisition.v1",
        "work_id": "zhouyi_jing",
        "source_id": "sibu_congkan_chu_bian_zhouyi_volumes_1_2",
        "purpose": "optional AI-assisted character-level transcription verification witness only",
        "model_input": False,
        "training_input": False,
        "ai_review_input_allowed": True,
        "ocr_performed": False,
        "wikisource_transcription_reused": False,
        "rights_boundary": (
            "Commons marks the mechanical scan object PD-scan/PDM; this metadata "
            "does not clear rights for a transcription or other digital text."
        ),
        "pages": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/m67/scan_pages"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/m67/scan_page_acquisition_run_v1.json"),
    )
    parser.add_argument(
        "--pages",
        type=int,
        nargs="+",
        default=list(ALLOWED_PAGES),
        choices=ALLOWED_PAGES,
    )
    args = parser.parse_args(argv)

    rows = [
        download_page(page_number, args.output_dir)
        for page_number in args.pages
    ]
    manifest = build_manifest(rows)
    if args.manifest.name == "scan_page_acquisition_manifest_v1.json" and args.manifest.exists():
        raise SystemExit("Refusing to overwrite the pinned acquisition manifest; write a run manifest instead.")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "downloaded_pages": [row["digital_page_number"] for row in rows],
                "sha256": {
                    str(row["digital_page_number"]): row["sha256"]
                    for row in rows
                },
                "gold_admitted": False,
                "training_eligible": False,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
