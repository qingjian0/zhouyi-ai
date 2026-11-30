from __future__ import annotations

import hashlib
from email.message import Message
from pathlib import Path

import pytest

from prototype.m67_scan_acquisition import (
    ALLOWED_PAGES,
    build_manifest,
    download_page,
    page_image_url,
)


class FakeResponse:
    def __init__(self, payload: bytes, content_type: str = "image/jpeg"):
        self.payload = payload
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.payload


def test_page_image_urls_are_fixed_to_registered_pages():
    assert page_image_url(9).endswith(
        "/page9-1920px-Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu.jpg"
    )
    assert page_image_url(10).endswith(
        "/page10-1920px-Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu.jpg"
    )
    with pytest.raises(ValueError):
        page_image_url(11)


def test_download_page_writes_bytes_and_records_sha256(tmp_path: Path):
    payload = b"\xff\xd8minimal-jpeg-payload\xff\xd9"

    def opener(_request, timeout):
        assert timeout == 45
        return FakeResponse(payload)

    row = download_page(9, tmp_path, opener=opener)
    saved = tmp_path / row["local_file"]

    assert saved.read_bytes() == payload
    assert row["size_bytes"] == len(payload)
    assert row["sha256"] == hashlib.sha256(payload).hexdigest()
    assert row["original_leaf_locator_verified"] is False
    assert row["gold_admitted"] is False
    assert row["training_eligible"] is False


def test_download_page_rejects_non_jpeg_response(tmp_path: Path):
    def opener(_request, timeout):
        return FakeResponse(b"not-an-image", content_type="text/html")

    with pytest.raises(ValueError, match="Expected image/jpeg"):
        download_page(10, tmp_path, opener=opener)


def test_download_page_rejects_truncated_jpeg(tmp_path: Path):
    def opener(_request, timeout):
        return FakeResponse(b"\xff\xd8truncated")

    with pytest.raises(ValueError, match="complete JPEG"):
        download_page(10, tmp_path, opener=opener)


def test_manifest_keeps_images_out_of_model_input():
    manifest = build_manifest([])
    assert manifest["model_input"] is False
    assert manifest["ocr_performed"] is False
    assert manifest["wikisource_transcription_reused"] is False
