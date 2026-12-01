from __future__ import annotations

import hashlib
import unittest
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prototype.m67_scan_acquisition import (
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

    def read(self, size: int = -1):
        return self.payload if size < 0 else self.payload[:size]


class M67ScanAcquisitionTests(unittest.TestCase):
    def test_page_image_urls_are_fixed_to_registered_pages(self):
        self.assertTrue(page_image_url(9).endswith(
            "/page9-1920px-Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu.jpg"
        ))
        self.assertTrue(page_image_url(10).endswith(
            "/page10-1920px-Sibu_Congkan0001-%E7%8E%8B%E5%BC%BC-%E5%91%A8%E6%98%93-2-1.djvu.jpg"
        ))
        with self.assertRaises(ValueError):
            page_image_url(11)

    def test_download_page_writes_bytes_and_records_sha256(self):
        payload = bytes([0xFF, 0xD8]) + b"minimal-jpeg-payload" + bytes([0xFF, 0xD9])

        def opener(_request, timeout):
            self.assertEqual(timeout, 45)
            return FakeResponse(payload)

        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            row = download_page(9, output_dir, opener=opener)
            saved = output_dir / row["local_file"]
            self.assertEqual(saved.read_bytes(), payload)
        self.assertEqual(row["size_bytes"], len(payload))
        self.assertEqual(row["sha256"], hashlib.sha256(payload).hexdigest())
        self.assertFalse(row["original_leaf_locator_verified"])
        self.assertFalse(row["gold_admitted"])
        self.assertFalse(row["training_eligible"])

    def test_download_page_rejects_non_jpeg_response(self):
        def opener(_request, timeout):
            return FakeResponse(b"not-an-image", content_type="text/html")

        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Expected image/jpeg"):
                download_page(10, Path(directory), opener=opener)

    def test_download_page_rejects_truncated_jpeg(self):
        def opener(_request, timeout):
            return FakeResponse(bytes([0xFF, 0xD8]) + b"truncated")

        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "complete JPEG"):
                download_page(10, Path(directory), opener=opener)

    def test_download_page_rejects_oversized_response(self):
        with patch("prototype.m67_scan_acquisition.MAX_PAGE_IMAGE_BYTES", 32):
            def opener(_request, timeout):
                return FakeResponse(b"x" * 33)

            with TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "exceeds 32 byte limit"):
                    download_page(9, Path(directory), opener=opener)

    def test_manifest_keeps_images_out_of_training_but_allows_ai_review(self):
        manifest = build_manifest([])
        self.assertFalse(manifest["model_input"])
        self.assertFalse(manifest["training_input"])
        self.assertTrue(manifest["ai_review_input_allowed"])
        self.assertFalse(manifest["ocr_performed"])
        self.assertFalse(manifest["wikisource_transcription_reused"])


if __name__ == "__main__":
    unittest.main()
