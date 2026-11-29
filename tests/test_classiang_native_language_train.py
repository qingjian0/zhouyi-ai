import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import encode_utf8_bytes
    from prototype.classiang_native_language_train import (
        collate_token_windows, iter_token_windows,
    )


@unittest.skipIf(torch is None, "install the optional model extra to run native language tests")
class NativeLanguageTrainingTests(unittest.TestCase):
    def test_overlapping_windows_preserve_every_next_byte_target(self):
        text = "先天为本，后天为用。类象关系"
        ids = encode_utf8_bytes(text)
        windows = list(iter_token_windows(text, max_seq_len=7))
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(2 <= len(row) <= 7 for row in windows))
        pairs = [pair for row in windows for pair in zip(row[:-1], row[1:])]
        self.assertEqual(pairs, list(zip(ids[:-1], ids[1:])))

    def test_batch_padding_is_only_at_the_end(self):
        batch = collate_token_windows([[1, 4, 5], [1, 6]])
        self.assertEqual(batch.tolist(), [[1, 4, 5], [1, 6, 0]])

    def test_empty_text_and_single_token_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            list(iter_token_windows("", max_seq_len=8))
        with self.assertRaisesRegex(ValueError, "at least two"):
            collate_token_windows([[1]])


if __name__ == "__main__":
    unittest.main()
