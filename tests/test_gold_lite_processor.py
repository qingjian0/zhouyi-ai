import unittest

from prototype.gold_lite_processor import process_records


class FakeBatchProvider:
    def __init__(self):
        self.calls = []

    def complete(self, *, payload):
        self.calls.append(payload)
        return {"records": [
            {"id": row["id"], "training_text": row["original_text"].strip(),
             "notes": []}
            for row in payload["records"]
        ]}


class GoldLiteProcessorTests(unittest.TestCase):
    def test_one_call_for_batch_and_original_is_immutable(self):
        provider = FakeBatchProvider()
        source = [{"id": "a", "work": "道德经", "source": "source-a",
                   "original_text": " 道可道，非常道。 ", "source_metadata": {"chapter": 1}}]
        output = process_records(source, provider)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(output[0]["original_text"], " 道可道，非常道。 ")
        self.assertEqual(output[0]["training_text"], "道可道，非常道。")
        self.assertEqual(output[0]["source_metadata"], {"chapter": 1})
        self.assertEqual(output[0]["processing"], "gold-lite-one-pass-ai")

    def test_splits_only_at_record_boundaries(self):
        provider = FakeBatchProvider()
        source = [{"id": str(i), "original_text": "甲" * 200} for i in range(3)]
        output = process_records(source, provider, max_chars=256)
        self.assertEqual(len(output), 3)
        self.assertEqual(len(provider.calls), 3)

    def test_rejects_missing_or_extra_ids(self):
        class BadProvider:
            def complete(self, *, payload):
                return {"records": []}
        with self.assertRaisesRegex(ValueError, "omitted or added"):
            process_records([{"id": "a", "original_text": "原文"}], BadProvider())

    def test_rejects_overlong_single_record(self):
        provider = FakeBatchProvider()
        with self.assertRaisesRegex(ValueError, "exceeds --max-chars"):
            process_records([{"id": "a", "original_text": "甲" * 300}], provider,
                            max_chars=256)


if __name__ == "__main__":
    unittest.main()
