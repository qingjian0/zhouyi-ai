import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.benchmark_classiang_content_addressable_memory import (
        INPUT_WIDTH,
        KEYS,
        VALUES,
        make_recall_batch,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class AssociativeRecallBenchmarkTests(unittest.TestCase):
    def test_batch_encodes_unique_writes_and_query_target(self):
        generator = torch.Generator().manual_seed(101)
        inputs, targets = make_recall_batch(32, 6, generator=generator)

        self.assertEqual(tuple(inputs.shape), (32, 7, INPUT_WIDTH))
        self.assertEqual(tuple(targets.shape), (32,))
        self.assertTrue(bool(torch.all(inputs[:, :-1, 0] == 1.0)))
        self.assertTrue(bool(torch.all(inputs[:, -1, 1] == 1.0)))
        self.assertTrue(bool(torch.all(inputs[:, :-1, 1] == 0.0)))
        self.assertTrue(bool(torch.all(inputs[:, -1, 0] == 0.0)))
        self.assertTrue(bool(torch.all((targets >= 0) & (targets < VALUES))))
        for row in range(inputs.shape[0]):
            key_ids = inputs[row, :-1, 2:2 + KEYS].argmax(dim=-1)
            self.assertEqual(len(set(key_ids.tolist())), 6)
            query_key = int(inputs[row, -1, 2:2 + KEYS].argmax().item())
            selected = int(torch.nonzero(key_ids == query_key, as_tuple=False)[0].item())
            observed_value = int(
                inputs[row, selected, 2 + KEYS:].argmax().item()
            )
            self.assertEqual(observed_value, int(targets[row].item()))

    def test_same_seed_reproduces_identical_batch(self):
        left, left_targets = make_recall_batch(
            8, 4, generator=torch.Generator().manual_seed(202),
        )
        right, right_targets = make_recall_batch(
            8, 4, generator=torch.Generator().manual_seed(202),
        )
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(left_targets, right_targets)

    def test_invalid_write_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "write_count"):
            make_recall_batch(
                4, KEYS + 1, generator=torch.Generator().manual_seed(303),
            )


if __name__ == "__main__":
    unittest.main()
