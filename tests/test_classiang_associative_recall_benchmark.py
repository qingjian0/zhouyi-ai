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
        recall_write_mask,
        _state_elements,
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

    def test_repeated_key_episode_targets_latest_write(self):
        inputs, targets = make_recall_batch(
            128, 12, generator=torch.Generator().manual_seed(404),
            repeated_keys=True,
        )
        has_duplicate = False
        for row in range(inputs.shape[0]):
            key_ids = inputs[row, :-1, 2:2 + KEYS].argmax(dim=-1)
            query_key = int(inputs[row, -1, 2:2 + KEYS].argmax().item())
            matching = torch.nonzero(key_ids == query_key, as_tuple=False).flatten()
            last_position = int(matching[-1].item())
            observed_value = int(inputs[row, last_position, 2 + KEYS:].argmax().item())
            self.assertEqual(observed_value, int(targets[row].item()))
            if len(set(key_ids.tolist())) < len(key_ids):
                has_duplicate = True
        self.assertTrue(has_duplicate, "fixture should include at least one repeated key")

    def test_query_marker_is_excluded_from_write_mask(self):
        inputs, _targets = make_recall_batch(
            16, 6, generator=torch.Generator().manual_seed(515),
        )
        mask = recall_write_mask(inputs)
        self.assertEqual(tuple(mask.shape), tuple(inputs.shape[:2]))
        self.assertTrue(bool(mask[:, :-1].all()))
        self.assertFalse(bool(mask[:, -1].any()))

    def test_same_seed_reproduces_identical_batch(self):
        left, left_targets = make_recall_batch(
            8, 4, generator=torch.Generator().manual_seed(202),
        )
        right, right_targets = make_recall_batch(
            8, 4, generator=torch.Generator().manual_seed(202),
        )
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(left_targets, right_targets)

    def test_recurrent_state_accounting_distinguishes_normalizer(self):
        self.assertEqual(_state_elements("dual_timescale"), 2 * KEYS * VALUES + KEYS)
        self.assertEqual(_state_elements("integral_delta"), 2 * KEYS * VALUES)
        self.assertEqual(_state_elements("gdn2"), KEYS * VALUES)
        self.assertEqual(_state_elements("integral_gdn2"), 2 * KEYS * VALUES)


    def test_invalid_write_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "write_count"):
            make_recall_batch(
                4, KEYS + 1, generator=torch.Generator().manual_seed(303),
            )


if __name__ == "__main__":
    unittest.main()
