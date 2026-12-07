import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_unicode_prompt_sensitivity_audit import _jsd


@unittest.skipIf(torch is None, "PyTorch is installed by the focused Unicode model workflow")
class UnicodePromptSensitivityAuditTests(unittest.TestCase):
    def test_jsd_is_zero_for_identical_distributions(self):
        distribution = torch.tensor([0.1, 0.2, 0.7])
        self.assertAlmostEqual(_jsd(distribution, distribution), 0.0, places=7)

    def test_jsd_is_symmetric_and_positive_for_distinct_distributions(self):
        left = torch.tensor([0.9, 0.1, 0.0])
        right = torch.tensor([0.0, 0.2, 0.8])
        forward = _jsd(left, right)
        reverse = _jsd(right, left)
        self.assertGreater(forward, 0.0)
        self.assertAlmostEqual(forward, reverse, places=7)

    def test_jsd_handles_unnormalized_nonnegative_inputs(self):
        self.assertAlmostEqual(
            _jsd(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 6.0])),
            0.0, places=7,
        )


if ( __name__ == "__main__" ):
    unittest.main()
