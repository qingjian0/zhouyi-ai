import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_parameter_gradient_audit import audit_parameter_gradients


@unittest.skipIf(torch is None, "install the optional model extra")
class NativeLanguageParameterGradientAuditTests(unittest.TestCase):
    def test_current_lm_objective_exposes_disconnected_structure_heads(self):
        report = audit_parameter_gradients(seed=17)
        unused = set(report["unused_parameter_names"])
        self.assertIn("structure_projection.weight", unused)
        self.assertIn("shared_structure_classifier.weight", unused)
        self.assertIn("shared_structure_classifier.bias", unused)
        self.assertEqual(report["parameter_count"], 223119)
        self.assertEqual(report["parameter_count"] - report["parameters_with_gradient"], 4291)
        self.assertEqual(report["nonfinite_gradient_parameter_names"], [])
        self.assertGreater(report["module_summary"]["blocks"]["nonzero_grad"], 0)
        self.assertGreater(report["module_summary"]["parallel_token_heads"]["nonzero_grad"], 0)
        self.assertFalse(report["locked_test_loaded"])

    def test_audit_is_deterministic_for_fixed_seed(self):
        first = audit_parameter_gradients(seed=23)
        second = audit_parameter_gradients(seed=23)
        self.assertEqual(first["losses"], second["losses"])
        self.assertEqual(first["unused_parameter_names"], second["unused_parameter_names"])
        self.assertEqual(first["parameter_count"], second["parameter_count"])


if __name__ == "__main__":
    unittest.main()
