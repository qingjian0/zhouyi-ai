import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import NativeLanguageConfig, causal_language_loss
    from prototype.anc_omega_classiang import (
        ANCClassiangConfig,
        ANCClassiangLanguageModel,
        load_anc_classiang_checkpoint,
        save_anc_classiang_checkpoint,
    )


@unittest.skipIf(torch is None, "install the optional model extra to run ANC-Ω tests")
class ANCClassiangIntegrationTests(unittest.TestCase):
    def test_native_language_forward_backward_and_reports(self):
        torch.manual_seed(777)
        config = ANCClassiangConfig(
            native=NativeLanguageConfig(
                d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=8, dropout=0.0,
            ),
            alpha=0.35, max_iterations=24, tolerance=1e-5,
        )
        model = ANCClassiangLanguageModel(config)
        tokens = torch.tensor([[1, 65, 66, 67, 2], [1, 68, 69, 70, 2]])
        output = model(tokens)
        self.assertEqual(tuple(output["logits"].shape), (2, 5, 259))
        self.assertEqual(len(output["anc_reports"]), 1)
        self.assertEqual(len(output["anc_reports"][0]), 5)
        token_reports = output["anc_reports"][0]
        self.assertEqual(len(token_reports[0]["scales"]), 3)
        self.assertTrue(token_reports[0]["scales"][1]["updated"])
        self.assertFalse(token_reports[1]["scales"][1]["updated"])
        self.assertTrue(token_reports[4]["scales"][1]["updated"])
        self.assertFalse(token_reports[4]["scales"][2]["updated"])
        loss = causal_language_loss(output["logits"], tokens)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        transition = model.blocks[0].recurrent
        self.assertIsNotNone(transition.cells[0].input_map.weight.grad)
        self.assertTrue(torch.isfinite(transition.cells[0].input_map.weight.grad).all())
        self.assertIsNotNone(transition.scale_score.weight.grad)

    def test_rights_gated_trainer_exposes_anc_architecture(self):
        from prototype.classiang_native_language_train import main
        with self.assertRaises(SystemExit) as raised:
            main(["train", "--help"])
        self.assertEqual(raised.exception.code, 0)

    def test_checkpoint_roundtrip_preserves_anc_model(self):
        config = ANCClassiangConfig(
            native=NativeLanguageConfig(
                d_model=8, n_layers=1, num_classiang_slots=2, max_seq_len=8,
            ),
            alpha=0.3, max_iterations=12, tolerance=1e-4,
            scale_strides=(1, 2, 4),
        )
        model = ANCClassiangLanguageModel(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anc-classiang.pt"
            save_anc_classiang_checkpoint(model, path)
            loaded = load_anc_classiang_checkpoint(path)
        self.assertEqual(loaded.model_type, model.model_type)
        self.assertEqual(loaded.parameter_count(), model.parameter_count())
        self.assertEqual(loaded.anc_config.alpha, config.alpha)
        self.assertEqual(loaded.anc_config.scale_strides, (1, 2, 4))


if __name__ == "__main__":
    unittest.main()
