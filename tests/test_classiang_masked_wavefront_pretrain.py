import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_masked_wavefront_pretrain import train_masked_wavefront


@unittest.skipIf(torch is None, "PyTorch is not installed")
class NativeMaskedWavefrontPretrainingTests(unittest.TestCase):
    def rows(self, prefix):
        return [
            {"source_text_id":f"{prefix}-a","source_family_id":f"{prefix}-family-a","text":"天地玄黄宇宙洪荒日月盈昃"},
            {"source_text_id":f"{prefix}-b","source_family_id":f"{prefix}-family-b","text":"寒来暑往秋收冬藏闰余成岁律吕调阳"},
        ]

    def test_train_pilot_writes_masked_wavefront_checkpoint_and_report(self):
        snapshot={
            "license":"CC0-1.0",
            "manifest":{"unsupervised_pretraining_admission":{
                "source_seed_manifest_sha256":"seed-digest",
                "admission_ledger_sha256":"ledger-digest",
            }},
        }
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            checkpoint=root/"wavefront.pt"
            report_path=root/"wavefront-report.json"
            with patch(
                "prototype.classiang_native_masked_wavefront_pretrain.load_source_text_seed",
                return_value=(snapshot,self.rows("train"),self.rows("dev")),
            ):
                report=train_masked_wavefront(
                    root,checkpoint,report_path,
                    dimension=8,slots=2,max_seq_len=16,max_depth=2,
                    batch_size=2,epochs=1,max_train_records=0,max_dev_records=0,
                    generation_tokens=4,wavefront_steps=2,seed=29,
                )
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(report_path.is_file())
            disk=json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report,disk)
            self.assertEqual(report["license_cohort"],"CC0-1.0")
            self.assertEqual(report["config"]["objective"],"masked_suffix_multi_depth_cross_entropy")
            self.assertEqual(set(report["validation"]["per_depth"]),{"1","2"})
            self.assertEqual(set(report["generation"]),{"1","2"})
            self.assertEqual(report["source_seed_manifest_sha256"],"seed-digest")
            self.assertEqual(report["pretraining_admission_ledger_sha256"],"ledger-digest")
            self.assertFalse(report["locked_test_opened"])
            self.assertFalse(report["semantic_gold_used"])
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.assertEqual(payload["format"],"zhouyi-ai.native-masked-suffix-wavefront-checkpoint")

    def test_train_rejects_invalid_wavefront_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            snapshot={"license":"CC0-1.0","manifest":{}}
            with patch(
                "prototype.classiang_native_masked_wavefront_pretrain.load_source_text_seed",
                return_value=(snapshot,self.rows("train"),self.rows("dev")),
            ):
                with self.assertRaisesRegex(ValueError,"wavefront_steps"):
                    train_masked_wavefront(
                        root,root/"out.pt",root/"report.json",
                        generation_tokens=4,wavefront_steps=5,
                    )


if __name__ == "__main__":
    unittest.main()
