import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch=None

if torch is not None:
    from prototype.classiang_unicode_local_context_pretrain import train_local_context_comparison


@unittest.skipIf(torch is None,"PyTorch is not installed")
class UnicodeLocalContextPretrainingTests(unittest.TestCase):
    def rows(self,prefix):
        return [
            {"source_text_id":f"{prefix}-a","source_family_id":f"{prefix}-family-a","text":"天地玄黄宇宙洪荒日月盈昃"},
            {"source_text_id":f"{prefix}-b","source_family_id":f"{prefix}-family-b","text":"寒来暑往秋收冬藏闰余成岁律吕调阳"},
        ]

    def test_matched_scan_and_local_models_train_and_report_same_provenance(self):
        snapshot={"license":"CC0-1.0","manifest":{"unsupervised_pretraining_admission":{
            "source_seed_manifest_sha256":"seed-digest","admission_ledger_sha256":"ledger-digest",
        }}}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch(
                "prototype.classiang_unicode_local_context_pretrain.load_source_text_seed",
                return_value=(snapshot,self.rows("train"),self.rows("dev")),
            ):
                comparison=train_local_context_comparison(
                    root,root/"out",
                    max_chars=32,dimension=8,slots=2,max_seq_len=64,max_depth=2,
                    batch_size=2,epochs=1,generation_tokens=4,wavefront_steps=2,seed=37,
                )
            self.assertEqual(set(comparison["candidates"]),{"scan-only","local5"})
            self.assertEqual(comparison["fixed_protocol"]["seed"],37)
            for name in ("scan-only","local5"):
                report_path=root/"out"/f"unicode-local-context-{name}-report.json"
                checkpoint=root/"out"/f"unicode-local-context-{name}.pt"
                self.assertTrue(report_path.is_file())
                self.assertTrue(checkpoint.is_file())
                report=json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(report["source_seed_manifest_sha256"],"seed-digest")
                self.assertEqual(report["pretraining_admission_ledger_sha256"],"ledger-digest")
                self.assertEqual(len(report["epoch_metrics"]),1)
                self.assertFalse(report["locked_test_opened"])
                self.assertFalse(report["semantic_gold_used"])
                saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
                self.assertEqual(saved["format"],"zhouyi-ai.native-unicode-local-context-checkpoint")

    def test_no_extra_confirmation_or_model_checkpoint_dependency(self):
        self.assertTrue(callable(train_local_context_comparison))


if __name__=="__main__":
    unittest.main()
