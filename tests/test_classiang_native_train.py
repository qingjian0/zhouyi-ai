import unittest
from unittest.mock import patch

from prototype.classiang_native_train import run_native_training


def _gold_arguments():
    return {
        "manifest": "candidates.json",
        "graph_out": "train-graph.json",
        "labels_out": "train-labels.jsonl",
        "dataset_report": "train-report.json",
        "validation_graph_out": "dev-graph.json",
        "validation_labels_out": "dev-labels.jsonl",
        "validation_dataset_report": "dev-report.json",
        "checkpoint": "checkpoint.json",
        "training_report": "training-report.json",
        "train_gold_labels": "train-gold.jsonl",
        "dev_gold_labels": "dev-gold.jsonl",
        "m1_evidence_db": "m1.sqlite",
        "train_gold_admission": "train-admission.jsonl",
        "dev_gold_admission": "dev-admission.jsonl",
    }


class LegacyNativeTrainerRightsTests(unittest.TestCase):
    def test_candidate_export_mode_remains_available_without_training_rights(self):
        args = {
            "manifest": "candidates.json",
            "graph_out": "train-graph.json",
            "labels_out": "train-labels.jsonl",
            "dataset_report": "train-report.json",
            "validation_graph_out": "dev-graph.json",
            "validation_labels_out": "dev-labels.jsonl",
            "validation_dataset_report": "dev-report.json",
            "checkpoint": "checkpoint.json",
            "training_report": "training-report.json",
        }
        with patch("prototype.classiang_native_train.subprocess.run") as prepare, patch(
            "prototype.classiang_native_train.verify_training_rights_for_admission_file"
        ) as rights:
            with self.assertRaisesRegex(RuntimeError, "only unreviewed candidate pairs"):
                run_native_training(**args)
        self.assertEqual(prepare.call_count, 2)
        rights.assert_not_called()

    def test_legacy_gold_training_requires_separate_train_and_dev_rights_files(self):
        with patch("prototype.classiang_native_train.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                run_native_training(**_gold_arguments())
        run.assert_not_called()

    def test_legacy_trainer_checks_both_structural_rights_before_m1_admission(self):
        args = _gold_arguments()
        args["train_rights_receipts"] = "train-rights.jsonl"
        args["dev_rights_receipts"] = "dev-rights.jsonl"
        calls = []

        def rights_check(**kwargs):
            calls.append(kwargs)
            if kwargs["split"] == "validation":
                raise ValueError("validation structural rights missing")
            return {"rights_file_sha256": "a" * 64, "receipt_ids": ["train-rights-1"]}

        with patch("prototype.classiang_native_train.subprocess.run") as prepare, patch(
            "prototype.classiang_native_train.verify_training_rights_for_admission_file",
            side_effect=rights_check,
        ) as verify, patch(
            "prototype.classiang_native_train._install_gold_labels"
        ) as install:
            with self.assertRaisesRegex(ValueError, "validation structural rights missing"):
                run_native_training(**args)

        self.assertEqual([item["split"] for item in calls], ["train", "validation"])
        self.assertTrue(all(
            item["required_use"] == "native_structural_model_training" for item in calls
        ))
        verify.assert_any_call(
            admission_path="train-admission.jsonl",
            rights_receipts_path="train-rights.jsonl",
            split="train",
            required_use="native_structural_model_training",
        )
        verify.assert_any_call(
            admission_path="dev-admission.jsonl",
            rights_receipts_path="dev-rights.jsonl",
            split="validation",
            required_use="native_structural_model_training",
        )
        prepare.assert_not_called()
        install.assert_not_called()


if __name__ == "__main__":
    unittest.main()
