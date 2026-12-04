import hashlib, json, tempfile, unittest
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated weak-structural workflow") from exc

from prototype.classiang_native_weak_train import FORMAT, MODEL_TYPE, load_weak_corpus, train_weak_structural_research

def write_fixture(root,license_id="CC0-1.0",leak=False,status="weak"):
    train=[
      {"example_id":"tr1","source_id":"src1","source_locator":"book-a:p1","source_family_id":"fam1","group_id":"g1","generator_version":"rules1","annotation_status":status,"reviewed":False,"label":1,"confidence":.9,"license_id":license_id,"features":["relation:causes","role:agent","symbol:force"]},
      {"example_id":"tr2","source_id":"src2","source_locator":"book-b:p1","source_family_id":"fam2","group_id":"g2","generator_version":"model1","annotation_status":"pseudo","reviewed":False,"label":0,"confidence":.7,"license_id":license_id,"features":["relation:blocks","role:patient","symbol:object"]},
      {"example_id":"tr3","source_id":"src3","source_locator":"book-c:p1","source_family_id":"fam3","group_id":"g3","generator_version":"rules1","annotation_status":"unreviewed","reviewed":False,"label":1,"confidence":.6,"license_id":license_id,"features":["relation:causes","role:agent","symbol:energy"]},
      {"example_id":"tr4","source_id":"src4","source_locator":"book-d:p1","source_family_id":"fam4","group_id":"g4","generator_version":"model1","annotation_status":"pseudo","reviewed":False,"label":0,"confidence":.8,"license_id":license_id,"features":["relation:blocks","role:patient","symbol:object"]}]
    dev=[
      {"example_id":"dv1","source_id":"src5","source_locator":"book-e:p1","source_family_id":"fam5","group_id":"g5","generator_version":"model1","annotation_status":"weak","reviewed":False,"label":1,"confidence":.8,"license_id":license_id,"features":["relation:causes","role:agent"]},
      {"example_id":"dv2","source_id":"src6","source_locator":"book-f:p1","source_family_id":"fam6","group_id":"g6","generator_version":"rules1","annotation_status":"pseudo","reviewed":False,"label":0,"confidence":.8,"license_id":license_id,"features":["relation:blocks","role:patient"]}]
    if leak: dev[0]["source_family_id"]=train[0]["source_family_id"]
    specs={}
    for split,rows in (("train",train),("dev",dev)):
        raw="".join(json.dumps(r)+"\n" for r in rows).encode()
        (root/f"{split}.jsonl").write_bytes(raw)
        specs[split]={"path":f"{split}.jsonl","sha256":hashlib.sha256(raw).hexdigest(),"record_count":len(rows)}
    manifest={"format":FORMAT,"schema_version":1,"license_id":license_id,"training_permitted":True,
      "source_repository":"fixture://source","source_revision":"fixture-rev",
      "license_obligations":{"attribution_required":license_id!="CC0-1.0","share_alike_required":license_id=="CC-BY-SA-4.0"},"splits":specs}
    (root/"manifest.json").write_text(json.dumps(manifest))

class WeakLaneTests(unittest.TestCase):
    def test_training_without_gold_or_locked_test(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root)
            report=train_weak_structural_research(corpus_dir=root,license_cohort="CC0-1.0",checkpoint_path=root/"m.pt",report_path=root/"r.json",dimension=8,epochs=2)
            self.assertEqual(report["model_type"],MODEL_TYPE); self.assertFalse(report["gold_admission_used"])
            self.assertFalse(report["locked_test_loaded"]); self.assertTrue((root/"m.pt").is_file())
            payload=torch.load(root/"m.pt",map_location="cpu",weights_only=True)
            self.assertEqual(payload["model_type"],MODEL_TYPE)
    def test_source_family_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root,leak=True)
            with self.assertRaisesRegex(ValueError,"source-family leakage"): load_weak_corpus(root,license_cohort="CC0-1.0")
    def test_license_cohort_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root,license_id="CC-BY-SA-4.0")
            with self.assertRaisesRegex(ValueError,"does not match"): load_weak_corpus(root,license_cohort="CC0-1.0")
    def test_gold_status_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root,status="gold")
            with self.assertRaisesRegex(ValueError,"weak/pseudo/unreviewed"): load_weak_corpus(root,license_cohort="CC0-1.0")
    def test_share_alike_obligation_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root,license_id="CC-BY-SA-4.0")
            m=json.loads((root/"manifest.json").read_text()); m["license_obligations"]["share_alike_required"]=False
            (root/"manifest.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"share-alike"): load_weak_corpus(root,license_cohort="CC-BY-SA-4.0")
    def test_attribution_required_for_cc_by(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); write_fixture(root,license_id="CC-BY-4.0")
            m=json.loads((root/"manifest.json").read_text()); m["license_obligations"]["attribution_required"]=False
            (root/"manifest.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"attribution"): load_weak_corpus(root,license_cohort="CC-BY-4.0")
