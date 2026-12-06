import hashlib,json,tempfile,unittest
from pathlib import Path
from prototype.classiang_native_pretraining_admission import build_admitted_pretraining_seed
def h(b): return hashlib.sha256(b).hexdigest()
def j(x): return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
def l(x): return b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode() for r in x)
def row(lic,work,rid,fam,commit,url,text,start):
 b=text.encode(); s={"document_id":"m1:"+work,"byte_start":start,"byte_end":start+len(b),"span_sha256":h(b)}
 return {"license_id":lic,"work_id":work,"upstream_record_id":rid,"source_family_id":fam,"upstream_commit":commit,"upstream_url":url,
 "source_uri":url+"#record="+rid,"text":text,"text_sha256":h(b),"utf8_bytes":len(b),"m1_record_span":s,
 "m1_evidence_refs":[{"document_id":s["document_id"]}],"gold_admitted":False,"training_eligible":False}
def seedrow(q):
 return {"license_id":"CC0-1.0" if q["license_id"]=="CC0-1.0" else "CC-BY-SA-4.0","work_id":q["work_id"],"upstream_record_id":q["upstream_record_id"],
 "source_family_id":q["source_family_id"],"upstream_commit":q["upstream_commit"],"source_uri":q["source_uri"],"text":q["text"],"text_sha256":q["text_sha256"],
 "utf8_bytes":q["utf8_bytes"],"m1_document_id":q["m1_record_span"]["document_id"],"source_byte_start":q["m1_record_span"]["byte_start"],
 "source_byte_end":q["m1_record_span"]["byte_end"],"source_span_sha256":q["m1_record_span"]["span_sha256"]}
def spec(root,path):
 b=Path(root,path).read_bytes(); rows=[json.loads(x) for x in b.decode().splitlines() if x.strip()]
 return {"path":Path(path).name,"sha256":h(b),"utf8_bytes":len(b),"record_count":len(rows),"source_families":sorted({r["source_family_id"] for r in rows})}
class AdmissionTests(unittest.TestCase):
 def fixture(self,t):
  r=Path(t); c=r/"c"; q=r/"q"; (c/"cc_by_sa_4.0").mkdir(parents=True); q.mkdir()
  a=row("CC0-1.0","lunyu","a","f1","gpin","https://github.com/gujilab/chinese-classical-corpus","學而時習之",0)
  held=row("CC0-1.0","shangshu","h","fh","gpin","https://github.com/gujilab/chinese-classical-corpus","尚書",40)
  s1=row("CC BY-SA 4.0","mozi","s1","fs1","spin","https://github.com/direct-phonology/ect-krp","兼愛",80)
  s2=row("CC BY-SA 4.0","hanfeizi","s2","fs2","spin","https://github.com/direct-phonology/ect-krp","法術勢",120)
  (c/"train.jsonl").write_bytes(l([seedrow(a)])); (c/"dev.jsonl").write_bytes(l([]))
  (c/"cc_by_sa_4.0/train.jsonl").write_bytes(l([seedrow(s1)])); (c/"cc_by_sa_4.0/dev.jsonl").write_bytes(l([seedrow(s2)]))
  cm=r/"candidate.json"; cm.write_bytes(j({"works":[]}))
  seed={"release_tier":"provisional_source_text_seed","status":"candidate_source_text_package_ready","upstream_commit":"09a6873e46760f20027e20bf48814f5c5cc05d66",
   "upstream_source":"gujilab/chinese-classical-corpus","license_cohort_sources":{"CC0-1.0":{"commit":"gpin"},"CC-BY-SA-4.0":{"commit":"spin"}},
   "splits":{"train":spec(c,"train.jsonl"),"dev":spec(c,"dev.jsonl")},"source_family_assignments":{"f1":"train","fh":"dev"},
   "licensed_sets":{"CC-BY-SA-4.0":{"attribution_required":True,"share_alike_required":True,"source_family_assignments":{"fs1":"train","fs2":"dev"},
   "splits":{"train":spec(c,"cc_by_sa_4.0/train.jsonl"),"dev":spec(c,"cc_by_sa_4.0/dev.jsonl")}}}}
  (c/"manifest.json").write_bytes(j(seed))
  files={}
  for name,rows in (("cc0.jsonl",[a,held]),("cc_by_sa_4.0.jsonl",[s1,s2])):
   b=l(rows); (q/name).write_bytes(b); files[name]={"sha256":h(b),"utf8_bytes":len(b),"record_count":len(rows)}
  (q/"manifest.json").write_bytes(j({"candidate_manifest_sha256":h(cm.read_bytes()),"record_count":4,"files":files}))
  rights={"authorization_mode":"ai_delegated_internal_project_use","required_use":["native_language_model_training","unsupervised_byte_lm_pretraining"],
   "receipt_boundary":{"ai_may_issue_internal_project_use_receipt":True,"external_rights_granted_by_ai":False},"decisions":[
   {"source_id":"gujilab-pinned-cc0-classical-output","ai_decision":"approved_with_exact_scope","license_id":"CC0-1.0","snapshot":"gpin",
    "authorized_scope":{"queue_records":1,"clean_m1_documents":16,"allowed_uses":["native_language_model_training","unsupervised_byte_lm_pretraining"]},"held_scope":{"mixed_document_records":1}},
   {"source_id":"ect-krp-pinned-cc-by-sa-classical-texts","ai_decision":"approved_with_sharealike_conditions","license_id":"CC BY-SA 4.0","snapshot":"spin",
    "authorized_scope":{"queue_records":2,"allowed_uses":["native_language_model_training","unsupervised_byte_lm_pretraining"]},"conditions":["attribution","share-alike"]}]}
  rp=r/"rights.json"; rp.write_bytes(j(rights))
  exp={"cc0_total":2,"cc0_allowed":1,"cc0_held":1,"cc0_train":1,"cc0_dev":0,"cc0_locked":0,"cc0_missing":0,
       "sa_total":2,"sa_allowed":2,"sa_train":1,"sa_dev":1}
  return c,q,cm,rp,exp
 def test_exact_train_dev_subset(self):
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t); out=Path(t)/"out"
   result=build_admitted_pretraining_seed(c,q,cm,rp,out,Path(t)/"report.json",Path(t)/"ledger.jsonl",e)
   m=json.loads((out/"manifest.json").read_text()); row=json.loads((out/"train.jsonl").read_text())
   self.assertEqual(result["authorized_rows"],3); self.assertEqual(set(m["splits"]),{"train","dev"})
   self.assertTrue(row["unsupervised_pretraining_permitted"]); self.assertEqual(row["unsupervised_pretraining_review_source_text_sha256"],row["text_sha256"])
   self.assertTrue((out/"cc_by_sa_4.0/ATTRIBUTION.json").exists()); self.assertFalse((out/"locked_test.jsonl").exists())
   self.assertFalse(result["locked_test_opened"]); self.assertFalse(result["semantic_gold_admitted"])
 def test_rejects_missing_use_specific_byte_lm_authorization(self):
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t)
   rights=json.loads(rp.read_text()); rights["required_use"].remove("unsupervised_byte_lm_pretraining"); rp.write_bytes(j(rights))
   with self.assertRaisesRegex(ValueError,"explicit unsupervised byte-LM pretraining authorization"):
    build_admitted_pretraining_seed(c,q,cm,rp,Path(t)/"out",Path(t)/"report.json",Path(t)/"ledger.jsonl",e)
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t)
   rights=json.loads(rp.read_text()); rights["decisions"][1]["authorized_scope"]["allowed_uses"].remove("unsupervised_byte_lm_pretraining"); rp.write_bytes(j(rights))
   with self.assertRaisesRegex(ValueError,"ECT-KRP decision/pinned scope mismatch"):
    build_admitted_pretraining_seed(c,q,cm,rp,Path(t)/"out",Path(t)/"report.json",Path(t)/"ledger.jsonl",e)
 def test_bad_m1_span_fails_closed(self):
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t); p=q/"cc0.jsonl"; rows=[json.loads(x) for x in p.read_text().splitlines()]
   rows[0]["m1_record_span"]["span_sha256"]="0"*64; b=l(rows); p.write_bytes(b)
   qm=json.loads((q/"manifest.json").read_text()); qm["files"]["cc0.jsonl"].update({"sha256":h(b),"utf8_bytes":len(b)})
   (q/"manifest.json").write_bytes(j(qm))
   with self.assertRaisesRegex(ValueError,"M1 byte span"): build_admitted_pretraining_seed(c,q,cm,rp,Path(t)/"o",Path(t)/"r",Path(t)/"l",e)
 def test_candidate_revision_mismatch_fails_closed(self):
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t); cm.write_text('{"different":true}')
   with self.assertRaisesRegex(ValueError,"candidate-manifest digest mismatch"): build_admitted_pretraining_seed(c,q,cm,rp,Path(t)/"o",Path(t)/"r",Path(t)/"l",e)
 def test_locked_test_row_omitted_using_seed_work_assignment(self):
  with tempfile.TemporaryDirectory() as t:
   c,q,cm,rp,e=self.fixture(t)
   seed=json.loads((c/"manifest.json").read_text()); seed["source_family_assignments"]["zhongyong"]="locked_test"
   (c/"manifest.json").write_bytes(j(seed))
   z=row("CC0-1.0","zhongyong","zhongyong#1",None,"gpin","https://github.com/gujilab/chinese-classical-corpus","中庸",200)
   p=q/"cc0.jsonl"; rows=[json.loads(x) for x in p.read_text().splitlines()]+[z]; b=l(rows); p.write_bytes(b)
   qm=json.loads((q/"manifest.json").read_text()); qm["record_count"]=5
   qm["files"]["cc0.jsonl"].update({"sha256":h(b),"utf8_bytes":len(b),"record_count":3})
   (q/"manifest.json").write_bytes(j(qm))
   rights=json.loads(rp.read_text()); rights["decisions"][0]["authorized_scope"]["queue_records"]=2; rp.write_bytes(j(rights))
   e.update({"cc0_total":3,"cc0_allowed":2,"cc0_locked":1,"cc0_missing":0})
   report=build_admitted_pretraining_seed(c,q,cm,rp,Path(t)/"out",Path(t)/"report.json",Path(t)/"ledger.jsonl",e)
   self.assertEqual(report["approved_cc0_locked_test_omitted"],1)
   self.assertFalse(report["locked_test_opened"])
   self.assertFalse((c/"locked_test.jsonl").exists())

if __name__=="__main__": unittest.main()
