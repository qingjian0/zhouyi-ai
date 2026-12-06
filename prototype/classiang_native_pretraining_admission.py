"""Construct an immutable, exact-scope train/dev-only pretraining package."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil
from pathlib import Path
POLICY="zhouyi-ai.native-classiang-unsupervised-pretraining-admission.v1"
REVIEWER="ai:openai:gpt-6:source-rights-reviewer"
REVIEWED_AT="2026-12-06T12:08:06Z"
CC0="gujilab-pinned-cc0-classical-output"
SA="ect-krp-pinned-cc-by-sa-classical-texts"
AUTHORITY_USE="native_language_model_training"
OPERATION_USE="unsupervised_byte_lm_pretraining"
HELD={"zhouyi_jing","shangshu"}
PROD={"cc0_total":535,"cc0_allowed":409,"cc0_held":126,"cc0_train":386,"cc0_dev":12,"cc0_locked":1,"cc0_missing":10,
      "sa_total":221,"sa_allowed":221,"sa_train":201,"sa_dev":20}
def sha(b): return hashlib.sha256(b).hexdigest()
def jread(p):
 b=Path(p).read_bytes(); x=json.loads(b.decode("utf-8"))
 if not isinstance(x,dict): raise ValueError("expected JSON object")
 return x,b
def lread(p):
 b=Path(p).read_bytes(); x=[json.loads(v) for v in b.decode("utf-8").splitlines() if v.strip()]
 if any(not isinstance(v,dict) for v in x): raise ValueError("invalid JSONL row")
 return x,b
def jwrite(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); b=(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode(); p.write_bytes(b); return b
def lwrite(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); b=b"".join((json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode() for v in x); p.write_bytes(b); return b
def lic(x): return {"CC0-1.0":"CC0-1.0","CC BY-SA 4.0":"CC-BY-SA-4.0","CC-BY-SA-4.0":"CC-BY-SA-4.0"}.get(x,"")
def key(x): return (lic(str(x.get("license_id",""))),str(x.get("work_id","")),str(x.get("upstream_record_id","")))
def check_policy(d,seed,e):
 if (d.get("authorization_mode")!="ai_delegated_internal_project_use"
     or AUTHORITY_USE not in d.get("required_use",[])):
  raise ValueError("delegated native language-model training authorization missing")
 b=d.get("receipt_boundary",{})
 if b.get("ai_may_issue_internal_project_use_receipt") is not True or b.get("external_rights_granted_by_ai") is not False: raise ValueError("internal/external rights boundary missing")
 decisions={x.get("source_id"):x for x in d.get("decisions",[])}; c,s=decisions.get(CC0),decisions.get(SA); commits=seed.get("license_cohort_sources",{})
 if not c or not s: raise ValueError("approved source decisions absent")
 a=c.get("authorized_scope",{})
 if c.get("ai_decision")!="approved_with_exact_scope" or c.get("license_id")!="CC0-1.0" or a.get("queue_records")!=e["cc0_allowed"] or a.get("clean_m1_documents")!=16 or AUTHORITY_USE not in a.get("allowed_uses",[]) or c.get("snapshot")!=commits.get("CC0-1.0",{}).get("commit"): raise ValueError("Gujilab decision/pinned scope mismatch")
 if c.get("held_scope",{}).get("mixed_document_records")!=e["cc0_held"]: raise ValueError("mixed-source hold scope changed")
 a=s.get("authorized_scope",{})
 if s.get("ai_decision")!="approved_with_sharealike_conditions" or s.get("license_id")!="CC BY-SA 4.0" or a.get("queue_records")!=e["sa_allowed"] or AUTHORITY_USE not in a.get("allowed_uses",[]) or s.get("snapshot")!=commits.get("CC-BY-SA-4.0",{}).get("commit") or not s.get("conditions"): raise ValueError("ECT-KRP decision/pinned scope mismatch")
 meta=seed.get("licensed_sets",{}).get("CC-BY-SA-4.0",{})
 if meta.get("attribution_required") is not True or meta.get("share_alike_required") is not True: raise ValueError("CC BY-SA obligations missing")
def check_queue(r,lid):
 if lic(str(r.get("license_id","")))!=lid: raise ValueError("M19 license mismatch")
 t=r.get("text")
 if not isinstance(t,str) or not t.strip(): raise ValueError("empty source text")
 b=t.encode("utf-8"); h=sha(b); s=r.get("m1_record_span",{}); refs=r.get("m1_evidence_refs")
 if r.get("text_sha256")!=h or r.get("utf8_bytes")!=len(b): raise ValueError("M19 text hash/length mismatch")
 if r.get("gold_admitted") is not False or r.get("training_eligible") is not False: raise ValueError("M19 record is not a pending candidate")
 if s.get("span_sha256")!=h or s.get("byte_end",0)-s.get("byte_start",0)!=len(b) or not s.get("document_id"): raise ValueError("M1 byte span mismatch")
 if not isinstance(refs,list) or not refs or any(v.get("document_id")!=s["document_id"] for v in refs): raise ValueError("M1 refs cross document")
 if not r.get("upstream_url") or not r.get("upstream_commit") or not r.get("upstream_record_id"): raise ValueError("missing pinned upstream id")
def read_split(root,spec,lid):
 p=Path(root)/spec["path"]
 if p.parent!=Path(root) or p.name!=spec["path"]: raise ValueError("unsafe split path")
 rows,b=lread(p)
 if len(rows)!=spec.get("record_count") or len(b)!=spec.get("utf8_bytes") or sha(b)!=spec.get("sha256"): raise ValueError("source split digest/count mismatch")
 if any(x.get("license_id")!=lid for x in rows): raise ValueError("split mixes licenses")
 return rows
def make_spec(rows,path):
 b=b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode() for r in rows)
 return {"path":path,"sha256":sha(b),"utf8_bytes":len(b),"record_count":len(rows),"source_families":sorted({r["source_family_id"] for r in rows})}
def build_admitted_pretraining_seed(corpus_dir,queue_dir,candidate_manifest,rights_path,output_dir,report_path,ledger_path,expected=None):
 e=expected or PROD; root,qroot,out=Path(corpus_dir),Path(queue_dir),Path(output_dir)
 candidate,cbytes=jread(candidate_manifest); seed,sbytes=jread(root/"manifest.json"); rights,rbytes=jread(rights_path)
 if (seed.get("release_tier"),seed.get("status"),seed.get("upstream_commit"))!=("provisional_source_text_seed","candidate_source_text_package_ready","09a6873e46760f20027e20bf48814f5c5cc05d66"): raise ValueError("unexpected pinned source seed")
 check_policy(rights,seed,e); qm,qbytes=jread(qroot/"manifest.json")
 if qm.get("candidate_manifest_sha256")!=sha(cbytes): raise ValueError("candidate-manifest digest mismatch")
 if qm.get("record_count")!=e["cc0_total"]+e["sa_total"]: raise ValueError("M19 queue count changed")
 queues={}
 for name,n,lid in (("cc0.jsonl",e["cc0_total"],"CC0-1.0"),("cc_by_sa_4.0.jsonl",e["sa_total"],"CC-BY-SA-4.0")):
  rows,b=lread(qroot/name); spec=qm.get("files",{}).get(name,{})
  if len(rows)!=n or len(b)!=spec.get("utf8_bytes") or sha(b)!=spec.get("sha256"): raise ValueError("M19 queue file digest/count mismatch: "+name)
  for r in rows: check_queue(r,lid)
  if len({key(r) for r in rows})!=len(rows): raise ValueError("duplicate M19 source key")
  queues[lid]=rows
 c0=[r for r in queues["CC0-1.0"] if r["work_id"] not in HELD]; held=[r for r in queues["CC0-1.0"] if r["work_id"] in HELD]; sa=queues["CC-BY-SA-4.0"]
 if (len(c0),len(held),len(sa))!=(e["cc0_allowed"],e["cc0_held"],e["sa_allowed"]): raise ValueError("M19 authorized/held partition changed")
 # Locked-test is never opened; only train/dev files are read.
 cidx={}; cas=seed.get("source_family_assignments",{})
 for split in ("train","dev"):
  for r in read_split(root,seed["splits"][split],"CC0-1.0"):
   if key(r) in cidx: raise ValueError("duplicate CC0 seed key")
   cidx[key(r)]=(r,split)
 sm=seed["licensed_sets"]["CC-BY-SA-4.0"]; sidx={}; sas=sm.get("source_family_assignments",{})
 for split in ("train","dev"):
  for r in read_split(root/"cc_by_sa_4.0",sm["splits"][split],"CC-BY-SA-4.0"):
   if key(r) in sidx: raise ValueError("duplicate CC BY-SA seed key")
   sidx[key(r)]=(r,split)
 groups={"CC0-1.0":{"train":[],"dev":[]},"CC-BY-SA-4.0":{"train":[],"dev":[]}}; ledger=[]; locked=missing=0
 def consume(rows,index,assign,source_id):
  nonlocal locked,missing
  for q in rows:
   found=index.get(key(q))
   if found is None:
    state=assign.get(q.get("source_family_id")) or assign.get(q.get("work_id"))
    if state=="locked_test": locked+=1; continue
    if state is None: missing+=1; continue
    raise ValueError("approved record missing from declared train/dev split")
   r,split=found
   for f in ("text","text_sha256","utf8_bytes","upstream_commit"):
    if q.get(f)!=r.get(f): raise ValueError("source-seed/M19 exact match failed: "+f)
   if r.get("source_uri")!=f"{q['upstream_url']}#record={q['upstream_record_id']}": raise ValueError("source URI mismatch")
   span=q["m1_record_span"]
   for f,v in (("m1_document_id",span["document_id"]),("source_byte_start",span["byte_start"]),("source_byte_end",span["byte_end"]),("source_span_sha256",span["span_sha256"])):
    if r.get(f)!=v: raise ValueError("M1 source anchor mismatch: "+f)
   lid=lic(q["license_id"]); rid=f"ai-native-pretraining-g1-{'gujilab' if lid=='CC0-1.0' else 'ect-krp'}-{q['work_id']}-20261206"
   row=dict(r); row.update({"unsupervised_pretraining_permitted":True,"unsupervised_pretraining_review_id":rid,
    "unsupervised_pretraining_review_source_text_sha256":r["text_sha256"],"unsupervised_pretraining_review_license_id":lid,
    "unsupervised_pretraining_review_source_uri":r["source_uri"],"unsupervised_pretraining_review_upstream_commit":r["upstream_commit"],
    "unsupervised_pretraining_review_source_decision_id":source_id,"unsupervised_pretraining_review_allowed_use":OPERATION_USE,"unsupervised_pretraining_review_authority_use":AUTHORITY_USE,"unsupervised_pretraining_review_reviewer_id":REVIEWER,
    "unsupervised_pretraining_reviewed_at":REVIEWED_AT,"unsupervised_pretraining_review_tier":"G1"})
   groups[lid][split].append(row); ledger.append({"source_text_id":r.get("source_text_id"),"license_id":lid,"work_id":q["work_id"],
    "upstream_record_id":q["upstream_record_id"],"text_sha256":r["text_sha256"],"source_uri":r["source_uri"],
    "upstream_commit":r["upstream_commit"],"source_family_id":r["source_family_id"],"m19_source_family_id":q.get("source_family_id"),"m1_document_id":span["document_id"],
    "m1_byte_start":span["byte_start"],"m1_byte_end":span["byte_end"],"m1_span_sha256":span["span_sha256"],
    "split":split,"rights_source_decision_id":source_id,"review_id":rid,"reviewer_id":REVIEWER,"reviewed_at":REVIEWED_AT,"authorized_use":OPERATION_USE,"authority_scope":AUTHORITY_USE,
    "allowed_use":OPERATION_USE,"authorized_by_use":AUTHORITY_USE,"gold_admitted":False,"training_eligible":False,"semantic_gold_used":False})
 consume(c0,cidx,cas,CC0); consume(sa,sidx,sas,SA)
 cnt={k:{s:len(v[s]) for s in ("train","dev")} for k,v in groups.items()}
 if cnt["CC0-1.0"]!={"train":e["cc0_train"],"dev":e["cc0_dev"]} or cnt["CC-BY-SA-4.0"]!={"train":e["sa_train"],"dev":e["sa_dev"]}: raise ValueError("admitted train/dev count mismatch")
 if expected is None and (locked!=e["cc0_locked"] or missing!=e["cc0_missing"]): raise ValueError("approved CC0 out-of-seed record count changed")
 if out.exists(): shutil.rmtree(out)
 out.mkdir(parents=True); csp={}; ssp={}
 for split in ("train","dev"):
  path=split+".jsonl"; lwrite(out/path,groups["CC0-1.0"][split]); csp[split]=make_spec(groups["CC0-1.0"][split],path)
  lwrite(out/"cc_by_sa_4.0"/path,groups["CC-BY-SA-4.0"][split]); ssp[split]=make_spec(groups["CC-BY-SA-4.0"][split],path)
 ledgerbytes=lwrite(ledger_path,ledger); seedhash=sha(sbytes)
 jwrite(out/"cc_by_sa_4.0/ATTRIBUTION.json",{"license":"CC BY-SA 4.0","attribution_required":True,"share_alike_required":True,
  "source_repository":"direct-phonology/ect-krp","source_commit":seed["license_cohort_sources"]["CC-BY-SA-4.0"]["commit"],
  "attribution":"ECT-KRP / Kanseki Repository","license_url":"https://creativecommons.org/licenses/by-sa/4.0/",
  "modification_notice":"Filtered to exact M19-authorized train/dev records; source families remain separated.",
  "public_release_boundary":"Assess adaptation status and share-alike obligations separately before public distribution."})
 shutil.copyfile(root/"manifest.json",out/"provenance-source-seed-manifest.json"); shutil.copyfile(rights_path,out/"provenance-rights-decisions.json"); shutil.copyfile(qroot/"manifest.json",out/"provenance-m19-queue-manifest.json")
 derived={"schema_version":1,"dataset_id":"zhouyi-ai.authorized-classiang-native-pretraining-subset-v1","release_tier":"provisional_source_text_seed",
  "status":"candidate_source_text_package_ready","upstream_source":seed.get("upstream_source"),"upstream_commit":seed.get("upstream_commit"),
  "source_license_declaration":"CC0-1.0 (primary cohort)","license_cohort_sources":seed["license_cohort_sources"],
  "record_count":sum(cnt["CC0-1.0"].values()),"work_count":len({r["work_id"] for v in groups["CC0-1.0"].values() for r in v}),
  "splits":csp,"source_family_assignments":{r["source_family_id"]:s for s in ("train","dev") for r in groups["CC0-1.0"][s]},
  "licensed_sets":{"CC-BY-SA-4.0":{"source_license":"CC BY-SA 4.0","source_repository":"https://github.com/direct-phonology/ect-krp",
   "source_commit":seed["license_cohort_sources"]["CC-BY-SA-4.0"]["commit"],"license_url":"https://creativecommons.org/licenses/by-sa/4.0/",
   "attribution_required":True,"share_alike_required":True,"record_count":sum(cnt["CC-BY-SA-4.0"].values()),
   "work_count":len({r["work_id"] for v in groups["CC-BY-SA-4.0"].values() for r in v}),"splits":ssp,
   "source_family_assignments":{r["source_family_id"]:s for s in ("train","dev") for r in groups["CC-BY-SA-4.0"][s]},
   "included_works":sorted({r["work_id"] for v in groups["CC-BY-SA-4.0"].values() for r in v}),
   "semantic_gold_admitted":False,"training_eligible":False}},
  "unsupervised_pretraining_admission":{"policy":"explicit_source_rights_admission_v1","policy_id":POLICY,
   "source_seed_manifest_sha256":seedhash,"admission_ledger_sha256":sha(ledgerbytes),"authorized_rows":len(ledger),"locked_test_opened":False,
   "review_references":sorted({r["unsupervised_pretraining_review_id"] for v in groups.values() for rows in v.values() for r in rows})},
  "formal_semantic_gold_admitted":False,"training_eligible":False}
 dbytes=jwrite(out/"manifest.json",derived)
 report={"format":"zhouyi-ai.native-classiang-unsupervised-pretraining-admission","schema_version":1,"policy_id":POLICY,
  "decision":"admitted_with_exact_source_scope","source_seed_manifest_sha256":seedhash,"candidate_manifest_sha256":sha(cbytes),
  "m19_queue_manifest_sha256":sha(qbytes),"rights_decisions_sha256":sha(rbytes),"admission_ledger_sha256":sha(ledgerbytes),
  "derived_manifest_sha256":sha(dbytes),"authorized_rows":len(ledger),"authorized_counts":cnt,"held_cc0_mixed_rows":len(held),
  "approved_cc0_locked_test_omitted":locked,"approved_cc0_not_in_seed":missing,"locked_test_opened":False,"locked_test_copied":False,
  "semantic_gold_admitted":False,"training_eligible":False,"cc_by_sa_obligations":{"attribution_required":True,"share_alike_required":True},
  "reviewer_id":REVIEWER,"reviewed_at":REVIEWED_AT,
  "claim_boundary":"Internal project-use decision for this exact train/dev subset only; not external rights grant, source authentication, semantic Gold, or capability proof."}
 jwrite(report_path,report)
 if os.environ.get("GITHUB_OUTPUT"):
  with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as f: f.write("admitted=true\n")
 return report
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for n in ("corpus-dir","queue-dir","candidate-manifest","rights-decisions"): p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--output-dir",type=Path,default=Path("admitted_seed")); p.add_argument("--report",type=Path,default=Path("artifacts/source-text-pretraining-admission.json")); p.add_argument("--ledger",type=Path,default=Path("artifacts/source-text-pretraining-admissions.jsonl"))
 a=p.parse_args(argv)
 print(json.dumps(build_admitted_pretraining_seed(a.corpus_dir,a.queue_dir,a.candidate_manifest,a.rights_decisions,a.output_dir,a.report,a.ledger),ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
