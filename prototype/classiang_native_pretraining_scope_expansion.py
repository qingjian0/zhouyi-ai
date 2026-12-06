"""Build the expanded M1-verified native pretraining train/dev package."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sqlite3
from pathlib import Path

POLICY="zhouyi-ai.native-classiang-source-scope-expansion-20261206-v1"
REVIEWER="ai:openai:gpt-6:source-rights-reviewer"
DATE="2026-12-06"
GUJI="09a6873e46760f20027e20bf48814f5c5cc05d66"
ECT="b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"
CTEXT={("shangshu","shangshu#56"),("shangshu","shangshu#57"),
       ("zizhi_tongjian","zizhi-tongjian#158"),("zizhi_tongjian","zizhi-tongjian#171")}
CTEXT_ALL=CTEXT|{("zhouyi_jing","zhouyi#68"),("zhouyi_jing","zhouyi#69")}
NOPUZZLE={"nopuzzle_zhiyi_wikisource"}
EXPECTED={"cc0_train":9666,"cc0_dev":147,"ect_train":561,"ect_dev":79,
          "cc0_seed_train":9654,"cc0_seed_dev":149,"cc0_ctext":4,
          "ect_seed_train":857,"ect_seed_dev":79,"ect_nopuzzle":296}
ZREC="ai-rights-g1-gujilab-zhouyi-jing-spans-20261204"
SREC="ai-rights-g1-gujilab-ten-wings-shuogua-20261203"
XREC="ai-rights-g1-gujilab-ten-wings-xici-lower-20261203"
AUTHORITY_USE="native_language_model_training"
OPERATION_USE="unsupervised_byte_lm_pretraining"

def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def readj(p):
 b=Path(p).read_bytes(); x=json.loads(b.decode("utf-8"))
 if not isinstance(x,dict): raise ValueError(f"expected object: {p}")
 return x,b
def readl(p):
 b=Path(p).read_bytes(); x=[json.loads(y) for y in b.decode("utf-8").splitlines() if y.strip()]
 if any(not isinstance(y,dict) for y in x): raise ValueError(f"invalid JSONL: {p}")
 return x,b
def wj(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 b=(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode(); p.write_bytes(b); return b
def wl(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 b=b"".join((json.dumps(y,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode() for y in x); p.write_bytes(b); return b
def lic(x): return {"CC0-1.0":"CC0-1.0","CC BY-SA 4.0":"CC-BY-SA-4.0","CC-BY-SA-4.0":"CC-BY-SA-4.0"}.get(x,"")
def key(x): return (lic(str(x.get("license_id",""))),str(x.get("work_id","")),str(x.get("upstream_record_id","")))
def excluded(x):
 if (x.get("work_id"),x.get("upstream_record_id")) in CTEXT: return "ctext"
 if x.get("source_family_id") in NOPUZZLE: return "nopuzzle"
 return None
def m1_span(db,docid,start,end):
 if not docid or start<0 or end<=start: raise ValueError("invalid M1 span")
 d=db.execute("SELECT source_name,complete,manifest_digest,manifest_bytes FROM ingest_documents WHERE document_id=?",(docid,)).fetchone()
 if d is None or d[1]!=1 or end>d[3]: raise ValueError(f"M1 document missing/incomplete: {docid}")
 chunks=db.execute("SELECT byte_start,byte_end,text_utf8,content_sha256 FROM evidence_chunks WHERE document_id=? AND byte_end>? AND byte_start<? ORDER BY ordinal",(docid,start,end)).fetchall()
 cursor,pieces=start,[]
 for a,b,blob,h in chunks:
  raw=bytes(blob)
  if sha(raw)!=h: raise ValueError(f"M1 chunk SHA mismatch: {docid}:{a}-{b}")
  l,r=max(start,a),min(end,b)
  if l>cursor: raise ValueError(f"M1 span gap: {docid}:{cursor}-{l}")
  if r>l: pieces.append(raw[l-a:r-a]); cursor=r
 if cursor!=end: raise ValueError(f"M1 span incomplete: {docid}:{cursor}-{end}")
 return b"".join(pieces),{"source_name":d[0],"manifest_digest":d[2],"manifest_bytes":d[3]}
def decision_ok(d):
 if d.get("decision_id")!=POLICY or d.get("authorization_mode")!="ai_delegated_internal_project_use": raise ValueError("source-scope decision identity mismatch")
 if (d.get("reviewer_id")!=REVIEWER or d.get("review_tier")!="G1"
     or AUTHORITY_USE not in d.get("required_use",[])):
  raise ValueError("delegated native language-model training authorization missing")
 if d.get("training_boundary",{}).get("external_rights_granted_by_ai") is not False: raise ValueError("external rights boundary missing")
 x={r.get("source_id"):r for r in d.get("decisions",[])}
 c=x.get("gujilab-pinned-cc0-train-dev-record-spans-v1",{})
 e=x.get("ect-krp-pinned-cc-by-sa-train-dev-record-spans-v1",{})
 if (c.get("snapshot"),c.get("license_id"),c.get("authorized_train_dev_records"),c.get("authorized_source_families"))!=(GUJI,"CC0-1.0",9799,25) or AUTHORITY_USE not in c.get("allowed_uses",[]): raise ValueError("Gujilab decision scope mismatch or native LM use not authorized")
 if (e.get("snapshot"),e.get("license_id"),e.get("authorized_train_dev_records"),e.get("authorized_source_families"))!=(ECT,"CC BY-SA 4.0",640,45) or AUTHORITY_USE not in e.get("allowed_uses",[]) or not e.get("conditions") or not any("by-sa/4.0" in str(v).lower() for v in e.get("license_evidence",[])): raise ValueError("ECT-KRP decision scope mismatch or byte-LM use not authorized")
 ex=d.get("explicit_exclusions",{})
 held={(a.get("work_id"),a.get("upstream_record_id")) for a in ex.get("ctext_records",[])}
 if held!=CTEXT_ALL: raise ValueError("ctext hold list changed")
 fam={a.get("source_family_id"):a.get("expected_train_dev_records") for a in ex.get("source_families",[])}
 if fam.get("nopuzzle_zhiyi_wikisource")!=296: raise ValueError("NoPuzzle hold count changed")
 receipt_ids={a.get("receipt_id") for a in d.get("decisions",[])}
 if not {ZREC,SREC,XREC}.issubset(receipt_ids): raise ValueError("existing G1 receipt references missing")
 return x
def index_candidate(c):
 out={}
 for w in c.get("works",[]):
  wid=w.get("work_id")
  if not wid or wid in out: raise ValueError(f"candidate work duplicate/missing: {wid}")
  rs={}
  for r in w.get("records",[]):
   rid=r.get("upstream_record_id")
   if rid:
    if rid in rs: raise ValueError(f"candidate record duplicate: {wid}:{rid}")
    rs[rid]=r
  v=dict(w); v["_records"]=rs; out[wid]=v
 return out
def validate_seed_row(r,w,c,lid,db):
 if r.get("license_id")!=lid: raise ValueError("seed license mismatch")
 decl=str(w.get("upstream_license_declaration",""))
 if lid=="CC0-1.0" and not decl.startswith("CC0-1.0"): raise ValueError("candidate CC0 declaration mismatch")
 if lid=="CC-BY-SA-4.0" and not decl.startswith("CC BY-SA 4.0"): raise ValueError("candidate CC BY-SA declaration mismatch")
 if r.get("source_family_id")!=w.get("source_family_id") or r.get("upstream_commit")!=w.get("upstream_commit"): raise ValueError("seed/candidate lineage mismatch")
 rid=r.get("upstream_record_id")
 if not rid or c.get("upstream_record_id")!=rid: raise ValueError("candidate record identity mismatch")
 for a,b in (("text_sha256","text_sha256"),("utf8_bytes","utf8_bytes"),("m1_document_id","m1_document_id"),("source_byte_start","m1_byte_start"),("source_byte_end","m1_byte_end"),("source_span_sha256","text_sha256")):
  if r.get(a)!=c.get(b): raise ValueError(f"M1 anchor mismatch: {a}:{r.get('work_id')}:{rid}")
 raw=r.get("text","").encode()
 if not raw or len(raw)!=r.get("utf8_bytes") or sha(raw)!=r.get("text_sha256"): raise ValueError(f"seed text SHA mismatch: {r.get('work_id')}:{rid}")
 if r.get("source_uri")!=f"{w['upstream_url']}#record={rid}" or c.get("m1_document_id")!=r.get("m1_document_id"): raise ValueError("source URI/document mismatch")
 m,meta=m1_span(db,r["m1_document_id"],r["source_byte_start"],r["source_byte_end"])
 if m!=raw or sha(m)!=r["source_span_sha256"]: raise ValueError(f"exact M1 bytes mismatch: {r.get('work_id')}:{rid}")
 if meta["source_name"].split("#",1)[0]!=w["upstream_url"] or meta["manifest_bytes"]!=w.get("m1_document_bytes"): raise ValueError("M1 document metadata mismatch")
 return meta
def admit(r,did,receipt=None,*,allowed_uses=()):
 if not isinstance(allowed_uses,(list,tuple,set)) or AUTHORITY_USE not in allowed_uses:
  raise ValueError("delegated native language-model training authorization missing")
 lid=lic(r["license_id"]); x=dict(r)
 x.update({"unsupervised_pretraining_permitted":True,
  "unsupervised_pretraining_review_id":f"ai-native-pretraining-scope-v1-{lid.lower()}-{r['work_id']}-20261206",
  "unsupervised_pretraining_review_source_text_sha256":r["text_sha256"],
  "unsupervised_pretraining_review_license_id":lid,
  "unsupervised_pretraining_review_source_uri":r["source_uri"],
  "unsupervised_pretraining_review_upstream_commit":r["upstream_commit"],
  "unsupervised_pretraining_review_source_decision_id":did,
  "unsupervised_pretraining_review_allowed_use":OPERATION_USE,
  "unsupervised_pretraining_review_authority_use":AUTHORITY_USE,
  "unsupervised_pretraining_review_receipt_id":receipt,
  "unsupervised_pretraining_review_reviewer_id":REVIEWER,
  "unsupervised_pretraining_reviewed_at":DATE,"unsupervised_pretraining_review_tier":"G1",
  "semantic_gold_admitted":False,"training_eligible":False})
 return x
def spec(rows,path):
 b=b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode() for r in rows)
 return {"path":path,"sha256":sha(b),"utf8_bytes":len(b),"record_count":len(rows),
  "source_families":sorted({r["source_family_id"] for r in rows}),"works":sorted({r["work_id"] for r in rows})}

def build_expanded_pretraining_seed(*,corpus_dir,candidate_manifest_path,m1_db_path,rights_decision_path,receipts_path,output_dir,report_path,ledger_path):
 root,out=Path(corpus_dir),Path(output_dir); seed,sraw=readj(root/"manifest.json")
 candidate,craw=readj(candidate_manifest_path); d,draw=readj(rights_decision_path); receipts,rraw=readl(receipts_path)
 if (seed.get("release_tier"),seed.get("status"),seed.get("upstream_commit"))!=("provisional_source_text_seed","candidate_source_text_package_ready",GUJI): raise ValueError("source seed pin mismatch")
 if seed.get("license_cohort_sources",{}).get("CC-BY-SA-4.0",{}).get("commit")!=ECT: raise ValueError("ECT pin mismatch")
 source_decisions=decision_ok(d)
 rb={x.get("receipt_id"):x for x in receipts}
 if len(rb)!=len(receipts): raise ValueError("duplicate receipt IDs")
 zr,sr,xr=rb.get(ZREC),rb.get(SREC),rb.get(XREC)
 if not all((zr,sr,xr)): raise ValueError("required Gujilab receipts missing")
 for x in (zr,sr,xr):
  if x.get("decision")!="approved" or AUTHORITY_USE not in x.get("allowed_uses",[]) or x.get("review_tier")!="G1" or not x.get("reviewer_ids") or not any(GUJI in str(v) for v in x.get("source_lineage",[])): raise ValueError(f"receipt scope mismatch or byte-LM use not authorized: {x.get('receipt_id')}")
 if zr.get("license_id")!="CC0-1.0" or zr.get("document_id")!="upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578" or len(zr.get("authorized_spans",[]))!=12: raise ValueError("Zhouyi span receipt mismatch")
 workmap=index_candidate(candidate); dbpath=Path(m1_db_path); dbhash=file_sha(dbpath)
 db=sqlite3.connect(f"file:{dbpath.resolve()}?mode=ro&immutable=1",uri=True)
 try:
  groups={"CC0-1.0":{"train":[],"dev":[]},"CC-BY-SA-4.0":{"train":[],"dev":[]}}
  ledger=[]; seen=set(); held={"ctext":0,"nopuzzle":0}; rawcounts={"CC0-1.0":{"train":0,"dev":0},"CC-BY-SA-4.0":{"train":0,"dev":0}}
  def consume(split,path,lid):
   rows,raw=readl(path); ms=seed["splits"][split] if lid=="CC0-1.0" else seed["licensed_sets"][lid]["splits"][split]
   if Path(ms["path"]).name!=ms["path"] or (len(rows),len(raw),sha(raw))!=(ms["record_count"],ms["utf8_bytes"],ms["sha256"]): raise ValueError(f"seed split digest mismatch: {lid}:{split}")
   rawcounts[lid][split]=len(rows)
   for r in rows:
    if r.get("license_id")!=lid: raise ValueError("mixed license row")
    ex=excluded(r)
    if ex=="ctext" and lid=="CC0-1.0": held["ctext"]+=1; continue
    if ex=="nopuzzle" and lid=="CC-BY-SA-4.0": held["nopuzzle"]+=1; continue
    w=workmap.get(r.get("work_id")); c=w.get("_records",{}).get(r.get("upstream_record_id")) if w else None
    if not w or not c: raise ValueError(f"candidate row missing: {r.get('work_id')}:{r.get('upstream_record_id')}")
    if lid=="CC0-1.0":
     if w.get("source_family")!="gujilab" or w.get("upstream_commit")!=GUJI: raise ValueError("CC0 source lineage mismatch")
     did,recid="gujilab-pinned-cc0-train-dev-record-spans-v1",None
    else:
     if w.get("source_family")!="ect_krp" or w.get("upstream_commit")!=ECT: raise ValueError("ECT source lineage mismatch")
     did,recid="ect-krp-pinned-cc-by-sa-train-dev-record-spans-v1",None
    meta=validate_seed_row(r,w,c,lid,db); a=admit(r,did,recid,allowed_uses=source_decisions[did].get("allowed_uses",[])); k=key(a)
    if k in seen: raise ValueError(f"duplicate source row: {k}")
    seen.add(k); groups[lid][split].append(a)
    ledger.append({"source_text_id":r.get("source_text_id"),"license_id":lid,"work_id":r["work_id"],"upstream_record_id":r["upstream_record_id"],
     "text_sha256":r["text_sha256"],"source_uri":r["source_uri"],"upstream_commit":r["upstream_commit"],"source_family_id":r["source_family_id"],
     "m1_document_id":r["m1_document_id"],"m1_byte_start":r["source_byte_start"],"m1_byte_end":r["source_byte_end"],
     "m1_span_sha256":r["source_span_sha256"],"m1_manifest_digest":meta["manifest_digest"],"split":split,"rights_source_decision_id":did,
     "receipt_id":recid,"allowed_use":OPERATION_USE,"authorized_by_use":AUTHORITY_USE,"review_id":a["unsupervised_pretraining_review_id"],
     "reviewer_id":REVIEWER,"reviewed_at":DATE,"semantic_gold_admitted":False,"training_eligible":False})
  for s in ("train","dev"):
   consume(s,root/seed["splits"][s]["path"],"CC0-1.0")
   consume(s,root/"cc_by_sa_4.0"/seed["licensed_sets"]["CC-BY-SA-4.0"]["splits"][s]["path"],"CC-BY-SA-4.0")
  # 12 receipt-authorized Zhouyi byte spans only.
  zw=workmap["zhouyi_jing"]; zsp={(x["byte_start"],x["byte_end"]):x["span_sha256"] for x in zr["authorized_spans"]}; zcount=0
  for rid,c in zw["_records"].items():
   start,end=c.get("m1_byte_start"),c.get("m1_byte_end"); h=zsp.get((start,end))
   if h is None: continue
   if rid in ("zhouyi#68","zhouyi#69") or c.get("text_sha256")!=h: raise ValueError(f"Zhouyi span receipt mismatch: {rid}")
   raw,meta=m1_span(db,zr["document_id"],start,end)
   if sha(raw)!=h or len(raw)!=c.get("utf8_bytes"): raise ValueError(f"Zhouyi M1 span mismatch: {rid}")
   r={"source_text_id":f"CC0-1.0:zhouyi_jing:{rid}","license_id":"CC0-1.0","work_id":"zhouyi_jing","upstream_record_id":rid,
    "source_family_id":"zhouyi_jing","source_uri":f"{zw['upstream_url']}#record={rid}","upstream_commit":GUJI,
    "text":raw.decode("utf-8"),"text_sha256":h,"utf8_bytes":len(raw),"m1_document_id":zr["document_id"],
    "source_byte_start":start,"source_byte_end":end,"source_span_sha256":h,"semantic_gold_admitted":False,"training_eligible":False}
   a=admit(r,"existing-gujilab-zhouyi-span-scoped-receipt-v1",ZREC,allowed_uses=zr.get("allowed_uses",[])); k=key(a)
   if k in seen: raise ValueError(f"duplicate Zhouyi supplement: {k}")
   seen.add(k); groups["CC0-1.0"]["train"].append(a)
   ledger.append({"source_text_id":r["source_text_id"],"license_id":"CC0-1.0","work_id":"zhouyi_jing","upstream_record_id":rid,
    "text_sha256":h,"source_uri":r["source_uri"],"upstream_commit":GUJI,"source_family_id":"zhouyi_jing","m1_document_id":zr["document_id"],
    "m1_byte_start":start,"m1_byte_end":end,"m1_span_sha256":h,"m1_manifest_digest":meta["manifest_digest"],"split":"train",
    "rights_source_decision_id":"existing-gujilab-zhouyi-span-scoped-receipt-v1","receipt_id":ZREC,"allowed_use":"native_language_model_training",
    "review_id":a["unsupervised_pretraining_review_id"],"reviewer_id":REVIEWER,"reviewed_at":DATE,"semantic_gold_admitted":False,"training_eligible":False})
   zcount+=1
  if zcount!=12: raise ValueError("exactly 12 Zhouyi spans must be admitted")
  # The two complete Ten-Wings objects already covered by their own receipts.
  ww=workmap.get("zhouyi_shiyi"); base=f"https://raw.githubusercontent.com/gujilab/chinese-classical-corpus/{GUJI}/output/wujing/zhouyi.json"
  if not ww or ww.get("upstream_url")!=base or ww.get("upstream_commit")!=GUJI: raise ValueError("pinned Ten-Wings work missing")
  for wing,(docid,receipt) in {"shuogua":("upstream-candidate:gujilab-ten-wings:zhouyi_shiyi:shuogua:455687b5201f1573",sr),
                              "xici_lower":("upstream-candidate:gujilab-ten-wings:zhouyi_shiyi:xici_lower:13682277d1a6a5ba",xr)}.items():
   doc=db.execute("SELECT source_name,complete,manifest_digest,manifest_bytes FROM ingest_documents WHERE document_id=?",(docid,)).fetchone()
   if doc is None or doc[1]!=1 or doc[2]!=receipt.get("source_version"): raise ValueError(f"Ten-Wings M1 receipt mismatch: {wing}")
   raw,meta=m1_span(db,docid,0,doc[3]); matches=[x for x in ww.get("records",[]) if x.get("m1_document_id")==docid]
   if len(matches)!=1: raise ValueError(f"Ten-Wings candidate match mismatch: {wing}")
   c=matches[0]
   if not sha(raw).startswith(docid.rsplit(":",1)[-1]) or sha(raw)!=c.get("text_sha256") or len(raw)!=c.get("utf8_bytes") or len(raw)!=doc[3] or doc[0]!=f"{base}#derived-wing={wing}": raise ValueError(f"Ten-Wings exact object mismatch: {wing}")
   family=f"gujilab-ten-wings-{wing}"
   r={"source_text_id":f"CC0-1.0:zhouyi_shiyi:{wing}","license_id":"CC0-1.0","work_id":"zhouyi_shiyi","upstream_record_id":f"derived-wing:{wing}",
    "source_family_id":family,"source_uri":f"{base}#derived-wing={wing}","upstream_commit":GUJI,"text":raw.decode("utf-8"),
    "text_sha256":sha(raw),"utf8_bytes":len(raw),"m1_document_id":docid,"source_byte_start":0,"source_byte_end":len(raw),
    "source_span_sha256":sha(raw),"semantic_gold_admitted":False,"training_eligible":False}
   receiptid=receipt["receipt_id"]; did=f"existing-gujilab-ten-wings-{wing}-receipt-v1"; a=admit(r,did,receiptid,allowed_uses=receipt.get("allowed_uses",[])); k=key(a)
   if k in seen: raise ValueError(f"duplicate Ten-Wings supplement: {k}")
   seen.add(k); groups["CC0-1.0"]["train"].append(a)
   ledger.append({"source_text_id":r["source_text_id"],"license_id":"CC0-1.0","work_id":"zhouyi_shiyi","upstream_record_id":r["upstream_record_id"],
    "text_sha256":r["text_sha256"],"source_uri":r["source_uri"],"upstream_commit":GUJI,"source_family_id":family,"m1_document_id":docid,
    "m1_byte_start":0,"m1_byte_end":len(raw),"m1_span_sha256":sha(raw),"m1_manifest_digest":meta["manifest_digest"],"split":"train",
    "rights_source_decision_id":did,"receipt_id":receiptid,"allowed_use":"native_language_model_training","review_id":a["unsupervised_pretraining_review_id"],
    "reviewer_id":REVIEWER,"reviewed_at":DATE,"semantic_gold_admitted":False,"training_eligible":False})
  counts={lid:{s:len(groups[lid][s]) for s in ("train","dev")} for lid in groups}
  if counts["CC0-1.0"]!={"train":9666,"dev":147} or counts["CC-BY-SA-4.0"]!={"train":561,"dev":79}: raise ValueError(f"authorized counts mismatch: {counts}")
  if held!={"ctext":4,"nopuzzle":296}: raise ValueError(f"held-source counts mismatch: {held}")
  if rawcounts["CC0-1.0"]!={"train":9654,"dev":149} or rawcounts["CC-BY-SA-4.0"]!={"train":857,"dev":79}: raise ValueError("source seed counts changed")
  cc0base={r["source_family_id"] for rows in groups["CC0-1.0"].values() for r in rows if r["work_id"] not in {"zhouyi_jing","zhouyi_shiyi"}}
  ectf={r["source_family_id"] for rows in groups["CC-BY-SA-4.0"].values() for r in rows}
  if len(cc0base)!=25 or len(ectf)!=45: raise ValueError("source-family coverage changed")
  for lid,ss in groups.items():
   if {r["source_family_id"] for r in ss["train"]}&{r["source_family_id"] for r in ss["dev"]}: raise ValueError(f"train/dev family leakage: {lid}")
  if out.exists(): shutil.rmtree(out)
  out.mkdir(parents=True); cs,es={},{}
  for s in ("train","dev"):
   name=s+".jsonl"; wl(out/name,groups["CC0-1.0"][s]); cs[s]=spec(groups["CC0-1.0"][s],name)
   wl(out/"cc_by_sa_4.0"/name,groups["CC-BY-SA-4.0"][s]); es[s]=spec(groups["CC-BY-SA-4.0"][s],name)
  lb=wl(ledger_path,ledger); seedhash,candhash,dhash,rhash=sha(sraw),sha(craw),sha(draw),sha(rraw)
  wj(out/"cc_by_sa_4.0"/"ATTRIBUTION.json",{"license":"CC BY-SA 4.0","attribution_required":True,"share_alike_required":True,
   "source_repository":"direct-phonology/ect-krp","source_commit":ECT,"attribution":"ECT-KRP / Kanseki Repository",
   "license_url":"https://creativecommons.org/licenses/by-sa/4.0/","modification_notice":"Filtered to exact M1-verified train/dev spans from pinned ECT-KRP; NoPuzzle/Wikisource rows excluded; no character normalization performed.",
   "public_release_boundary":"Assess adaptation status and CC BY-SA obligations separately before public distribution."})
  shutil.copyfile(root/"manifest.json",out/"provenance-source-seed-manifest.json")
  shutil.copyfile(rights_decision_path,out/"provenance-source-scope-expansion-decision.json")
  shutil.copyfile(receipts_path,out/"provenance-existing-g1-receipts.jsonl")
  wj(out/"provenance-input-digests.json",{"source_seed_manifest_sha256":seedhash,"candidate_manifest_sha256":candhash,
   "m1_evidence_sqlite_sha256":dbhash,"source_scope_decision_sha256":dhash,"existing_g1_receipts_sha256":rhash})
  fam={lid:{s:sorted({r["source_family_id"] for r in groups[lid][s]}) for s in ("train","dev")} for lid in groups}
  assign={lid:{r["source_family_id"]:s for s in ("train","dev") for r in groups[lid][s]} for lid in groups}
  ccworks=sorted({r["work_id"] for rows in groups["CC0-1.0"].values() for r in rows}); ectworks=sorted({r["work_id"] for rows in groups["CC-BY-SA-4.0"].values() for r in rows})
  derived={"schema_version":1,"dataset_id":"zhouyi-ai.authorized-classiang-native-pretraining-expanded-v2","release_tier":"provisional_source_text_seed",
   "status":"candidate_source_text_package_ready","upstream_source":"gujilab/chinese-classical-corpus + direct-phonology/ect-krp","upstream_commit":GUJI,
   "source_license_declaration":"CC0-1.0 (primary cohort)","license_cohort_sources":{"CC0-1.0":{"repository":"https://github.com/gujilab/chinese-classical-corpus","commit":GUJI},
   "CC-BY-SA-4.0":{"repository":"https://github.com/direct-phonology/ect-krp","commit":ECT,"attribution_and_share_alike_required":True}},
   "record_count":sum(counts["CC0-1.0"].values()),"work_count":len(ccworks),
   "source_family_count":len({r["source_family_id"] for rows in groups["CC0-1.0"].values() for r in rows}),
   "split_policy":"preserve_pinned_train_dev_assignments_plus_receipt_scoped_zhouyi_ten_wings_train_supplements_v1",
   "splits":cs,"source_family_assignments":assign["CC0-1.0"],"included_works":{w:{"source_family_id":w,"license_id":"CC0-1.0"} for w in ccworks},
   "licensed_sets":{"CC-BY-SA-4.0":{"source_license":"CC BY-SA 4.0","source_repository":"https://github.com/direct-phonology/ect-krp",
    "source_commit":ECT,"license_url":"https://creativecommons.org/licenses/by-sa/4.0/","attribution_required":True,"share_alike_required":True,
    "record_count":sum(counts["CC-BY-SA-4.0"].values()),"work_count":len(ectworks),
    "source_family_count":len({r["source_family_id"] for rows in groups["CC-BY-SA-4.0"].values() for r in rows}),
    "splits":es,"source_family_assignments":assign["CC-BY-SA-4.0"],"included_works":{w:{"source_family_id":w,"license_id":"CC-BY-SA-4.0"} for w in ectworks},
    "semantic_gold_admitted":False,"training_eligible":False}},
   "total_record_count_across_license_sets":sum(sum(x.values()) for x in counts.values()),"total_work_count_across_license_sets":len(ccworks)+len(ectworks),
   "excluded_counts":held,"unsupervised_pretraining_admission":{"policy":"exact_pinned_source_scope_and_m1_byte_span_verification_v2","policy_id":POLICY,
    "source_seed_manifest_sha256":seedhash,"candidate_manifest_sha256":candhash,"m1_evidence_sqlite_sha256":dbhash,
    "source_scope_decision_sha256":dhash,"existing_g1_receipts_sha256":rhash,"admission_ledger_sha256":sha(lb),
    "authorized_rows":len(ledger),"locked_test_opened":False,"semantic_gold_admitted":False,
    "review_references":sorted({r["unsupervised_pretraining_review_id"] for v in groups.values() for rr in v.values() for r in rr})},
   "formal_semantic_gold_admitted":False,"training_eligible":False}
  dr=wj(out/"manifest.json",derived)
  report={"format":"zhouyi-ai.native-classiang-source-scope-expansion-admission","schema_version":1,"policy_id":POLICY,
   "decision":"admitted_with_exact_source_and_m1_scope","source_seed_manifest_sha256":seedhash,"candidate_manifest_sha256":candhash,
   "m1_evidence_sqlite_sha256":dbhash,"source_scope_decision_sha256":dhash,"existing_g1_receipts_sha256":rhash,
   "admission_ledger_sha256":sha(lb),"derived_manifest_sha256":sha(dr),"authorized_counts":counts,"authorized_total_rows":len(ledger),
   "excluded_counts":held,"supplements":{"zhouyi_exact_receipt_scoped_spans":12,"ten_wings_exact_receipt_scoped_objects":2},
   "source_families":{lid:{s:len(v) for s,v in splits.items()} for lid,splits in fam.items()},
   "cc_by_sa_obligations":{"attribution_required":True,"share_alike_required":True},
   "locked_test_opened":False,"locked_test_copied":False,"semantic_gold_admitted":False,"training_eligible":False,
   "claim_boundary":"Internal project-use decision for exact M1-verified train/dev rows only; not external rights, source authentication, semantic Gold, or capability proof."}
  wj(report_path,report); return report
 finally:
  db.close()
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 for x in ("corpus-dir","candidate-manifest","m1-evidence-db","rights-decision","g1-receipts"): p.add_argument("--"+x,type=Path,required=True)
 p.add_argument("--output-dir",type=Path,default=Path("expanded_admitted_seed"))
 p.add_argument("--report",type=Path,default=Path("artifacts/expanded-source-admission.json"))
 p.add_argument("--ledger",type=Path,default=Path("artifacts/expanded-source-admission-ledger.jsonl"))
 a=p.parse_args(argv); r=build_expanded_pretraining_seed(corpus_dir=a.corpus_dir,candidate_manifest_path=a.candidate_manifest,
  m1_db_path=a.m1_evidence_db,rights_decision_path=a.rights_decision,receipts_path=a.g1_receipts,
  output_dir=a.output_dir,report_path=a.report,ledger_path=a.ledger)
 print(json.dumps(r,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
