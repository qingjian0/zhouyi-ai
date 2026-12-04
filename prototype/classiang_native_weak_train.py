"""Separate weak/pseudo structural training lane; never a Gold admission path."""
from __future__ import annotations
import argparse, hashlib, json, math, random
from pathlib import Path
from typing import Any
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise ImportError("Install optional model extra: pip install -e '.[model]'") from exc

FORMAT="zhouyi-ai.weak-structure-corpus-manifest"
MODEL_TYPE="zhouyi-classiang-weak-structure-research-v1"
ALLOWED_LICENSES={"CC0-1.0","CC-BY-4.0","CC-BY-SA-4.0"}
STATUSES={"weak","pseudo","unreviewed"}
LABELS={0,1,2}

def _sha(data: bytes)->str: return hashlib.sha256(data).hexdigest()
def _sha_file(path: Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def _load_split(root:Path,spec:dict,split:str,license_id:str)->list[dict]:
    rel=spec.get("path")
    if not isinstance(rel,str) or Path(rel).name!=rel: raise ValueError(f"{split} path must be a safe filename")
    path=root/rel
    if not path.is_file() or _sha_file(path)!=spec.get("sha256"): raise ValueError(f"{split} split SHA-256 mismatch or missing file")
    rows=[]
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        if not isinstance(row,dict): raise ValueError(f"{split} row {n} must be an object")
        if row.get("license_id")!=license_id: raise ValueError(f"{split} row {n} crosses license cohort")
        for key in ("example_id","source_id","source_locator","source_family_id","group_id","generator_version"):
            if not isinstance(row.get(key),str) or not row[key].strip(): raise ValueError(f"{split} row {n} lacks {key}")
        if row.get("annotation_status") not in STATUSES: raise ValueError(f"{split} row {n} must be weak/pseudo/unreviewed, never Gold")
        if row.get("reviewed") is True or row.get("label_basis") in {"gold","human_adjudicated","m19"}: raise ValueError(f"{split} row {n} attempts to enter Gold lane")
        label,confidence,features=row.get("label"),row.get("confidence"),row.get("features")
        if isinstance(label,bool) or label not in LABELS: raise ValueError(f"{split} row {n} has invalid label")
        if isinstance(confidence,bool) or not isinstance(confidence,(int,float)) or not math.isfinite(confidence) or not 0<confidence<=1: raise ValueError(f"{split} row {n} confidence must be in (0,1]")
        if not isinstance(features,list) or not features or any(not isinstance(x,str) or not x.strip() for x in features): raise ValueError(f"{split} row {n} needs typed structural features")
        if len(features)>4096: raise ValueError(f"{split} row {n} exceeds feature budget")
        rows.append(row)
    if len(rows)!=spec.get("record_count"): raise ValueError(f"{split} record count mismatch")
    if not rows: raise ValueError(f"{split} split must not be empty")
    return rows

def load_weak_corpus(corpus_dir:str|Path,*,license_cohort:str):
    if license_cohort not in ALLOWED_LICENSES: raise ValueError("unsupported license cohort; unknown licenses are excluded")
    root=Path(corpus_dir); raw=(root/"manifest.json").read_bytes(); manifest=json.loads(raw.decode("utf-8"))
    if manifest.get("format")!=FORMAT or manifest.get("schema_version")!=1: raise ValueError("unsupported weak structural manifest")
    if manifest.get("license_id")!=license_cohort: raise ValueError("manifest license does not match requested isolated cohort")
    if manifest.get("training_permitted") is not True: raise ValueError("manifest does not declare training permission")
    for key in ("source_repository","source_revision"):
        if not isinstance(manifest.get(key),str) or not manifest[key].strip(): raise ValueError(f"{key} provenance is required")
    obligations=manifest.get("license_obligations",{})
    if not isinstance(obligations,dict): raise ValueError("license obligations must be an object")
    if license_cohort in {"CC-BY-4.0","CC-BY-SA-4.0"} and obligations.get("attribution_required") is not True:
        raise ValueError("Creative Commons attribution obligation must be retained")
    if license_cohort=="CC-BY-SA-4.0" and obligations.get("share_alike_required") is not True:
        raise ValueError("CC BY-SA share-alike obligation must be retained")
    specs=manifest.get("splits")
    if not isinstance(specs,dict) or set(specs)!={"train","dev"}: raise ValueError("only train/dev accepted; locked_test is never loaded")
    train=_load_split(root,specs["train"],"train",license_cohort); dev=_load_split(root,specs["dev"],"dev",license_cohort)
    if {r["source_family_id"] for r in train}&{r["source_family_id"] for r in dev}: raise ValueError("source-family leakage between train and dev")\n    if {r["group_id"] for r in train}&{r["group_id"] for r in dev}: raise ValueError("group leakage between train and dev")
    ids=[r["example_id"] for r in train+dev]
    if len(ids)!=len(set(ids)): raise ValueError("example IDs must be unique across train/dev")
    return manifest,_sha(raw),train,dev

class WeakStructuralClassifier(nn.Module):
    def __init__(self,vocabulary_size:int,dimension:int=48):
        super().__init__(); self.embedding=nn.EmbeddingBag(vocabulary_size,dimension,mode="mean")
        self.norm=nn.LayerNorm(dimension); self.head=nn.Sequential(nn.Linear(dimension,dimension),nn.Tanh(),nn.Linear(dimension,3))
    def forward(self,token_ids,offsets): return self.head(self.norm(self.embedding(token_ids,offsets)))

def _encode(rows:list[dict],vocab:dict[str,int]):
    flat=[]; offsets=[]
    for row in rows:
        offsets.append(len(flat)); flat.extend(vocab.get(x,0) for x in row["features"])
    return (torch.tensor(flat,dtype=torch.long),torch.tensor(offsets,dtype=torch.long),
            torch.tensor([int(r["label"]) for r in rows],dtype=torch.long),
            torch.tensor([float(r["confidence"]) for r in rows],dtype=torch.float32))

def train_weak_structural_research(*,corpus_dir,license_cohort,checkpoint_path,report_path,dimension=48,epochs=20,learning_rate=0.003,seed=17):
    if dimension<4 or epochs<1 or learning_rate<=0 or not math.isfinite(learning_rate): raise ValueError("invalid training configuration")
    if Path(checkpoint_path).resolve()==Path(report_path).resolve(): raise ValueError("checkpoint and report paths must differ")
    manifest,manifest_sha,train,dev=load_weak_corpus(corpus_dir,license_cohort=license_cohort)
    vocab={"<UNK>":0}
    for row in train:
        for token in row["features"]:
            if token not in vocab: vocab[token]=len(vocab)
    tr=_encode(train,vocab); dv=_encode(dev,vocab)
    if len(set(tr[2].tolist()))<2: raise ValueError("training requires at least two weak-label classes")
    torch.manual_seed(seed); random.seed(seed); model=WeakStructuralClassifier(len(vocab),dimension)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=0.01); metrics=[]
    for epoch in range(epochs):
        order=list(range(len(train))); random.Random(seed+epoch).shuffle(order); losses=[]; model.train()
        for i in order:
            start=int(tr[1][i]); end=int(tr[1][i+1]) if i+1<len(tr[1]) else len(tr[0])
            logits=model(tr[0][start:end],torch.tensor([0],dtype=torch.long))
            loss=F.cross_entropy(logits,tr[2][i:i+1],reduction="none")
            weighted=(loss*tr[3][i:i+1]).mean(); optimizer.zero_grad(set_to_none=True); weighted.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); losses.append(float(weighted.detach()))
        metrics.append({"epoch":epoch+1,"confidence_weighted_train_loss":sum(losses)/len(losses)})
    model.eval()
    with torch.no_grad():
        logits=model(dv[0],dv[1]); dev_loss=float(F.cross_entropy(logits,dv[2]).item())
        dev_accuracy=float((logits.argmax(-1)==dv[2]).float().mean().item())
    checkpoint=Path(checkpoint_path); checkpoint.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model_type":MODEL_TYPE,"license_cohort":license_cohort,"vocabulary":vocab,"dimension":dimension,"state_dict":model.state_dict(),"seed":seed},checkpoint)
    report={"format":"zhouyi-ai.weak-structural-research-report","schema_version":1,"model_type":MODEL_TYPE,
      "license_cohort":license_cohort,"source_repository":manifest["source_repository"],"source_revision":manifest["source_revision"],
      "corpus_manifest_sha256":manifest_sha,"license_obligations":manifest.get("license_obligations",{}),
      "train_records":len(train),"dev_records":len(dev),"train_source_families":sorted({r["source_family_id"] for r in train}),
      "dev_source_families":sorted({r["source_family_id"] for r in dev}),
      "weak_status_counts":{s:sum(r["annotation_status"]==s for r in train) for s in sorted(STATUSES)},
      "vocabulary_size":len(vocab),"parameter_count":sum(p.numel() for p in model.parameters()),
      "config":{"dimension":dimension,"epochs":epochs,"learning_rate":learning_rate,"seed":seed},
      "epoch_metrics":metrics,"dev_metrics":{"cross_entropy":dev_loss,"accuracy":dev_accuracy},
      "checkpoint_sha256":_sha_file(checkpoint),"locked_test_loaded":False,"gold_admission_used":False,
      "formal_evaluation_claim":False,
      "claim_boundary":"Exploratory confidence-weighted weak/pseudo structural classification only; not Gold or formal capability evaluation."}
    target=Path(report_path); target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+"\\n",encoding="utf-8")
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--corpus-dir",required=True)
    p.add_argument("--license-cohort",choices=sorted(ALLOWED_LICENSES),required=True)
    p.add_argument("--checkpoint",default="artifacts/classiang-weak-structure-research.pt")
    p.add_argument("--report",default="artifacts/classiang-weak-structure-research-report.json")
    p.add_argument("--dimension",type=int,default=48); p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--learning-rate",type=float,default=0.003); p.add_argument("--seed",type=int,default=17)
    a=p.parse_args(argv); result=train_weak_structural_research(corpus_dir=a.corpus_dir,license_cohort=a.license_cohort,
      checkpoint_path=a.checkpoint,report_path=a.report,dimension=a.dimension,epochs=a.epochs,learning_rate=a.learning_rate,seed=a.seed)
    print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
