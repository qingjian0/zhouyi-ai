"""Train/dev-only corpus statistics; surface proxies, not semantic information."""
from __future__ import annotations
import argparse, hashlib, json, math, unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

def _sha(data: bytes) -> str: return hashlib.sha256(data).hexdigest()
def _norm(text: str) -> str:
    if not isinstance(text,str): raise ValueError("text must be a string")
    return " ".join(unicodedata.normalize("NFC",text).split())
def _entropy(c: Counter) -> float:
    total=sum(c.values())
    return -sum((n/total)*math.log2(n/total) for n in c.values() if n) if total else 0.0
def _pairs(c: Counter) -> int: return sum(n*(n-1)//2 for n in c.values())
def _quantile(v: Sequence[int],q: float) -> int:
    if not v: return 0
    s=sorted(v); return int(s[min(len(s)-1,max(0,math.ceil(q*len(s))-1))])
def _rows(rows: Iterable[dict],split: str) -> list[dict]:
    out=[]
    for i,r in enumerate(rows,1):
        if not isinstance(r,dict) or not isinstance(r.get("text"),str) or not r["text"].strip():
            raise ValueError(f"{split} row {i} has invalid text")
        if not isinstance(r.get("source_family_id"),str) or not r["source_family_id"]:
            raise ValueError(f"{split} row {i} lacks source_family_id")
        out.append(r)
    if not out: raise ValueError(f"{split} split is empty")
    return out

def audit_split(rows: Iterable[dict],split: str) -> dict:
    rows=_rows(rows,split)
    raw_h,norm_h=Counter(),Counter()
    unique_bytes={}
    byte_c,char_c,family_b,family_r,work_b,work_r=Counter(),Counter(),Counter(),Counter(),Counter(),Counter()
    lengths=[]; ng_total=Counter(); ng_unique={2:set(),3:set(),4:set()}
    total_bytes=total_chars=0
    for r in rows:
        raw=r["text"].encode("utf-8"); norm=_norm(r["text"]); nb=norm.encode("utf-8")
        rh,nh=_sha(raw),_sha(nb); raw_h[rh]+=1; norm_h[nh]+=1
        unique_bytes.setdefault(nh,len(nb)); total_bytes+=len(raw); lengths.append(len(raw))
        family_b[r["source_family_id"]]+=len(raw); family_r[r["source_family_id"]]+=1
        work_id=r.get("work_id")
        if isinstance(work_id,str) and work_id:
            work_b[work_id]+=len(raw); work_r[work_id]+=1
        byte_c.update(raw); char_c.update(norm); total_chars+=len(norm)
        for n in (2,3,4):
            for i in range(max(0,len(norm)-n+1)):
                ng_unique[n].add(norm[i:i+n]); ng_total[n]+=1
    fam_total=sum(family_b.values()); hhi=sum((x/fam_total)**2 for x in family_b.values()) if fam_total else 0
    work_record_total=sum(work_r.values()); work_byte_total=sum(work_b.values())
    work_record_hhi=sum((x/work_record_total)**2 for x in work_r.values()) if work_record_total else 0
    work_byte_hhi=sum((x/work_byte_total)**2 for x in work_b.values()) if work_byte_total else 0
    unique_b=sum(unique_bytes.values())
    return {
      "split":split,"record_count":len(rows),"source_family_count":len(family_b),
      "raw_utf8_bytes":total_bytes,"normalized_unique_content_bytes":unique_b,
      "normalized_unique_content_byte_fraction":unique_b/max(1,total_bytes),
      "exact_duplicate_record_count":sum(n-1 for n in raw_h.values() if n>1),
      "exact_duplicate_pair_count":_pairs(raw_h),
      "normalized_duplicate_record_count":sum(n-1 for n in norm_h.values() if n>1),
      "normalized_duplicate_pair_count":_pairs(norm_h),
      "unique_normalized_record_count":len(norm_h),
      "unique_normalized_record_fraction":len(norm_h)/len(rows),
      "utf8_byte_entropy_bits":_entropy(byte_c),"unicode_codepoint_entropy_bits":_entropy(char_c),
      "unique_codepoint_count":len(char_c),"unique_codepoint_fraction":len(char_c)/max(1,total_chars),
      "record_utf8_byte_length":{"min":min(lengths),"p50":_quantile(lengths,.5),
        "p90":_quantile(lengths,.9),"p99":_quantile(lengths,.99),"max":max(lengths)},
      "character_ngrams":{str(n):{"total":ng_total[n],"distinct":len(ng_unique[n]),
        "repeat_fraction":(ng_total[n]-len(ng_unique[n]))/max(1,ng_total[n])} for n in (2,3,4)},
      "source_family_concentration":{"byte_weighted_hhi":hhi,
        "effective_equal_share_family_count":1/hhi if hhi else 0,
        "top_five_byte_share":sum(sorted(family_b.values(),reverse=True)[:5])/max(1,fam_total),
        "families":[{"source_family_id":k,"utf8_bytes":v,"byte_share":v/max(1,fam_total),
          "record_count":family_r[k],"record_share":family_r[k]/len(rows),
          "bos_eos_tokens_per_1k_utf8_bytes":2000*family_r[k]/max(1,v)}
          for k,v in sorted(family_b.items(),key=lambda x:(-x[1],x[0]))]},
      "work_concentration":{"identified_record_count":work_record_total,
        "unidentified_record_count":len(rows)-work_record_total,"work_count":len(work_r),
        "record_weighted_hhi":work_record_hhi,
        "effective_equal_share_work_count":1/work_record_hhi if work_record_hhi else 0,
        "top_five_record_share":sum(sorted(work_r.values(),reverse=True)[:5])/max(1,work_record_total),
        "byte_weighted_hhi":work_byte_hhi,
        "effective_equal_share_work_count_by_bytes":1/work_byte_hhi if work_byte_hhi else 0,
        "top_five_byte_share":sum(sorted(work_b.values(),reverse=True)[:5])/max(1,work_byte_total),
        "works":[{"work_id":k,"record_count":v,"record_share":v/max(1,work_record_total),
          "utf8_bytes":work_b[k],"byte_share":work_b[k]/max(1,work_byte_total)}
          for k,v in sorted(work_r.items(),key=lambda x:(-x[1],x[0]))]}
    }

def audit_cohort(snapshot: dict,train_rows: Iterable[dict],dev_rows: Iterable[dict],license_cohort: str) -> dict:
    tr=_rows(train_rows,"train"); dv=_rows(dev_rows,"dev")
    train=audit_split(tr,"train"); dev=audit_split(dv,"dev")
    tf={r["source_family_id"] for r in tr}; df={r["source_family_id"] for r in dv}
    rh={_sha(r["text"].encode("utf-8")) for r in tr}
    nh={_sha(_norm(r["text"]).encode("utf-8")) for r in tr}
    exact=sum(_sha(r["text"].encode("utf-8")) in rh for r in dv)
    normalized=sum(_sha(_norm(r["text"]).encode("utf-8")) in nh for r in dv)
    overlap=sorted(tf&df)
    return {"format":"zhouyi-ai.native-corpus-information-audit","schema_version":1,
      "license_cohort":license_cohort,"corpus_manifest_sha256":snapshot["manifest_sha256"],
      "upstream_commit":snapshot["manifest"].get("upstream_commit"),"train":train,"dev":dev,
      "split_integrity":{"train_source_families":len(tf),"dev_source_families":len(df),
        "source_family_overlap":overlap,"source_family_disjoint":not overlap,
        "dev_records_exactly_matching_train":exact,"dev_records_normalized_matching_train":normalized,
        "dev_exact_match_fraction":exact/len(dv),"dev_normalized_match_fraction":normalized/len(dv),
        "locked_test_loaded":False},
      "interpretation_limits":[
        "Character entropy and n-gram uniqueness are surface statistics, not semantic information measures.",
        "Normalized duplicate removal does not identify paraphrases or near-duplicates.",
        "Source-family disjointness does not guarantee edition-level or semantic independence.",
        "Low duplicate rates do not prove data quality, accuracy, representativeness or learnability.",
        "No model capability, causal reasoning, historical understanding or general intelligence is measured."],
      "claim_boundary":"Train/dev-only diagnostics; locked test not loaded; no model training, corpus admission, license decision or checkpoint promotion."}

def main(argv=None) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-dir",required=True)
    p.add_argument("--license-cohort",choices=("CC0-1.0","CC-BY-SA-4.0"),default="CC0-1.0")
    p.add_argument("--output",required=True); a=p.parse_args(argv)
    from prototype.classiang_native_text_pretrain import load_source_text_seed
    snapshot,train,dev=load_source_text_seed(a.corpus_dir,license_cohort=a.license_cohort)
    report=audit_cohort(snapshot,train,dev,a.license_cohort)
    target=Path(a.output); target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
