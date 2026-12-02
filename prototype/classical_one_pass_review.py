"""Budget-bounded single-pass AI triage for selected classical-text packets."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

TARGET_WORKS={"laozi","zhouyi_jing","zhouyi_shiyi","lunyu","mengzi","zhuangzi","mozi","hanfeizi","xunzi","guan_zi"}
SYSTEM_PROMPT=("你是古籍文本极简初筛器。仅依据输入原文判断：pass=文本清楚且可提出忠实命题；"
"conditional=有异文、混层、注释混入或证据不足；reject=明显乱码/重复/非正文；abstain=无法判断。"
"周易必须区分经、彖、象、文言及十翼各篇，不得混并。给出最短原文证据和一个谨慎命题；"
"不得推断未提供内容。此结果不是版本认证、版权授权、M19仲裁或Gold准入。仅返回JSON，字段为decision/claim/evidence_quote/layer_assessment/reason/flags；文字极简。")
INPUT_RATE=2.0
OUTPUT_RATE=8.0

def read_jsonl(path:Path)->list[dict[str,Any]]:
    out=[]
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if line.strip():
            try: out.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: invalid JSON: {e}")
    return out

def digest(row:dict[str,Any])->str:
    source=dict(row); source.pop("queue_task_sha256",None); source.pop("queue_manifest_sha256",None); source.pop("ai_review_execution",None); source.pop("single_pass_review",None)
    raw=json.dumps(source,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    return hashlib.sha256(raw).hexdigest()

def append_row(path:Path,row:dict[str,Any])->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())

def cost(inp:int,out:int)->float:
    return inp*INPUT_RATE/1_000_000+out*OUTPUT_RATE/1_000_000

def payload_for(row:dict[str,Any],limit:int)->tuple[dict[str,Any],bool]:
    text=row.get("text","")
    if not isinstance(text,str): text=str(text)
    truncated=len(text)>limit
    if truncated:
        head=int(limit*.8)
        text=text[:head]+"\n[中间内容省略；仅作极简初筛]\n"+text[-(limit-head-30):]
    return {"work_id":row.get("work_id"),"work_title":row.get("work_title"),
            "locator":row.get("locator_candidate"),"textual_layer":row.get("textual_layer_candidate"),
            "layer_status":row.get("layer_status"),"text":text},truncated

def estimate(row:dict[str,Any],limit:int,max_out:int)->float:
    p,_=payload_for(row,limit)
    encoded=json.dumps(p,ensure_ascii=False,separators=(",",":"))
    # Conservative upper estimate: three tokens per Unicode character.
    return cost(3*(len(SYSTEM_PROMPT)+len(encoded)),max_out)

def failed_attempt_row(row:dict[str,Any],manifest_sha:str,model:str,limit:int,max_out:int)->tuple[dict[str,Any],float]:
    """Record a known prior paid attempt with an unusable response without retrying it."""
    payload,truncated=payload_for(row,limit)
    encoded=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
    usage={"prompt_tokens":3*(len(SYSTEM_PROMPT)+len(encoded))+256,
           "completion_tokens":max_out}
    charge=cost(usage["prompt_tokens"],usage["completion_tokens"])
    out=dict(row)
    out["queue_manifest_sha256"]=manifest_sha
    out["queue_task_sha256"]=digest(row)
    out["single_pass_review"]={
        "schema_version":"classical-single-pass-review-v1","status":"completed",
        "decision":"abstain","claim":"","evidence_quote":"","layer_assessment":"",
        "reason":"Prior API attempt returned unusable response; conservatively counted and not repeated.",
        "flags":["provider_response_unusable"],"input_truncated":truncated,"model":model,
        "provider":"deepseek","invocation_id":None,"usage":usage,
        "usage_source":"conservative_estimate","cost_estimate_cny_peak":round(charge,8),
        "provider_response_valid":False,
        "reviewed_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
        "gold_effect":"none"
    }
    out["gold_admitted"]=False
    out["training_eligible"]=False
    return out,charge


def invoke(payload:dict[str,Any],key:str,base:str,model:str,max_out:int)->tuple[dict[str,Any],dict[str,int],str,bool,str]:
    body={"model":model,"messages":[{"role":"system","content":SYSTEM_PROMPT},
          {"role":"user","content":json.dumps(payload,ensure_ascii=False,separators=(",",":"))}],
          "temperature":0,"max_tokens":max_out,"thinking":{"type":"disabled"},
          "response_format":{"type":"json_object"}}
    req=Request(base.rstrip("/")+"/chat/completions",data=json.dumps(body,ensure_ascii=False).encode(),
                headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},method="POST")
    try:
        with urlopen(req,timeout=120) as response: data=json.loads(response.read().decode("utf-8"))
    except HTTPError as e: raise RuntimeError(f"provider HTTP {e.code}") from None
    except (URLError,TimeoutError,OSError) as e: raise RuntimeError(f"provider transport error: {type(e).__name__}") from None
    invocation=str(data.get("id") or "") or "unavailable"
    try:
        usage_data=data.get("usage") or {}
        usage={"prompt_tokens":int(usage_data["prompt_tokens"]),
               "completion_tokens":int(usage_data["completion_tokens"])}
        if min(usage.values())<0: raise ValueError()
        usage_source="provider_reported"
    except (KeyError,TypeError,ValueError):
        encoded=json.dumps(payload,ensure_ascii=False,separators=(",",":"))
        usage={"prompt_tokens":3*(len(SYSTEM_PROMPT)+len(encoded))+256,"completion_tokens":max_out}
        usage_source="conservative_estimate"
    valid=False
    try:
        content=data["choices"][0]["message"]["content"]
        result=json.loads(content)
        if not isinstance(result,dict) or result.get("decision") not in {"pass","conditional","reject","abstain"}:
            raise ValueError()
        valid=True
    except (KeyError,IndexError,TypeError,ValueError,json.JSONDecodeError):
        result={"decision":"abstain","reason":"provider_response_unusable; conservatively counted","claim":"","evidence_quote":"","layer_assessment":"","flags":["provider_response_unusable"]}
    return result,usage,invocation,valid,usage_source

def main()->int:
    ap=argparse.ArgumentParser()
    for name in ("cc0","cc-by-sa","reuse","manifest","output"): ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--budget-cny",type=float,default=5.0); ap.add_argument("--reserve-cny",type=float,default=.5)
    ap.add_argument("--char-limit",type=int,default=4000); ap.add_argument("--max-output-tokens",type=int,default=160)
    ap.add_argument("--model",default="deepseek-flash"); ap.add_argument("--prior-log",type=Path)
    ap.add_argument("--prior-failed-case-id",action="append",default=[])
    ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args()
    if a.budget_cny<=0 or a.reserve_cny<0 or a.reserve_cny>=a.budget_cny: raise SystemExit("invalid budget")
    rows=read_jsonl(a.cc0)+read_jsonl(a.cc_by_sa)
    manifest_bytes=a.manifest.read_bytes(); manifest_sha=hashlib.sha256(manifest_bytes).hexdigest()
    manifest=json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("record_count")!=len(rows) or manifest.get("status")!="pending_ai_review_and_source_verification_not_gold":
        raise SystemExit("queue manifest does not match pinned pending queue")
    targets=[r for r in rows if r.get("work_id") in TARGET_WORKS]
    if len(targets)!=308: raise SystemExit(f"target queue count changed: expected 308, got {len(targets)}")
    queue={r["case_id"]:r for r in targets}
    reuse={}
    for old in read_jsonl(a.reuse):
        cid=old.get("case_id")
        if cid in queue and old.get("ai_review_execution") and old.get("queue_manifest_sha256")==manifest_sha and old.get("queue_task_sha256")==digest(queue[cid]):
            reuse[cid]=old
    selected=[r for r in targets if r["case_id"] not in reuse]
    estimate_total=sum(estimate(r,a.char_limit,a.max_output_tokens) for r in selected)
    ceiling=a.budget_cny-a.reserve_cny
    print(json.dumps({"target_records":len(targets),"reused_existing_m19":len(reuse),
      "new_single_pass_calls":len(selected),"estimated_peak_cost_cny":round(estimate_total,4),
      "hard_budget_cny":a.budget_cny,"execution_ceiling_cny":ceiling,"model":a.model,
      "char_limit":a.char_limit,"max_output_tokens":a.max_output_tokens},ensure_ascii=False))
    if estimate_total>ceiling: raise SystemExit("preflight estimate exceeds safe execution ceiling")
    if a.dry_run:return 0
    key=os.environ.get("M19_AI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not key: raise SystemExit("missing M19_AI_API_KEY/DEEPSEEK_API_KEY")
    base=os.environ.get("M19_AI_BASE_URL","https://api.deepseek.com")
    completed={}
    actual=0.0
    if a.output.exists():
        for old in read_jsonl(a.output):
            cid=old.get("case_id")
            source=queue.get(cid)
            is_m19=bool(old.get("ai_review_execution"))
            valid_m19=is_m19 and old.get("queue_manifest_sha256")==manifest_sha and old.get("queue_task_sha256")==digest(source) if source else False
            valid_onepass=(not is_m19 and source is not None and old.get("queue_manifest_sha256") in (None,manifest_sha)
                and old.get("queue_task_sha256") in (None,digest(source)) and digest(old)==digest(source))
            if not (valid_m19 or valid_onepass):
                raise SystemExit("resume output row does not match pinned queue manifest/task")
            old["queue_manifest_sha256"]=manifest_sha; old["queue_task_sha256"]=digest(source)
            completed[cid]=old
            rev=old.get("single_pass_review") or {}
            if rev.get("status")=="completed": actual+=float(rev.get("cost_estimate_cny_peak",0))
    # Normalize legacy partial rows after verifying each against the immutable queue.
    if completed:
        a.output.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in completed.values()),encoding="utf-8")
    # Explicit IDs cover legacy runs whose artifacts did not retain stderr. The optional
    # prior log catches future failures now that stderr is tee'd into execution.log.
    prior_failed_ids=set(a.prior_failed_case_id)
    if a.prior_log and a.prior_log.exists():
        import re
        log=a.prior_log.read_text(encoding="utf-8",errors="replace")
        prior_failed_ids.update(re.findall(
            r"stopped at (.+): provider response missing valid JSON result or token usage",log
        ))
    for cid in sorted(prior_failed_ids):
        if cid not in queue:
            raise SystemExit("prior failed case ID is not in the pinned queue: "+cid)
        if cid in completed:
            continue
        out,charge=failed_attempt_row(queue[cid],manifest_sha,a.model,a.char_limit,a.max_output_tokens)
        actual+=charge
        append_row(a.output,out)
        completed[cid]=out
    for row in targets:
        cid=row["case_id"]
        if cid in completed:continue
        if cid in reuse:
            out=dict(reuse[cid]); out["single_pass_review"]={"schema_version":"classical-single-pass-review-v1",
              "status":"reused_stronger_existing_m19_review","decision":"reused","source_run_id":46679548027,"new_api_calls":0}
            out["gold_admitted"]=False; out["training_eligible"]=False
            append_row(a.output,out); completed[cid]=out; continue
        p,truncated=payload_for(row,a.char_limit)
        remaining=[r for r in selected if r["case_id"] not in completed and r["case_id"]!=cid]
        if actual+estimate(row,a.char_limit,a.max_output_tokens)+sum(estimate(r,a.char_limit,a.max_output_tokens) for r in remaining)>ceiling:
            print("budget guard stopped before "+cid,file=sys.stderr);break
        try: result,usage,invocation,valid,usage_source=invoke(p,key,base,a.model,a.max_output_tokens)
        except Exception as e: print("stopped at "+cid+": "+str(e),file=sys.stderr);break
        charge=cost(usage["prompt_tokens"],usage["completion_tokens"]); actual+=charge
        out=dict(row); out["queue_manifest_sha256"]=manifest_sha; out["queue_task_sha256"]=digest(row)
        out["single_pass_review"]={"schema_version":"classical-single-pass-review-v1","status":"completed",
          "decision":result["decision"],"claim":result.get("claim",""),"evidence_quote":result.get("evidence_quote",""),
          "layer_assessment":result.get("layer_assessment",""),"reason":result.get("reason",""),"flags":result.get("flags",[]),
          "input_truncated":truncated,"model":a.model,"provider":"deepseek","invocation_id":invocation,
          "usage":usage,"usage_source":usage_source,"provider_response_valid":valid,"cost_estimate_cny_peak":round(charge,8),
          "reviewed_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"gold_effect":"none"}
        out["gold_admitted"]=False;out["training_eligible"]=False
        append_row(a.output,out);completed[cid]=out
        if actual>a.budget_cny: print("budget exceeded; stopped",file=sys.stderr);break
    final=read_jsonl(a.output) if a.output.exists() else []
    summary={"target_records":len(targets),"completed_records":len(final),
      "new_api_calls":sum(1 for r in final if (r.get("single_pass_review") or {}).get("status")=="completed"),
      "conservatively_abstained_attempts":sum(1 for r in final if "provider_response_unusable" in ((r.get("single_pass_review") or {}).get("flags") or [])),
      "reused_existing_m19":sum(1 for r in final if (r.get("single_pass_review") or {}).get("status")=="reused_stronger_existing_m19_review"),
      "accounted_cost_cny_peak_rate":round(actual,6),"hard_budget_cny":a.budget_cny,
      "gold_admitted":0,"training_eligible":0}
    a.output.with_suffix(".summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False))
    return 0 if len(final)==len(targets) else 2

if __name__=="__main__": raise SystemExit(main())
