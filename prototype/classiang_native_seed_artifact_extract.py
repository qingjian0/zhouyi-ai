"""Extract only the explicit train/dev and M1 evidence seed allowlist from a ZIP."""
from __future__ import annotations
import argparse,hashlib,json,shutil,zipfile
from pathlib import Path,PurePosixPath
ALLOWLIST=("candidate_manifest.json","m1-evidence.sqlite3","source_text_seed/manifest.json",
 "source_text_seed/train.jsonl","source_text_seed/dev.jsonl",
 "source_text_seed/cc_by_sa_4.0/train.jsonl","source_text_seed/cc_by_sa_4.0/dev.jsonl")
def sha_file(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def extract_allowlisted_members(archive_path,destination):
 archive_path,destination=Path(archive_path),Path(destination)
 if not archive_path.is_file(): raise FileNotFoundError(archive_path)
 if destination.exists(): shutil.rmtree(destination)
 destination.mkdir(parents=True)
 with zipfile.ZipFile(archive_path,"r") as z:
  by_name={}
  for info in z.infolist():
   if info.filename in by_name: raise ValueError(f"duplicate ZIP member name: {info.filename}")
   by_name[info.filename]=info
  missing=[x for x in ALLOWLIST if x not in by_name]
  if missing: raise ValueError(f"source artifact missing required allowlisted members: {missing}")
  extracted={}
  for name in ALLOWLIST:
   info=by_name[name]; member=PurePosixPath(name)
   if member.is_absolute() or ".." in member.parts or not member.parts or info.is_dir(): raise ValueError(f"unsafe required ZIP member: {name}")
   target=destination.joinpath(*member.parts); target.parent.mkdir(parents=True,exist_ok=True)
   h=hashlib.sha256(); written=0
   # Only these allowlisted streams are opened; locked-test ZIP entries are never read.
   with z.open(info,"r") as src,target.open("wb") as out:
    while True:
     b=src.read(1024*1024)
     if not b: break
     out.write(b); h.update(b); written+=len(b)
   if written!=info.file_size: raise ValueError(f"extracted member size mismatch: {name}")
   extracted[name]={"bytes":written,"sha256":h.hexdigest()}
  actual={p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}
  if actual!=set(ALLOWLIST): raise ValueError(f"unexpected extracted files: {sorted(actual^set(ALLOWLIST))}")
 return {"format":"zhouyi-ai.native-classiang-training-seed-allowlist-extraction","schema_version":1,
  "archive_sha256":sha_file(archive_path),"allowlisted_members":extracted,"locked_test_members_extracted":False,
  "claim_boundary":"Only fixed train/dev, manifest, candidate metadata and M1 evidence files were materialized; other ZIP entries were not opened."}
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--archive",type=Path,required=True)
 p.add_argument("--destination",type=Path,required=True); p.add_argument("--report",type=Path)
 a=p.parse_args(argv); r=extract_allowlisted_members(a.archive,a.destination)
 if a.report:
  a.report.parent.mkdir(parents=True,exist_ok=True); a.report.write_text(json.dumps(r,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(r,ensure_ascii=False,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
