"""Plan or explicitly push a fresh repository in small commits, never force-push."""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def git(*args,check=True,capture=False):
 return subprocess.run(["git","-C",str(ROOT),*map(str,args)],check=check,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE if capture else None)
def text(*args):return git(*args,capture=True).stdout.decode(errors="replace").strip()
def files_plan(files,budget):
 groups=[];batch=[];size=0;arglen=0
 for f in files:
  n=(ROOT/f).stat().st_size
  if n>=100*1024*1024:raise ValueError(f"{f}: individual GitHub file limit exceeded")
  if batch and (size+n>budget or len(batch)>=150 or arglen+len(f)>10000):
   groups.append((batch,size));batch=[];size=arglen=0
  batch.append(f);size+=n;arglen+=len(f)+3
 if batch:groups.append((batch,size))
 return groups
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--remote",required=True)
 p.add_argument("--execute",action="store_true")
 p.add_argument("--batch-mib",type=int,default=32)
 a=p.parse_args()
 if not 8<=a.batch_mib<=64:p.error("--batch-mib must be 8–64")
 if not a.execute:
  large=sorted((f.stat().st_size for f in ROOT.rglob("*.zip")),reverse=True)
  print("DRY RUN: target =",a.remote)
  print(f"{len(large)} ZIP files, {sum(large)/1048576:.1f} MiB; largest {max(large,default=0)/1048576:.1f} MiB.")
  print("Review the public snapshot and confirm the target is PRIVATE and EMPTY. Use --execute to commit and push in batches.")
  return
 # No existing parent-repository modification, no source history and no forced pushes.
 remote_refs=text("ls-remote","--heads","--tags",a.remote)
 if not (ROOT/".git").exists():
  if remote_refs:raise RuntimeError("Target repository is nonempty. Use an empty target; no changes made.")
  git("init","-b","main")
  git("remote","add","origin",a.remote)
 else:
  if text("rev-parse","--show-toplevel")!=str(ROOT):raise RuntimeError("Unexpected Git root")
  if text("remote","get-url","origin")!=a.remote:raise RuntimeError("Existing origin differs; no automatic change.")
  if text("branch","--show-current")!="main":raise RuntimeError("Expected main branch")
  if git("diff","--quiet",check=False).returncode or git("diff","--cached","--quiet",check=False).returncode:
   raise RuntimeError("Tracked or staged changes detected. Review them manually before publishing.")
  if remote_refs:
   refs=[l.split() for l in remote_refs.splitlines()]
   main=[ref[0] for ref in refs if ref[1]=="refs/heads/main"]
   if len(main)!=1:raise RuntimeError("Unexpected existing target refs")
   if git("merge-base","--is-ancestor",main[0],"HEAD",check=False).returncode:
    raise RuntimeError("Remote history differs; refusing to overwrite it.")
  if git("rev-parse","--verify","HEAD",check=False,capture=True).returncode==0:
   git("push","-u","origin","main")
 # Require complete pinned raw archives, to avoid accidentally announcing an incomplete dataset.
 subprocess.run([sys.executable,str(ROOT/"tools/verify_bundle.py")],check=True)
 raw=git("ls-files","--others","--exclude-standard","-z",capture=True).stdout
 files=sorted(f.decode("utf-8") for f in raw.split(b"\0") if f)
 approved=set(__import__('json').loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8')))|{'SHA256SUMS.json'}
 extras=set(files)-approved
 if extras:raise RuntimeError('Unexpected untracked files: '+', '.join(sorted(extras)))
 batches=files_plan(files,a.batch_mib*1024*1024)
 if not batches:print("No untracked files to publish.");return
 for i,(group,bytes_) in enumerate(batches,1):
  print(f"Batch {i}/{len(batches)}: {len(group)} files, {bytes_/1048576:.2f} MiB",flush=True)
  git("add","--",*group)
  git("commit","-m",f"D3SR reproducibility data batch {i}/{len(batches)}")
  git("push","-u","origin","main")
 print("Published without original Git history or forced updates.")
if __name__=="__main__":
 try:main()
 except Exception as e:
  print(f"Stopped: {e}",file=sys.stderr)
  print("Completed pushes are preserved. Fix the issue and rerun. No force-push was used.",file=sys.stderr)
  sys.exit(1)
