"""Verify the frozen public release. No training."""
import csv, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def main():
 m=json.loads((ROOT/'SHA256SUMS.json').read_text(encoding='utf-8'))
 for name,digest in m.items():
  p=ROOT/name
  if not p.is_file() or sha(p)!=digest:raise ValueError('Missing/changed file: '+name)
 for index,folder,expected,narchives in [('results/archive_manifest.csv','results/raw',32,6),('results/historical/archive_manifest.csv','results/historical/upstream_runs',61,61)]:
  with (ROOT/index).open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
  assert len(rows)==narchives
  assert {x['archive'] for x in rows}=={p.name for p in (ROOT/folder).glob('*.zip')}
  total=0
  for x in rows:
   p=ROOT/folder/x['archive']
   assert sha(p)==x['sha256']
   with zipfile.ZipFile(p) as z:
    assert z.testzip() is None
    n=sum(v.endswith('/run_config.csv') for v in z.namelist())
    assert n==int(x['completed_runs']);total+=n
  assert total==expected
 print(f'PASS: {len(m)} files; 61 historical + 32 revision runs. No training.')
if __name__=='__main__':main()
