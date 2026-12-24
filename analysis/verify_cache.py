"""Audit cache reuse and per-action reproducibility using only archived raw logs."""
import argparse,csv,io,zipfile,re
from collections import Counter
from pathlib import Path
import math

def read(z,name):
    with io.TextIOWrapper(z.open(name),encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def truth(x):return str(x).lower()=='true'

def run(z,name,case,seed,policy):
    rows=read(z,name)
    cfg=read(z,name.replace('expression_log.csv','run_config.csv'))[-1]
    sol=read(z,name.replace('expression_log.csv','solver_log.csv'))
    counters=Counter((r['eval_status'],truth(r['from_cache'])) for r in sol)
    assert Counter((r['eval_status'],truth(r['from_cache'])) for r in rows)==counters
    starts=sum(counters[(s,False)] for s in ('optimized','optimization_failed'))
    saved=sum(counters[(s,True)] for s in ('optimized','optimization_failed'))
    hits=sum(n for (s,h),n in counters.items() if h)
    candidates=[float(r['loss']) for r in rows if r['eval_status']=='optimized']
    return dict(case=case,seed=seed,policy=policy,episodes_per_worker=int(cfg['episodes']),
                mpi_size=int(cfg['mpi_size']),fp_epochs=int(cfg['fp_epochs']),
                requests=len(rows),hits=hits,misses=len(rows)-hits,hit_rate=hits/len(rows),
                incomplete_hits=counters['incomplete',True],invalid_hits=counters['invalid',True],
                precheck_hits=counters['precheck_rejected',True],successful_fit_hits=counters['optimized',True],
                failed_fit_hits=counters['optimization_failed',True],optimizer_starts=starts,
                successful_fits=counters['optimized',False],failed_fits=counters['optimization_failed',False],
                avoided_optimizer_starts=saved,wall_seconds=float(cfg['wall_time_seconds']),
                best_loss=min(candidates)),rows

def write(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_directory',type=Path)
    p.add_argument('--out',type=Path,default=Path('.'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    records=[]; pairs=[]; raw={}
    with zipfile.ZipFile(a.raw_directory/'core_300ep_3seeds.zip') as z:
        for name in sorted(z.namelist()):
            if not name.endswith('/expression_log.csv'):continue
            m=re.fullmatch(r'Rev_core_(legacy|no_cache)_s(202[678])_e300_k1000_m30',name.split('/')[0])
            if not m:continue
            mode,seed=m.group(1),int(m.group(2))
            policy='on' if mode=='legacy' else 'off'
            r,rows=run(z,name,2,seed,policy);records.append(r);raw[seed,policy]=rows
        assert len(records)==6
    for seed in (2026,2027,2028):
        def index(rows):
            out={(r['rank'],r['episode'],r['step']):r for r in rows};assert len(out)==len(rows);return out
        A=index(raw[seed,'on']); B=index(raw[seed,'off'])
        assert A.keys()==B.keys()
        fields=['expression_hash','loss','solution','eval_status','novelty','reward','exploratory']
        diff={k:sum(A[i][k]!=B[i][k] for i in A) for k in fields}
        assert all(diff[f]==0 for f in ('expression_hash','loss','solution','eval_status','exploratory'))
        pairs.append(dict(seed=seed,matched_actions=len(A),**{f'{k}_differences':v for k,v in diff.items()}))
    fractional=[]
    for case in (5,6):
        with zipfile.ZipFile(a.raw_directory/f'fractional_case{case}_2000ep_3seeds.zip') as z:
            for name in sorted(z.namelist()):
                if not name.endswith('/expression_log.csv'):continue
                m=re.fullmatch(r'Rev_fractional_fast_legacy_s(202[678])_e2000_k1000_m30',name.split('/')[0])
                if m:
                    r,_=run(z,name,case,int(m.group(1)),'on');fractional.append(r)
    assert len(fractional)==6
    records.sort(key=lambda r:(r['seed'],r['policy']))
    fractional.sort(key=lambda r:(r['case'],r['seed']))
    write(a.out/'cache_paired_runs.csv',records)
    write(a.out/'cache_action_consistency.csv',pairs)
    write(a.out/'cache_fractional_status.csv',fractional)
    print('PASS: six paired cache runs, six corrected fractional runs')
    print('Matched actions:',sum(r['matched_actions'] for r in pairs),'reward differences:',sum(r['reward_differences'] for r in pairs))
if __name__=='__main__':main()
