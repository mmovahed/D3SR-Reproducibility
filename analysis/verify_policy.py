"""Recompute C5 comparisons directly from the archived expression/episode logs."""
import argparse, csv, io, math, re, sys, zipfile
from pathlib import Path
from statistics import mean

def main():
    p=argparse.ArgumentParser()
    p.add_argument('raw_zip',help='core_300ep_3seeds.zip from Revision/results/raw')
    p.add_argument('--out',default='random_search_ablation.csv')
    p.add_argument('--code',default=str(Path(__file__).parent.parent/'code/fractional_revision'))
    a=p.parse_args()
    sys.path.insert(0,a.code)
    from audit_results import metrics
    results=[]
    with zipfile.ZipFile(a.raw_zip) as z:
        def read(name):
            with io.TextIOWrapper(z.open(name),encoding='utf-8-sig',newline='') as f:
                return list(csv.DictReader(f))
        for name in sorted(z.namelist()):
            if not name.endswith('/expression_log.csv'):continue
            label=name.split('/')[0]
            m=re.fullmatch(r'Rev_core_(legacy|random)_s(202[678])_e300_k1000_m30',label)
            if not m:continue
            policy,seed=m.group(1),int(m.group(2))
            rows=read(name)
            epi=read(name.replace('expression_log.csv','episode_log.csv'))
            assert len(epi)==600 and {int(r['rank']) for r in epi}=={3,4}
            for r in epi:
                e=int(r['episode'])
                expect=1.0 if policy=='random' else max(.995,.9999*.9995**(e-1))
                assert math.isclose(float(r['epsilon']),expect,abs_tol=1e-12)
            n=len(rows); explore=sum(r['exploratory'].lower()=='true' for r in rows)
            # Same ranking/tie-breaking protocol as audit_results.py: minimum score, then hash.
            candidates={}
            for r in rows:
                if r['eval_status']!='optimized' or not r['solution'].startswith('u(x) = '):continue
                h=r['expression_hash']; score=float(r['loss'])
                if math.isfinite(score) and (h not in candidates or score<candidates[h][0]):
                    candidates[h]=(score,r['solution'][7:])
            h,(score,expr)=min(candidates.items(),key=lambda z:(z[1][0],z[0]))
            test=metrics(2,expr)
            assert test is not None
            results.append(dict(case=2,seed=seed,policy=policy,episodes_per_worker=300,
                fp_epochs=1000,mpi_ranks=5,generated_actions=n,exploratory_actions=explore,
                greedy_actions=n-explore,exploration_pct=100*explore/n,
                first_floor_episode=11 if policy=='legacy' else '',
                selection_loss=score,test_mae=test['mae'],expression=expr,expression_hash=h))
    results.sort(key=lambda r:(r['seed'],r['policy']))
    assert len(results)==6
    with open(a.out,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    for mode in ('legacy','random'):
        rows=[r for r in results if r['policy']==mode]
        print(mode,'mean loss',mean(r['selection_loss'] for r in rows),'mean test MAE',mean(r['test_mae'] for r in rows))
    print("PASS: verified all six archived runs and per-episode exploration schedules.")
if __name__=='__main__':main()
