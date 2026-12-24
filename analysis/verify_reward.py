"""Audit stored rewards and offline scale sensitivity without rerunning training."""
import argparse,csv,io,json,re,zipfile
from pathlib import Path
import numpy as np

FILES={2:'core_300ep_3seeds.zip',5:'fractional_case5_2000ep_3seeds.zip',6:'fractional_case6_2000ep_3seeds.zip'}

def readlog(z,name):
    with io.TextIOWrapper(z.open(name),encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def statistics(case,seed,episodes,loss,nov,reward,status):
    assert np.all(np.isfinite(loss)) and np.all(loss>=0)
    assert np.all((nov==1)|(nov==0))
    assert np.all(np.isfinite(reward))
    base=1/(loss+1e-9)
    expected=base+0.9*nov
    assert np.allclose(reward,expected,rtol=1e-12,atol=1e-12)
    row=dict(case=case,seed=seed,episodes_per_worker=episodes,actions=len(loss),
             invalid_or_incomplete=int(np.count_nonzero(np.isin(status,['invalid','incomplete']))),
             optimized_status=int(np.count_nonzero(status=='optimized')),
             zero_loss_actions=int(np.count_nonzero(loss==0)),max_reward_formula_abs_error=float(np.max(abs(reward-expected))),
             min_reward=float(np.min(reward)),median_reward=float(np.median(reward)),p95_reward=float(np.percentile(reward,95)),
             p99_reward=float(np.percentile(reward,99)),max_reward=float(np.max(reward)),min_loss=float(np.min(loss)),
             reward_at_min_loss=float(np.max(reward[loss==np.min(loss)])))
    for epsilon,label in ((1e-6,'1e-6'),(1e-3,'1e-3')):
        revised=1/(loss+epsilon)+0.9*nov
        row.update({f'max_eps_{label}':float(np.max(revised)),f'median_eps_{label}':float(np.median(revised)),f'p95_eps_{label}':float(np.percentile(revised,95))})
    for cap in (100,1000,10000):
        clipped=np.minimum(base,cap)+0.9*nov
        row.update({f'clipped_actions_cap_{cap}':int(np.count_nonzero(base>cap)),f'max_cap_{cap}':float(np.max(clipped)),
                    f'median_cap_{cap}':float(np.median(clipped)),f'p95_cap_{cap}':float(np.percentile(clipped,95))})
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw_directory',type=Path,help='Revision/results/raw')
    p.add_argument('--out',type=Path,default=Path('.'))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    records=[];groups=[]
    for case,archive in FILES.items():
        episodes=300 if case==2 else 2000
        data=[];seeds=set()
        with zipfile.ZipFile(a.raw_directory/archive) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('/expression_log.csv'):continue
                label=name.split('/')[0]
                pattern=(r'Rev_core_legacy_s(202[678])_e300_k1000_m30' if case==2 else r'Rev_fractional_fast_legacy_s(202[678])_e2000_k1000_m30')
                m=re.fullmatch(pattern,label)
                if not m:continue
                seed=int(m.group(1))
                assert seed not in seeds
                seeds.add(seed)
                cfg=readlog(z,name.replace('expression_log.csv','run_config.csv'))[-1]
                assert int(cfg['episodes'])==episodes and int(cfg['fp_epochs'])==1000
                assert float(cfg['reward_cap'])==float('inf') and float(cfg['novelty_beta'])==.9
                rows=readlog(z,name)
                l=np.array([float(r['loss']) for r in rows]);v=np.array([float(r['novelty']) for r in rows]);r=np.array([float(r['reward']) for r in rows]);st=np.array([r['eval_status'] for r in rows])
                data.append((l,v,r,st))
                records.append(statistics(case,seed,episodes,l,v,r,st))
        assert seeds=={2026,2027,2028}
        groups.append(statistics(case,'pooled',episodes,*(np.concatenate([d[k] for d in data]) for k in range(4))))
    records.sort(key=lambda r:(r['case'],r['seed']))
    for filename,rows in [('reward_runs.csv',records),('reward_pooled.csv',groups)]:
        with (a.out/filename).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"PASS: {len(records)} runs, {sum(r['actions'] for r in records)} logged actions. Formula checked; no training.")
    for r in groups:
        print(r['case'],r['actions'],r['median_reward'],r['p95_reward'],r['max_reward'],r['max_eps_1e-6'],r['clipped_actions_cap_1000'],r['max_cap_1000'])
if __name__=='__main__':main()
