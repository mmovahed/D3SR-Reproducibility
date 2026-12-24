"""Recompute paired routing and per-Solver statistics from existing logs; no training."""
import argparse, ast, csv, io, math, re, statistics, zipfile
from collections import Counter
from pathlib import Path

def read(z,n):
    with io.TextIOWrapper(z.open(n),encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def percentile(vals,q):
    a=sorted(vals); i=(len(a)-1)*q
    return a[math.floor(i)]+(a[math.ceil(i)]-a[math.floor(i)])*(i-math.floor(i))

def audit(raw):
    runs=[]; ranks=[]; actions={};configs={}
    with zipfile.ZipFile(raw) as z:
        for n in z.namelist():
            if not n.endswith('/solver_log.csv'):continue
            label=n.split('/')[0]
            m=re.fullmatch(r'Rev_core_(legacy|round_robin)_s(202[678])_e300_k1000_m30',label)
            if not m:continue
            mode='hash' if m.group(1)=='legacy' else 'round_robin';seed=int(m.group(2))
            sl=read(z,n);xl=read(z,n.replace('solver_log.csv','expression_log.csv'))
            cfg=read(z,n.replace('solver_log.csv','run_config.csv'))[-1]
            assert cfg['case']=='Case3' and cfg['seed']==str(seed) and cfg['mpi_size']=='5'
            assert cfg['episodes']=='300' and cfg['fp_epochs']=='1000' and cfg['max_steps']=='30'
            assert cfg['disable_hash_routing']==str(mode=='round_robin')
            for k in ('disable_cache','disable_novelty','disable_migration'):assert cfg[k]=='False'
            assert cfg['policy']=='legacy'
            assert Counter((r['solver_rank'],r['expression_hash'],r['eval_status'],r['from_cache'],r['loss']) for r in sl)==Counter((r['assigned_solver'],r['expression_hash'],r['eval_status'],r['from_cache'],r['loss']) for r in xl)
            wall=float(cfg['wall_time_seconds']);hits=sum(r['from_cache']=='True' for r in sl)
            starts=sum(r['from_cache']=='False' and r['eval_status'] in ('optimized','optimization_failed') for r in sl)
            best=min(float(r['loss']) for r in xl if r['eval_status']=='optimized')
            actions[seed,mode]={(r['rank'],r['episode'],r['step']):r for r in xl}
            assert len(actions[seed,mode])==len(xl)
            configs[seed,mode]=cfg
            indices=sorted({r['solver_rank'] for r in sl});assert indices==['1','2']
            run=dict(case=2,seed=seed,routing=mode,episodes_per_worker=300,mpi_size=5,requests=len(sl),hits=hits,hit_rate=hits/len(sl),misses=len(sl)-hits,optimizer_starts=starts,wall_seconds=wall,best_selection_loss=best)
            runs.append(run)
            for rank in indices:
                rr=[r for r in sl if r['solver_rank']==rank]
                dx=[float(r['request_to_receive_seconds']) for r in rr if r['request_to_receive_seconds']!='']
                service=sum(float(r['solver_solve_time_seconds']) for r in rr)
                ww=[float(r['worker_eval_roundtrip_seconds']) for r in xl if r['assigned_solver']==rank]
                assert len(dx)==len(rr)==len(ww) and min(dx)>=0
                rh=sum(r['from_cache']=='True' for r in rr)
                starts=sum(r['from_cache']=='False' and r['eval_status'] in ('optimized','optimization_failed') for r in rr)
                ranks.append(dict(case=2,seed=seed,routing=mode,solver_rank=int(rank),requests=len(rr),request_share=len(rr)/len(sl),hits=rh,misses=len(rr)-rh,hit_rate=rh/len(rr),optimizer_starts=starts,recorded_service_seconds=service,service_fraction_of_root_wall=service/wall,delay_observations=len(dx),delay_zero_fraction=dx.count(0)/len(dx),mean_send_to_receive_ms=1000*statistics.mean(dx),p95_send_to_receive_ms=1000*percentile(dx,.95),p99_send_to_receive_ms=1000*percentile(dx,.99),mean_worker_roundtrip_ms=1000*statistics.mean(ww)))
    assert len(runs)==6 and len(ranks)==12
    pairs=[]
    for seed in range(2026,2029):
        x,y=actions[seed,'hash'],actions[seed,'round_robin']
        a,b=configs[seed,'hash'],configs[seed,'round_robin']
        e,f=ast.literal_eval(a['environment_variables']),ast.literal_eval(b['environment_variables'])
        assert {k for k in e.keys()|f.keys() if e.get(k)!=f.get(k)}=={'FP_RUN_LABEL','DISABLE_HASH_ROUTING'}
        for k in ('hostname','os','python_version','pytorch_version'):assert a[k]==b[k]
        assert x.keys()==y.keys()
        diffs={k:sum(x[i][k]!=y[i][k] for i in x) for k in ('expression_hash','loss','solution','eval_status','novelty','reward','assigned_solver','exploratory')}
        assert all(diffs[k]==0 for k in ('expression_hash','loss','solution','eval_status','exploratory'))
        h=next(r for r in runs if r['seed']==seed and r['routing']=='hash')
        q=next(r for r in runs if r['seed']==seed and r['routing']=='round_robin')
        pairs.append(dict(seed=seed,matched_actions=len(x),hit_rate_gain_percentage_points=100*(h['hit_rate']-q['hit_rate']),wall_time_change_percent=100*(h['wall_seconds']/q['wall_seconds']-1),**{k+'_differences':v for k,v in diffs.items()}))
    return sorted(runs,key=lambda r:(r['seed'],r['routing'])),sorted(ranks,key=lambda r:(r['seed'],r['routing'],r['solver_rank'])),pairs

def historical(directory):
    def load(n):
        with (directory/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    rr=load('old_results_report_runs.csv');sr=load('old_results_report_solvers.csv')
    runs=[];solvers=[]
    for case in (2,4):
        for mode,label in [('round_robin','PaperHashRoutingOff'),('hash','PaperHashRoutingOn')]:
            z=[a for a in rr if int(a['case'])==case and '\\'+label+'\\' in a['path']]
            assert len(z)==1
            r=z[0]; ss=[a for a in sr if a['path']==r['path']]
            assert len(ss)==2 and r['seed']=='2026' and r['episodes']=='2000' and r['epochs']=='1000'
            n=sum(int(a['requests']) for a in ss);h=sum(int(a['hits']) for a in ss);wall=float(r['wall_seconds'])
            assert abs(float(r['hit_rate'])-h/n)<1e-10
            runs.append(dict(case=case,seed=2026,routing=mode,episodes_per_worker=2000,requests=n,hits=h,misses=n-h,hit_rate=h/n,wall_seconds=wall,best_selection_loss=float(r['selection_score'])))
            for a in ss:
                service=float(a['recorded_service_seconds'])
                assert abs(service/wall-float(a['service_fraction_of_root_wall']))<1e-10
                solvers.append(dict(case=case,seed=2026,routing=mode,solver_rank=int(a['solver_rank']),requests=int(a['requests']),request_share=int(a['requests'])/n,hits=int(a['hits']),misses=int(a['misses']),recorded_service_seconds=service,service_fraction_of_root_wall=service/wall,mean_send_to_receive_ms='',p95_send_to_receive_ms='',p99_send_to_receive_ms=''))
    return runs,solvers

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('core_archive',type=Path)
    p.add_argument('--historical-directory',type=Path,help='Optional historical audit CSV directory; not raw historical logs.')
    p.add_argument('--out',type=Path,default=Path('.'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for name,rows in zip(('routing_paired_runs.csv','routing_solver_load.csv','routing_action_consistency.csv'),audit(a.core_archive)):write(a.out/name,rows)
    if a.historical_directory:
        for name,rows in zip(('routing_historical_runs.csv','routing_historical_solvers.csv'),historical(a.historical_directory)):write(a.out/name,rows)
    print('PASS: six instrumented runs, 12 Solver rows, matched actions and configuration checks.')
