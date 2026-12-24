"""Recompute novelty ablations and extract historical configuration comparisons."""
import argparse,ast,csv,io,json,math,re,sys,zipfile
from collections import Counter
from pathlib import Path

def read(z,n):
    with io.TextIOWrapper(z.open(n),encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def novelty(raw,code):
    sys.path.insert(0,str(code.resolve()))
    from audit_results import metrics
    rows=[];configs={};recs={}
    with zipfile.ZipFile(raw) as z:
        for n in z.namelist():
            if not n.endswith('/expression_log.csv'):continue
            label=n.split('/')[0]
            m=re.fullmatch(r'Rev_core_(legacy|no_novelty)_s(202[678])_e300_k1000_m30',label)
            if not m:continue
            mode='on' if m.group(1)=='legacy' else 'off'; seed=int(m.group(2))
            x=read(z,n);cfg=read(z,n.replace('expression_log.csv','run_config.csv'))[-1]
            assert cfg['case']=='Case3' and cfg['seed']==str(seed) and cfg['episodes']=='300' and cfg['fp_epochs']=='1000' and cfg['mpi_size']=='5'
            assert cfg['num_workers']=='2' and cfg['num_solvers']=='2' and cfg['disable_novelty']==str(mode=='off')
            assert cfg['policy']=='legacy' and all(cfg[k]=='False' for k in ('disable_cache','disable_hash_routing','disable_migration'))
            eps=read(z,n.replace('expression_log.csv','episode_log.csv'))
            assert len(eps)==600 and {int(e['rank']) for e in eps}=={3,4}
            assert len({(e['rank'],e['episode']) for e in eps})==600
            hset={r['expression_hash'] for r in x};valid={r['expression_hash'] for r in x if r['valid_expression']=='True'}
            flags=[r for r in x if float(r['novelty'])==1]
            assert all(float(r['novelty']) in (0,1) for r in x)
            if mode=='on':
                assert len(flags)==len(hset)==len({r['expression_hash'] for r in flags})
                assert {r['expression_hash'] for r in flags}==hset
            else:assert not flags
            worker_sets=[{r['expression_hash'] for r in x if r['rank']==str(rank)} for rank in (3,4)]
            cands={}
            for r in x:
                if r['eval_status']!='optimized' or not r['solution'].startswith('u(x) = '):continue
                h=r['expression_hash'];score=float(r['loss'])
                if math.isfinite(score) and (h not in cands or score<cands[h][0]):cands[h]=(score,r['solution'][7:])
            h,(score,expr)=min(cands.items(),key=lambda z:(z[1][0],z[0]))
            test=metrics(2,expr);assert test is not None
            flag_classes=Counter(r['eval_status'] for r in flags)
            rows.append(dict(case=2,seed=seed,novelty=mode,episodes_per_worker=300,generated_actions=len(x),distinct_hashes=len(hset),distinct_fraction=len(hset)/len(x),grammar_valid_distinct=len(valid),optimized_distinct=len(cands),worker3_distinct=len(worker_sets[0]),worker4_distinct=len(worker_sets[1]),cross_worker_overlap=len(worker_sets[0]&worker_sets[1]),flagged_novel=len(flags),flagged_incomplete=flag_classes['incomplete'],flagged_invalid=flag_classes['invalid'],flagged_precheck_rejected=flag_classes['precheck_rejected'],flagged_optimized=flag_classes['optimized'],flagged_failed_fit=flag_classes['optimization_failed'],exploration_fraction=sum(r['exploratory']=='True' for r in x)/len(x),selection_loss=score,test_mae=test['mae'],wall_seconds=float(cfg['wall_time_seconds']),best_expression=expr,best_hash=h))
            configs[seed,mode]=cfg
            recs[seed,mode]={(r['rank'],r['episode'],r['step']):r for r in x}
            assert len(recs[seed,mode])==len(x)
    assert len(rows)==6
    paired=[]
    for seed in range(2026,2029):
        a,b=configs[seed,'on'],configs[seed,'off']
        e,f=ast.literal_eval(a['environment_variables']),ast.literal_eval(b['environment_variables'])
        assert {k for k in e.keys()|f.keys() if e.get(k)!=f.get(k)}=={'FP_RUN_LABEL','DISABLE_NOVELTY'}
        x,y=recs[seed,'on'],recs[seed,'off']; intersection=x.keys()&y.keys()
        paired.append(dict(seed=seed,matched_action_indices=len(intersection),on_only_action_indices=len(x.keys()-y.keys()),off_only_action_indices=len(y.keys()-x.keys()),**{k+'_differences':sum(x[i][k]!=y[i][k] for i in intersection) for k in ('expression_hash','loss','solution','eval_status','novelty','reward','exploratory')}))
    return sorted(rows,key=lambda a:(a['seed'],a['novelty'])),paired

def historical(report,configs):
    with report.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    cfg=json.loads(configs.read_text(encoding='utf-8'))
    by_id={x['run_id'].split('/')[-1]:x['configuration'] for x in cfg}
    nov=[];arch=[]
    for a in raw:
        path=a['path'].replace('\\','/').split('/');rid=path[-1];label=path[-2]
        if label not in ('PaperNoveltyOn','PaperNoveltyOff','PaperScale_Case3'):continue
        c=by_id[rid];case=int(a['case'])
        if label=='PaperScale_Case3' and c['mpi_size'] not in ('1','3','5','8','12'):continue
        assert c['episodes']=='2000' and c['fp_epochs']=='1000' and c['max_steps']=='30'
        rec=dict(case=case,seed=int(c['seed']),mpi_size=int(c['mpi_size']),num_workers=int(c['num_workers']),num_solvers=int(c['num_solvers']),episodes_per_worker=int(c['episodes']),selection_loss=float(a['selection_score']),test_mae=float(a['test_mae']),wall_seconds=float(a['wall_seconds']))
        if label=='PaperScale_Case3':
            assert case==2
            arch.append(dict(**rec,aggregate_worker_episodes=int(c['num_workers'])*int(c['episodes']),local_single_process=c['mpi_size']=='1',cache_active=c['mpi_size']!='1' and c['disable_cache']=='False',novelty_active=c['mpi_size']!='1' and c['disable_novelty']=='False',seed_policy=c['seed_policy'],target_attained=float(a['selection_score'])<=.01))
        else:
            assert case in (2,4) and c['mpi_size']=='5' and c['seed']=='2026'
            assert c['disable_novelty']==str(label=='PaperNoveltyOff')
            nov.append(dict(**rec,novelty='on' if label=='PaperNoveltyOn' else 'off',hit_rate=float(a['hit_rate'])))
    assert len(nov)==4 and len(arch)==15
    return sorted(nov,key=lambda r:(r['case'],r['novelty'])),sorted(arch,key=lambda r:(r['seed'],r['mpi_size']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('core_archive',type=Path)
    p.add_argument('--code',type=Path,default=Path(__file__).parent.parent/'code/fractional_revision')
    p.add_argument('--historical-report',type=Path)
    p.add_argument('--configurations',type=Path,default=Path(__file__).parent/'run_configurations.json')
    p.add_argument('--out',type=Path,default=Path('.'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for n,rows in zip(('novelty_paired_runs.csv','novelty_action_comparison.csv'),novelty(a.core_archive,a.code)):write(a.out/n,rows)
    if a.historical_report:
        for n,rows in zip(('novelty_historical_runs.csv','distributed_architecture_runs.csv'),historical(a.historical_report,a.configurations)):write(a.out/n,rows)
    print('PASS: six novelty runs, independent selected-expression test, and configuration pairing.')
