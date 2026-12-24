"""Read-only postprocessing for original and revised CSV logs; no MPI or PyTorch."""
import argparse,csv,json,math,ast
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit.grammar import evaluate
from audit.physics import components,numpy_grid,exact,l1_matrix
MAP={1:1,3:2,4:3,5:4,6:5,7:6}

def read(p):
    if not p.exists():return []
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def true(v):return str(v).lower() in ('true','1','yes')
def val(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else None
    except (TypeError,ValueError):return None
def expr_class(row):
    if row.get('eval_status'):return row['eval_status']
    e=row.get('expression','')
    if '<' in e:return 'incomplete'
    if true(row.get('valid_expression')):return 'legacy_eligible_unknown_optimization'
    return 'invalid'
def metrics(c,expression,nx=101,nt=103,alpha=.9):
    g=numpy_grid(c,nx,nt,'test',alpha)
    with np.errstate(all='ignore'):
        parts,u=components(c,expression,{},g,np,alpha)
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(parts)):return None
        e=u-g['ref']
        return dict(pde_mse=float(parts[0]),ic_mse=float(parts[1]),bc_mse=float(parts[2]),
                    score=float(sum(parts)),mae=float(np.mean(abs(e))),
                    rmse=float(np.sqrt(np.mean(e*e))),linf=float(np.max(abs(e))))
def density(c,expression,alpha):
    x=np.linspace(0,2 if c>=5 else 1,401)[:,None]
    t=np.linspace(0,1,101)[None,:]
    with np.errstate(all='ignore'):
        u=evaluate(expression,x,t,{},np)[0]
        ref=exact(c,x,t,alpha)
        if not np.all(np.isfinite(u)):return None
        trap=getattr(np,'trapezoid',None) or np.trapz
        m=trap(u,x[:,0],axis=0); mr=trap(ref,x[:,0],axis=0)
        return dict(minimum=float(u.min()),negative_fraction=float((u<0).mean()),
                    mass_min=float(m.min()),mass_max=float(m.max()),initial_mass=float(m[0]),
                    reference_initial_mass=float(mr[0]),mass_mae=float(np.mean(abs(m-mr))),
                    time=t.ravel().tolist(),mass=m.tolist(),reference_mass=mr.tolist())
def study(alpha=.9):
    rows=[]
    for n in (25,50,100,200,400):
        t=np.linspace(0,1,n+1)
        H=l1_matrix(n,alpha)
        d=np.diff(t*t) @ H
        exact_d=2*t[1:]**(2-alpha)/math.gamma(3-alpha)
        err=float(np.max(abs(d-exact_d)))
        row=dict(n=n,dt=1/n,max_error=err,linear_max_error=float(np.max(abs(np.diff(t)@H-t[1:]**(1-alpha)/math.gamma(2-alpha)))))
        if rows: row['observed_order']=math.log(rows[-1]['max_error']/err,2)
        rows.append(row)
    return rows
def audit(run):
    cfg=read(run/'run_config.csv'); summary=read(run/'summary.csv'); x=read(run/'expression_log.csv')
    s=read(run/'solver_log.csv')
    if not cfg or not summary or not x:return None
    cfg,summary=cfg[-1],summary[-1]
    try:
        source_case=int(cfg['case'].replace('Case',''))
        env=ast.literal_eval(cfg.get('environment_variables') or '{}')
    except (ValueError,SyntaxError):return None
    c=MAP.get(source_case)
    if c is None:return None
    alpha=float(env.get('FP_ALPHA',.9))
    wall=float(cfg['wall_time_seconds'])
    # Historical rows don't say whether the optimizer actually started; don't infer.
    by_class=defaultdict(Counter)
    for r in x:
        k=expr_class(r)
        by_class[k]['requests']+=1
        if true(r.get('locally_rejected')):by_class[k]['local_rejections']+=1
        elif true(r.get('from_cache')):by_class[k]['hits']+=1
        elif r.get('from_cache','')!='':by_class[k]['misses']+=1
        elif cfg.get('mpi_size')=='1':by_class[k]['local_evaluations']+=1
    counts={}
    for rank in sorted({r['solver_rank'] for r in s}):
        rr=[r for r in s if r['solver_rank']==rank]
        busy=sum(val(r.get('solver_solve_time_seconds')) or 0 for r in rr)
        delay=[val(r.get('request_to_receive_seconds')) for r in rr]
        delay=[q for q in delay if q is not None]
        hits=sum(true(r.get('from_cache')) for r in rr)
        counts[rank]=dict(requests=len(rr),hits=hits,misses=len(rr)-hits,
                          recorded_service_seconds=busy,service_fraction_of_root_wall=busy/wall if wall else None,
                          mean_request_to_receive_seconds=float(np.mean(delay)) if delay else None,
                          p95_request_to_receive_seconds=float(np.percentile(delay,95)) if delay else None)
    rewards=[v for r in x for v in [val(r.get('reward'))] if v is not None]
    exploration=[r for r in x if r.get('exploratory','')!='']
    local_rejections=sum(true(r.get('locally_rejected')) for r in x)
    sent=sum(str(r.get('assigned_solver','')) not in ('','-1') for r in x)
    generated=len(x)
    hits=sum(true(r.get('from_cache')) for r in s)
    is_distributed=cfg.get('mpi_size')!='1'
    accounting_ok=(sent==len(s) and generated==sent+local_rejections) if is_distributed else None
    res=dict(path=str(run),source_case=source_case,manuscript_case=c,config=cfg,
             generated_actions=generated,locally_rejected_requests=local_rejections,
             solver_requests=len(s),solver_evaluation_messages=2*len(s),
             local_rejection_fraction=local_rejections/generated,
             original_guard_rejection_fraction=sum(by_class[k]['requests'] for k in ('incomplete','invalid'))/generated,
             cache_hits=hits,cache_hits_per_generated_action=hits/generated,
             request_accounting_consistent=accounting_ok,
             historical=(not bool(cfg.get('physics_revision'))),classes=dict(by_class),
             all_request_hit_rate=sum(true(r.get('from_cache')) for r in s)/len(s) if s else None,
             optimizer_starts=sum(by_class[k]['misses']+by_class[k]['local_evaluations'] for k in ('optimized','optimization_failed')) if 'eval_status' in x[0] else None,
             avoided_optimizer_starts=sum(by_class[k]['hits'] for k in ('optimized','optimization_failed')) if 'eval_status' in x[0] else None,
             solver_load=counts,actual_exploratory_fraction=sum(true(r['exploratory']) for r in exploration)/len(exploration) if exploration else None,
             reward_quantiles=dict(zip(('min','median','p95','max'),map(float,np.percentile(rewards,[0,50,95,100])))) if rewards else None,
             independent_test=None,density=None,fractional_ranking=[])
    # Compare reward magnitudes offline; not evidence of changed search outcomes.
    for cap in (100,1000,10000):
        vals=[min(cap,1/(l+1e-9)) for r in x for l in [val(r.get('loss'))] if l is not None and l>=0]
        if vals:res['reward_cap_%s_quantiles'%cap]=list(map(float,np.percentile(vals,[0,50,95,100])))
    if c>=5 and res['historical']:
        res['test_note']='Historical fractional objective differs; do not treat as revised benchmark.'
        return res
    if float(env.get('FP_X',2 if c>=5 else 1))!=(2 if c>=5 else 1) or float(env.get('FP_T',1))!=1:
        res['test_note']='Unsupported domain override: independent test skipped.'
        return res
    # Select exclusively by the recorded optimization/validation score, not test.
    candidates={}
    for r in x:
        if r.get('eval_status')!='optimized':continue
        loss=val(r.get('loss'));sol=r.get('solution','')
        if loss is None or not sol.startswith('u(x) = '):continue
        h=r['expression_hash']
        if h not in candidates or loss<candidates[h][0]:candidates[h]=(loss,sol[7:])
    ranked=sorted(candidates.items(),key=lambda z:(z[1][0],z[0]))
    if ranked:
        h,(score,expression)=ranked[0]
    else:
        if not res['historical']:
            res['test_note']='No successfully optimized candidate; do not certify penalty as a solution.'
            return res
        sol=summary.get('best_solution','')
        score=val(summary.get('best_loss'))
        if score is None or not sol.startswith('u(x) = ') or score>=10:return res
        expression=sol[7:];h=None
        # Original fitted text has a known w_1/w_10 substitution risk.
        res['test_note']='Historical summary solution as stored; verify printed coefficients against source logs.'
    res['selected']=dict(hash=h,recorded_selection_score=score,solution=expression)
    try:
        res['independent_test']=metrics(c,expression,alpha=alpha)
        res['density']=density(c,expression,alpha)
        if c>=5:
            pool=ranked[:10]
            for n in (25,50,100,200,400):
                ranks=[]
                for hh,(sc,ex) in pool:
                    m=metrics(c,ex,81,n,alpha)
                    ranks.append(dict(hash=hh,selection_score=sc,metrics=m))
                ranks.sort(key=lambda q: q['metrics']['score'] if q['metrics'] else float('inf'))
                res['fractional_ranking'].append(dict(n=n,ranking=ranks))
    except (ValueError,SyntaxError,OverflowError) as e:
        res['test_note']='Cannot certify fitted expression: '+str(e)
    return res
def main():
    p=argparse.ArgumentParser()
    p.add_argument('roots',nargs='*',default=['Fokker_Plank'])
    p.add_argument('--out',default='revision_report.json')
    args=p.parse_args()
    runs=sorted({f.parent.resolve() for r in args.roots for f in Path(r).rglob('run_config.csv')})
    results=[x for run in runs for x in [audit(run)] if x is not None]
    out=dict(L1_convergence=study(),runs=results,
             definitions={'all_request_hit_rate':'cache hits divided by actual solver requests; denominator changes with local filtering',
                          'cache_hits_per_generated_action':'cache hits divided by all generated actions',
                          'solver_evaluation_messages':'two point-to-point MPI messages per solver request; excludes novelty, migrations and control',
                          'local_rejection_fraction':'local rejections divided by all generated actions; not cache hits',
                          'service_fraction':'recorded evaluation service divided by root wall time; excludes logging and communication',
                          'request_to_receive':'same-host send-to-receive proxy; includes transport, not exact queue time',
                          'density':'manufactured fields need not be normalized probability densities'})
    Path(args.out).write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    flat=[]
    loads=[]
    for r in results:
        cfg=r['config']; m=r.get('independent_test') or {}; den=r.get('density') or {}
        flat.append(dict(path=r['path'],case=r['manuscript_case'],seed=cfg.get('seed'),
                         policy=cfg.get('policy','historical'),reward_cap=cfg.get('reward_cap'),
                         cache_disabled=cfg.get('disable_cache'),routing_disabled=cfg.get('disable_hash_routing'),
                         novelty_disabled=cfg.get('disable_novelty'),episodes=cfg.get('episodes'),
                         epochs=cfg.get('fp_epochs'),wall_seconds=cfg.get('wall_time_seconds'),
                         local_filter=cfg.get('local_reject','False'),
                         generated_actions=r['generated_actions'],local_rejections=r['locally_rejected_requests'],
                         local_rejection_fraction=r['local_rejection_fraction'],
                         solver_requests=r['solver_requests'],solver_evaluation_messages=r['solver_evaluation_messages'],
                         cache_hits=r['cache_hits'],cache_hits_per_action=r['cache_hits_per_generated_action'],
                         request_accounting_consistent=r['request_accounting_consistent'],
                         hit_rate=r['all_request_hit_rate'],optimizer_starts=r['optimizer_starts'],
                         avoided_optimizer_starts=r['avoided_optimizer_starts'],
                         selection_score=(r.get('selected') or {}).get('recorded_selection_score'),
                         test_mae=m.get('mae'),test_residual_mse=m.get('pde_mse'),
                         test_ic_mse=m.get('ic_mse'),test_bc_mse=m.get('bc_mse'),
                         minimum=den.get('minimum'),mass_mae=den.get('mass_mae'),
                         exploratory_fraction=r['actual_exploratory_fraction']))
        for rank,load in r['solver_load'].items():
            loads.append(dict(path=r['path'],case=r['manuscript_case'],seed=cfg.get('seed'),solver_rank=rank,**load))
    base=Path(args.out)
    for name,rows in [('_runs.csv',flat),('_solvers.csv',loads)]:
        if rows:
            with base.with_name(base.stem+name).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader();w.writerows(rows)
    print('Audited',len(results),'completed runs ->',args.out)
if __name__=='__main__':main()
