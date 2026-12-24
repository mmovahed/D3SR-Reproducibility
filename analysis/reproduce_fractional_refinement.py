"""Reproduce the R1-C4 uniform-step L1 and fixed-candidate study.

Only NumPy and the saved symbolic expressions are required. No MPI, DDQN,
coefficient optimization or data-dependent candidate changes. Matplotlib
is needed only for the figure. With --raw-dir verify/re-extract the pool
from the two original 2000-episode archive ZIPs. Default reads saved CSV.
"""
import os
# Set before numpy is imported; this experiment is single-thread postprocessing.
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[v]='1'
import argparse, ast, csv, io, math, sys, zipfile
from pathlib import Path
import numpy as np
ALPHA=.9
GRIDS=(40,80,160,320,640)
BASE=40
HERE=Path(__file__).resolve().parent
def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    assert rows
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def zipread(z,name):
    with z.open(name) as f:return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')))
def extract(raw):
    pool=[]
    for case in (5,6):
        path=raw/('fractional_case%d_2000ep_3seeds.zip'%case)
        with zipfile.ZipFile(path) as z:
            configs=sorted(n for n in z.namelist() if n.endswith('/run_config.csv'))
            assert len(configs)==3
            for name in configs:
                cfg=zipread(z,name)[-1];env=ast.literal_eval(cfg['environment_variables'])
                seed=int(cfg['seed'])
                assert cfg['case']=='Case%d'%(case+1)
                assert cfg['episodes']=='2000' and cfg['fp_epochs']=='1000' and cfg['mpi_size']=='5'
                assert cfg['physics_revision']=='corrected_fractional'
                assert all(float(env[k])==v for k,v in {'FP_ALPHA':ALPHA,'FP_X':2,'FP_T':1,'FP_TEST_X':BASE,'FP_TEST_T':BASE,'FP_W_PDE':1,'FP_W_IC':1,'FP_W_BC':1}.items())
                cand={}
                log=name.removesuffix('run_config.csv')+'expression_log.csv'
                for row in zipread(z,log):
                    if row['eval_status']!='optimized':continue
                    loss=float(row['loss']);ex=row['solution'];h=row['expression_hash']
                    assert np.isfinite(loss) and loss>=0 and ex.startswith('u(x) = ') and h
                    if h not in cand or loss<cand[h][0]:cand[h]=(loss,ex[7:])
                for h,(score,ex) in sorted(cand.items(),key=lambda z:(z[1][0],z[0])):
                    pool.append(dict(case=case,seed=seed,hash=h,recorded_selection_score=score,expression=ex))
    assert {(r['case'],r['seed']) for r in pool}=={(c,s) for c in (5,6) for s in (2026,2027,2028)}
    return pool

def convergence(l1_matrix,mittag_leffler):
    out=[]
    prev={}
    for n in GRIDS:
        t=np.linspace(0,1,n+1);H=l1_matrix(n,ALPHA);tpos=t[1:]
        t2=np.diff(t*t)@H; linear=np.diff(t)@H
        ml=mittag_leffler(t,ALPHA);mlerr=np.abs(np.diff(ml)@H-ml[1:])
        mask=tpos>=.1-1e-14
        r=dict(n=n,dt=1/n,t2_max=float(np.max(np.abs(t2-2*tpos**(2-ALPHA)/math.gamma(3-ALPHA)))),
            linear_max=float(np.max(np.abs(linear-tpos**(1-ALPHA)/math.gamma(2-ALPHA)))),
            ml_max_all=float(mlerr.max()),ml_max_away=float(mlerr[mask].max()),
            ml_first_step=float(mlerr[0]),ml_rmse_all=float(np.sqrt(np.mean(mlerr**2))))
        for k in ('t2_max','ml_max_away','ml_rmse_all'):
            r[k+'_order']=math.log2(prev[k]/r[k]) if prev else ''
        prev=r;out.append(r)
    return out

def evaluate_pool(pool,evaluate,l1_matrix,mittag_leffler):
    # The finest candidate function and analytic spatial derivatives are sampled
    # once. Every nested grid is a subset of those physical points.
    x=np.linspace(0,2,BASE)[:,None]
    ts=np.linspace(0,1,GRIDS[-1]+1)[None,:]
    grids={}
    for n in GRIDS:
        stride=GRIDS[-1]//n; t=ts[:,::stride];tp=t[:,1:]
        grids[n]=(stride,t,l1_matrix(n,ALPHA),np.exp(tp),
            (1+x*x)*tp**(1-ALPHA)/math.gamma(2-ALPHA)-(1+2*x*tp)-2*tp)
    ref_ml=mittag_leffler(ts,ALPHA)
    rows=[]
    for i,r in enumerate(pool):
        case=int(r['case'])
        try:
            with np.errstate(all='ignore'):
                u,ux,uxx,_=evaluate(r['expression'],x,ts,{},np)
            assert u.shape==(BASE,GRIDS[-1]+1)
        except (ValueError,SyntaxError,OverflowError,FloatingPointError):
            u=ux=uxx=np.full((BASE,GRIDS[-1]+1),np.nan)
        for n in GRIDS:
            stride,t,H,exp_t,f=grids[n]
            v=u[:,::stride];vx=ux[:,::stride];vxx=uxx[:,::stride]
            common=n//BASE
            with np.errstate(all='ignore'):
                d=np.diff(v,axis=1)@H
                if case==5:
                    res=d-vx[:,1:]-vxx[:,1:]-f
                    ic=x[:,0]; left=t.ravel();right=2+5*t.ravel()
                else:
                    res=d-(1+x)*vx[:,1:]-exp_t*x*x*vxx[:,1:]
                    ic=(1+x)[:,0];left=ref_ml[:,::stride].ravel();right=3*left
                icerr=np.mean((v[:,0]-ic)**2)
                b1=(v[0,:]-left)**2;b2=(v[-1,:]-right)**2
                pde_full=np.mean(res**2)
                # Retain exactly t=1/40,...,1 and the original BC nodes.
                pde_common=np.mean(res[:,common-1::common]**2)
                bc_full=np.mean(b1)+np.mean(b2)
                bc_common=np.mean(b1[::common])+np.mean(b2[::common])
                score_full=pde_full+icerr+bc_full;score_common=pde_common+icerr+bc_common
            row={k:r[k] for k in ('case','seed','hash','recorded_selection_score')}
            row.update(n=n,dt=1/n)
            for k,val in [('pde_common',pde_common),('pde_full',pde_full),('ic',icerr),('bc_common',bc_common),('bc_full',bc_full),('score_common',score_common),('score_full',score_full)]:
                row[k]=float(val) if np.isfinite(val) else ''
            rows.append(row)
        if (i+1)%500==0:print(f'  Evaluated {i+1}/{len(pool)} structures',flush=True)
    return rows

def compare_ranks(pool,rows):
    out=[]
    selected=[]
    for case in (5,6):
        for seed in (2026,2027,2028):
            p=[r for r in pool if int(r['case'])==case and int(r['seed'])==seed]
            p=sorted(p,key=lambda r:(float(r['recorded_selection_score']),r['hash']))
            orig=p[0]
            rr=[r for r in rows if int(r['case'])==case and int(r['seed'])==seed]
            grids={n:{r['hash']:r for r in rr if r['n']==n} for n in GRIDS}
            # Score non-finite candidates as invalid (excluded from finite ranks).
            # Record counts; do not silently discard the originally selected candidate.
            base=grids[BASE]
            assert len(base)==len(p)
            top10=set(r['hash'] for r in p[:10])
            for n in GRIDS:
                g=grids[n];s=g[orig['hash']]
                result=dict(case=case,seed=seed,n=n,dt=1/n,pool=len(p),recorded_best_hash=orig['hash'],recorded_best_loss=float(orig['recorded_selection_score']))
                for mode in ('common','full'):
                    k='score_'+mode
                    ranked=sorted((r for r in g.values() if r[k]!=''),key=lambda r:(r[k],r['hash']))
                    assert ranked and s[k]!=''
                    rank=next(i+1 for i,r in enumerate(ranked) if r['hash']==orig['hash'])
                    baseline=sorted((r for r in base.values() if r[k]!=''),key=lambda r:(r[k],r['hash']))
                    baseline10=[r['hash'] for r in baseline[:10]]
                    refined10=[r['hash'] for r in ranked[:10]]
                    result.update({mode+'_finite':len(ranked),mode+'_selected_rank':rank,mode+'_winner_hash':ranked[0]['hash'],
                        mode+'_winner_score':ranked[0][k],mode+'_top10_overlap':len(top10&set(refined10)),
                        mode+'_base_top10_overlap':len(set(baseline10)&set(refined10)),
                        mode+'_base_top10_order_identical':baseline10==refined10,
                        mode+'_selected_score':s[k],mode+'_selected_pde':s['pde_'+mode]})
                out.append(result)
                selected.append(dict(case=case,seed=seed,n=n,dt=1/n,hash=orig['hash'],recorded_selection_score=orig['recorded_selection_score'],
                    pde_common=s['pde_common'],pde_full=s['pde_full'],ic=s['ic'],bc_common=s['bc_common'],bc_full=s['bc_full'],score_common=s['score_common'],score_full=s['score_full']))
            print(f'Case {case}, seed {seed}: {len(p)} structures; final ranks common/full {out[-1]["common_selected_rank"]}/{out[-1]["full_selected_rank"]}; finite {out[-1]["full_finite"]}',flush=True)
    return out,selected

def plot(convergence_rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.3,3.55),layout='constrained')
    d=np.array([r['dt'] for r in convergence_rows]); v=lambda k:np.array([r[k] for r in convergence_rows])
    ax.loglog(d,v('t2_max'),'o-',color='#24618e',label=r'$t^2$: maximum error')
    ax.loglog(d,v('ml_max_all'),'s-',color='#b85c24',label=r'$E_\alpha(t^\alpha)$: all $t>0$')
    ax.loglog(d,v('ml_max_away'),'^-',color='#24806b',label=r'$E_\alpha(t^\alpha)$: $t\geq 0.1$')
    ax.loglog(d,0.65*v('t2_max')[0]*(d/d[0])**(2-ALPHA),'--',color='#777777',label=r'$O(\Delta t^{1.1})$ guide')
    ax.set_xlabel(r'Time step $\Delta t$');ax.set_ylabel('Maximum absolute derivative error')
    ax.grid(which='major',alpha=.3);ax.legend(loc='best',frameon=False)
    ax.set_xticks(d,[f'$1/{n}$' for n in GRIDS]);ax.minorticks_off()
    fig.savefig(out/'Fig7_L1Convergence.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(out/'Fig7_L1Convergence.png',bbox_inches='tight',pad_inches=.05,dpi=180)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path)
    parser.add_argument('--pool',type=Path,default=HERE/'fractional_candidate_pool.csv')
    parser.add_argument('--audit-source',type=Path,default=HERE.parent/'code/fractional_revision')
    parser.add_argument('--out',type=Path,default=Path('fractional_refinement'))
    parser.add_argument('--no-plot',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.audit_source.resolve()))
    from audit.grammar import evaluate
    from audit.physics import l1_matrix,mittag_leffler
    if args.raw_dir:
        pool=extract(args.raw_dir)
        if args.pool.exists():
            existing=read_csv(args.pool)
            assert [(int(r['case']),int(r['seed']),r['hash'],float(r['recorded_selection_score']),r['expression']) for r in existing]==[(r['case'],r['seed'],r['hash'],r['recorded_selection_score'],r['expression']) for r in pool]
        write_csv(args.out/'fractional_candidate_pool.csv',pool)
    else:
        pool=read_csv(args.pool)
    print(f'Evaluating {len(pool)} distinct case/seed/hash records at {GRIDS}',flush=True)
    cv=convergence(l1_matrix,mittag_leffler)
    write_csv(args.out/'l1_convergence.csv',cv)
    rows=evaluate_pool(pool,evaluate,l1_matrix,mittag_leffler)
    ranks,selected=compare_ranks(pool,rows)
    write_csv(args.out/'fractional_candidate_refinement.csv',rows)
    write_csv(args.out/'fractional_rank_summary.csv',ranks)
    write_csv(args.out/'fractional_selected_refinement.csv',selected)
    if not args.no_plot:plot(cv,args.out)
    print('PASS: L1 study and all fixed-pool evaluations completed.',flush=True)
if __name__=='__main__':main()
