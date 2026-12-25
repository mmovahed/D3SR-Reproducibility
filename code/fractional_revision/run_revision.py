"""Explicit, resumable experiment groups; no automatic mass submission."""
import argparse,csv,os,subprocess,sys
from pathlib import Path
from case_paths import source_case_folder
ROOT=Path(__file__).resolve().parent
MAP={1:1,2:3,3:4,4:5,5:6,6:7}
ARMS={
 'legacy':{},'local_filter':{'FP_LOCAL_REJECT':'1'},'no_cache':{'DISABLE_CACHE':'1'},
 'round_robin':{'DISABLE_HASH_ROUTING':'1'},
 'no_novelty':{'DISABLE_NOVELTY':'1'},
 'random':{'FP_POLICY':'random'},
 'cap1000':{'FP_REWARD_CAP':'1000'},
 'learned':{'FP_POLICY':'learned','FP_REWARD_CAP':'1000'},
 'learned_no_novelty':{'FP_POLICY':'learned','FP_REWARD_CAP':'1000','DISABLE_NOVELTY':'1'},
}
GROUPS={
 'smoke':[(1,'legacy'),(5,'legacy'),(6,'legacy')],
 'fractional':[(5,'legacy'),(6,'legacy')],
 'core':[(2,a) for a in ('legacy','no_cache','round_robin','no_novelty','random')],
 'filter':[(2,'legacy'),(2,'local_filter')],
 'filter_case4':[(4,'legacy'),(4,'local_filter')],
 'case4':[(4,a) for a in ('legacy','no_cache','round_robin')],
 'reward':[(2,'cap1000')],
 'learned':[(2,a) for a in ('learned','learned_no_novelty')],
 'classical':[(c,'legacy') for c in (1,2,3,4)],
}
def plan(group,seeds,episodes,epochs,max_steps=30,selected_cases=None):
    rows=[]
    for case,arm in GROUPS[group]:
        if selected_cases is not None and case not in selected_cases:continue
        for seed in seeds:
            env={'FP_LOCAL_REJECT':'0','FP_POLICY':'legacy','FP_REWARD_CAP':'inf','DISABLE_CACHE':'0',
                 'DISABLE_HASH_ROUTING':'0','DISABLE_NOVELTY':'0','DISABLE_MIGRATION':'0',
                 'FP_SEED':str(seed),'FP_RL_EPISODES':str(episodes),'FP_MAX_STEPS':str(max_steps),
                 'FP_EPOCHS':str(epochs),'FP_NUM_X':'50','FP_NUM_T':'50',
                 'FP_TEST_X':'40','FP_TEST_T':'40','FP_LR':'1','FP_ALPHA':'0.9',
                 'FP_T':'1','FP_X':'2' if case>=5 else '1',
                 'FP_W_PDE':'1','FP_W_IC':'1','FP_W_BC':'1','USE_CUDA':'0',
                 'NOVELTY_BETA':'0.9','MIGRATE_EVERY':'20000','MIGRATE_PULL_EVERY':'20000',
                 'SOLVER_CACHE_MAX':'50000','NUM_ISLANDS':'2',
                 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                 'NUMEXPR_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}
            env.update(ARMS[arm])
            if group=='smoke':
                env.update(FP_RL_EPISODES='20',FP_MAX_STEPS='12',FP_EPOCHS='2',FP_NUM_X='8',FP_NUM_T='8',FP_TEST_X='9',FP_TEST_T='9')
            label='Rev_%s_%s_s%d_e%s_k%s_m%s'%(group,arm,seed,env['FP_RL_EPISODES'],env['FP_EPOCHS'],env['FP_MAX_STEPS'])
            env['FP_RUN_LABEL']=label
            rows.append((MAP[case],label,env))
    # Balanced paired order. Use this same order for timing comparisons.
    if group in ('filter','filter_case4'):
        seed_order={str(seed):i for i,seed in enumerate(seeds)}
        rows.sort(key=lambda row:(seed_order[row[2]['FP_SEED']],
                                 int(row[2]['FP_LOCAL_REJECT']) ^ (int(row[2]['FP_SEED']) % 2)))
    return rows
def complete(c,label):
    return any(p.stat().st_size>0 and (p.parent/'summary.csv').exists()
               and sum(1 for _ in p.open(encoding='utf-8'))>=2
               for p in (ROOT/'Fokker_Plank'/source_case_folder(c)/label).glob('*/run_config.csv'))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=GROUPS,required=True)
    p.add_argument('--seeds',help='Comma-separated. Fractional/smoke defaults to 2026; other groups 2026,2027,2028.')
    p.add_argument('--episodes',type=int,default=2000)
    p.add_argument('--epochs',type=int,default=1000)
    p.add_argument('--max-steps',type=int,default=30)
    p.add_argument('--cases',help='Optional manuscript case list, e.g. 6')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--emit',help='Write shell-consumable TSV for Sarmaad; do not run.')
    p.add_argument('--mpi',default='mpiexec')
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--force',action='store_true')
    args=p.parse_args()
    seeds=[int(v) for v in (args.seeds or ('2026' if args.group in ('smoke','fractional') else '2026,2027,2028')).split(',')]
    if min(args.episodes,args.epochs,args.max_steps)<1 or args.max_steps>30: p.error('positive budget required')
    selected_cases=[int(v) for v in args.cases.split(',')] if args.cases else None
    rows=plan(args.group,seeds,args.episodes,args.epochs,args.max_steps,selected_cases)
    if not rows:p.error('No runs match the selected group/cases')
    print('Planned:',len(rows),'runs, five MPI ranks each.',flush=True)
    if args.emit:
        with open(args.emit,'w',encoding='utf-8',newline='\n') as f:
            for c,label,env in rows:
                if args.force or not complete(c,label):
                    f.write('%d\t%s\t%s\n'%(c,label,' '.join(k+'='+v for k,v in sorted(env.items()))))
        return
    if args.group=='smoke' and not args.dry_run:
        subprocess.run([args.python,'smoke_physics.py'],cwd=str(ROOT),check=True)
    for c,label,env in rows:
        cmd=[args.mpi,'-n','5',args.python,str(ROOT/'Fokker_Plank'/source_case_folder(c)/'Main.py')]
        print('Case%d'%c,label,flush=True)
        if args.dry_run:continue
        if not args.force and complete(c,label):
            print('Already complete; skipping',flush=True)
            continue
        proc_env=os.environ.copy();proc_env.update(env)
        subprocess.run(cmd,cwd=str(ROOT),env=proc_env,check=True)
        if not complete(c,label):raise RuntimeError('No completed config for '+label)
    if not args.dry_run:
        subprocess.run([args.python,'audit_results.py','Fokker_Plank','--out','revision_report.json'],cwd=str(ROOT),check=True)
        if args.group in ('filter','filter_case4'):
            subprocess.run([args.python,'compare_filter.py','--group',args.group,'--seeds',','.join(str(v) for v in seeds),
                            '--episodes',str(args.episodes),'--epochs',str(args.epochs),
                            '--max-steps',str(args.max_steps)],cwd=str(ROOT),check=True)
if __name__=='__main__':main()
