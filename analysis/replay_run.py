"""Replay a recorded experiment from its archived source; default is dry-run."""
import argparse,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true')
    p.add_argument('--id',type=int,help='One-based record number shown by --list.')
    p.add_argument('--execute',action='store_true',help='Actually launch MPI; may be expensive.')
    p.add_argument('--include-superseded',action='store_true',help='Explicit permission to replay obsolete experiments.')
    p.add_argument('--mpi',default='mpiexec')
    p.add_argument('--python',default=sys.executable)
    args=p.parse_args()
    records=json.loads((ROOT/'run_configurations.json').read_text())
    if args.list:
        for i,r in enumerate(records,1):
            c=r['configuration']
            print(i,r['label'],'Case'+str(r['manuscript_case']),'seed='+c['seed'],'MPI='+c['mpi_size'],r['status'])
        return
    if not args.id or not 1<=args.id<=len(records):p.error('Choose an ID from --list.')
    r=records[args.id-1]; c=r['configuration']
    cwd=ROOT.parent/'code'/r['source_snapshot']; script=cwd/r['source_entrypoint']
    if not script.is_file():p.error('Missing recorded implementation: '+str(script))
    supplied=c['environment_variables'].copy()
    # Explicitly restore flags and recorded hardware mode, including defaults
    # not present in the historical environment-variable record.
    for field in ('disable_cache','disable_novelty','disable_hash_routing','disable_migration'):
        supplied[field.upper()]='1' if c[field].lower()=='true' else '0'
    supplied['USE_CUDA']=c['use_cuda']
    supplied['FP_RUN_LABEL']='Replay_'+r['label']
    if 'local_reject' in c:supplied['FP_LOCAL_REJECT']='1' if c['local_reject'].lower()=='true' else '0'
    if 'policy' in c:supplied['FP_POLICY']=c['policy']
    if 'reward_cap' in c:supplied['FP_REWARD_CAP']=c['reward_cap']
    cmd=[args.mpi,'-n',c['mpi_size'],args.python,str(script)]
    print('STATUS:',r['status'],'\nSOURCE:',r['source_snapshot'],'\nCOMMAND:',subprocess.list2cmdline(cmd))
    print('RECORDED ENVIRONMENT:',json.dumps(supplied,indent=2))
    if not args.execute:return
    if r['status'].startswith('superseded') and not args.include_superseded:
        p.error('Superseded objective. No run started.')
    env={k:v for k,v in os.environ.items() if not (k.startswith('FP_') or k.startswith('DISABLE_') or k in ('SEED','NUM_ISLANDS','SOLVER_CACHE_MAX','NOVELTY_BETA','MIGRATE_EVERY','MIGRATE_PULL_EVERY','USE_CUDA'))}
    env.update(supplied)
    subprocess.run(cmd,cwd=str(cwd),env=env,check=True)
if __name__=='__main__':main()
