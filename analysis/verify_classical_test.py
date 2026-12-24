"""Reevaluate frozen classical expressions on independent shifted grids.

No MPI/training. Optionally reconstruct the Case 1 pool and the
historical classical records from the supplied archived logs.
The primary Case 1 choice is the run summary's online winner; the
pre-existing audit's (loss, hash) tie rule is assessed separately.
"""
import argparse,ast,csv,hashlib,io,json,math,sys,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def read(path):
 with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
 with open(path,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def extract(raw,historical,patch,out):
 pool=[];selected=[];configs=[];audit=[]
 source_hash=hashlib.sha256(patch.read_bytes()).hexdigest()
 assert source_hash.startswith('fc1c6b8118')
 with zipfile.ZipFile(raw) as z:
  assert z.testzip() is None
  def zr(n):
   with z.open(n) as f:return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline='')))
  names=sorted(n for n in z.namelist() if n.endswith('/run_config.csv'))
  assert len(names)==3
  for n in names:
   c=zr(n)[-1];seed=int(c['seed']);env=ast.literal_eval(c['environment_variables']);label=env['FP_RUN_LABEL']
   assert label==f'Rev_case1_residual_{source_hash[:10]}_legacy_s{seed}_e2000_k1000_m30'
   expected=dict(case='Case1',policy='legacy',mpi_size='5',num_solvers='2',num_workers='2',num_islands='2',episodes='2000',max_steps='30',fp_epochs='1000',novelty_beta='0.9',use_cuda='0',disable_novelty='False',disable_cache='False',disable_hash_routing='False',disable_migration='False')
   assert all(c[k]==v for k,v in expected.items()),c
   assert all(float(env[k])==v for k,v in {'FP_NUM_X':50,'FP_NUM_T':50,'FP_TEST_X':40,'FP_TEST_T':40,'FP_X':1,'FP_T':1,'FP_W_PDE':1,'FP_W_IC':1,'FP_W_BC':1}.items())
   d=n.rsplit('/',1)[0];run_id='Case1/'+d
   ep=zr(d+'/episode_log.csv')
   assert {(int(r['rank']),int(r['episode'])) for r in ep}=={(rank,i) for rank in (3,4) for i in range(1,2001)} and len(ep)==4000
   rows=zr(d+'/expression_log.csv');solvers=zr(d+'/solver_log.csv');summ=zr(d+'/summary.csv')[-1]
   assert len(rows)==int(summ['total_generated_expressions'])==len(solvers)
   candidates={};matches=[]
   for r in rows:
    if r['eval_status']!='optimized':continue
    score=float(r['loss']);ex=r['solution'];h=r['expression_hash']
    assert math.isfinite(score) and score>=0 and ex.startswith('u(x) = ') and h
    if ex==summ['best_solution'] and score==float(summ['best_loss']):matches.append(r)
    if h not in candidates or score<candidates[h][0]:candidates[h]=(score,ex[7:])
   ranked=sorted(candidates.items(),key=lambda z:(z[1][0],z[0]))
   assert matches and ranked[0][1][0]==float(summ['best_loss'])==0
   assert int(summ['total_cache_hits'])+int(summ['total_cache_misses'])==len(rows)
   for h,(score,ex) in ranked:pool.append(dict(case=1,seed=seed,hash=h,recorded_selection_score=score,expression=ex))
   for choice,h,ex in [('online_summary',matches[0]['expression_hash'],summ['best_solution'][7:]),('audit_hash_tie',ranked[0][0],ranked[0][1][1])]:
    selected.append(dict(case=1,seed=seed,run_id=run_id,label='ResidualRerun',choice=choice,hash=h,selection_score=float(summ['best_loss']),expression=ex,
     episode_to_best=summ['episode_to_best'] if choice=='online_summary' else '',time_to_best=summ['time_to_best'] if choice=='online_summary' else '',wall_seconds=c['wall_time_seconds']))
   config={k:v for k,v in c.items() if k not in ('hostname','command_line','start_time','end_time')}
   config['environment_variables']=env
   configs.append(dict(run_id=run_id,label=label,source_snapshot='case1_residual_revision',source_entrypoint='Fokker_Plank/Case1/Main.py',manuscript_case=1,status='active_revision',configuration=config,audit_source='case1_run_audit.json',expected_source_sha256=source_hash))
   audit.append(dict(seed=seed,run_id=run_id,source_sha256=source_hash,label_hash_matches=True,episodes_per_worker=2000,episode_log_rows=len(ep),generated_actions=len(rows),solver_requests=len(solvers),successful_distinct_hashes=len(ranked),zero_score_hashes=sum(score==0 for _,(score,_) in ranked),best_loss=0,summary_episode=int(summ['episode_to_best']),summary_seconds=float(summ['time_to_best']),wall_seconds=float(c['wall_time_seconds']),cache_hits=int(summ['total_cache_hits']),cache_hit_rate=float(summ['cache_hit_ratio']),online_hash=matches[0]['expression_hash'],audit_hash=ranked[0][0]))
 assert {r['seed'] for r in audit}=={2026,2027,2028}
 document=json.loads(historical.read_text())
 for r in document['runs']:
  c=int(r['manuscript_case'])
  if c not in (2,3,4):continue
  pp=Path(r['path'].replace('\\','/'));label=pp.parent.name
  if label!='PaperAccuracy' and not(c==2 and label=='PaperSeeds'):continue
  selected.append(dict(case=c,seed=int(r['config']['seed']),run_id='/'.join(pp.parts[-3:]),label=label,choice='online_summary',hash='',selection_score=r['selected']['recorded_selection_score'],expression=r['selected']['solution'],episode_to_best='',time_to_best='',wall_seconds=r['config']['wall_time_seconds']))
 assert len(selected)==12,selected
 write(out/'classical_selected_candidates.csv',selected)
 write(out/'case1_candidate_pool.csv',pool)
 (out/'case1_run_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 (out/'case1_configurations.json').write_text(json.dumps(configs,indent=2)+'\n')
 return selected
def assess(records,metrics,density,out):
 rows=[];mass=[];curves=[]
 for r in records:
  case=int(r['case']);seed=int(r['seed']);ex=r['expression'];m=metrics(case,ex)
  assert m is not None
  d=density(case,ex,.9)
  assert d is not None
  rows.append({**r,**m})
  if r['choice']=='online_summary' and (case==1 or r['label']=='PaperAccuracy'):
   mass.append(dict(case=case,seed=seed,source_case='Case'+str({1:1,2:3,3:4,4:5}[case]),run_id=r['run_id'],selection_score=r['selection_score'],expression=ex,minimum=d['minimum'],negative_fraction=d['negative_fraction'],mass_initial=d['mass'][0],mass_final=d['mass'][-1],reference_mass_initial=d['reference_mass'][0],reference_mass_final=d['reference_mass'][-1],mass_mae=d['mass_mae']))
   for t,y,ref in zip(d['time'],d['mass'],d['reference_mass']):
    curves.append(dict(case=case,seed=seed,time=t,mass=y,reference_mass=ref,absolute_error=abs(y-ref)))
 write(out/'classical_independent_test.csv',rows)
 write(out/'classical_mass_diagnostics.csv',mass)
 write(out/'classical_mass_trajectories.csv',curves)
 for r in rows:print(r['case'],r['seed'],r['label'],r['choice'],'MAE',r['mae'],'PDE',r['pde_mse'],'IC',r['ic_mse'],'BC',r['bc_mse'])
def verify_pool(pool,components,numpy_grid,out):
    # The original ranking grid is exactly the same 40 x 40 endpoint
    # grid as the patched scorer; use double arithmetic for an audit.
    g=numpy_grid(1,40,40,'train')
    rows=[]
    for r in pool:
        with np.errstate(all='ignore'):
            comp,u=components(1,r['expression'],{},g,np)
        score=float(sum(comp));mae=float(np.mean(np.abs(u-g['ref'])))
        rows.append(dict(case=1,seed=r['seed'],hash=r['hash'],recorded_selection_score=r['recorded_selection_score'],recomputed_residual_score=score if math.isfinite(score) else '',reference_mae_on_ranking_grid=mae if math.isfinite(mae) else ''))
    write(out/'case1_ranking_score_audit.csv',rows)
    a=np.array([float(r['recorded_selection_score']) for r in rows if r['recomputed_residual_score']!=''])
    b=np.array([float(r['recomputed_residual_score']) for r in rows if r['recomputed_residual_score']!=''])
    v=np.array([float(r['reference_mae_on_ranking_grid']) for r in rows if r['recomputed_residual_score']!=''])
    print('Recorded score vs float64 residual: median absolute error',np.median(abs(a-b)),'vs reference MAE',np.median(abs(a-v)),'finite',len(a),'of',len(rows))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--raw',type=Path);p.add_argument('--historical',type=Path);p.add_argument('--patch',type=Path,default=HERE.parent/'code/case1_residual_revision/Fokker_Plank/Case1/Main.py');p.add_argument('--data',type=Path,default=HERE);p.add_argument('--out',type=Path,default=Path('classical_test'));p.add_argument('--audit-source',type=Path,default=HERE.parent/'code/fractional_revision');args=p.parse_args()
 args.out.mkdir(exist_ok=True,parents=True);sys.path.insert(0,str(args.audit_source.resolve()))
 from audit_results import metrics,density
 from audit.physics import components,numpy_grid
 if args.raw:
  assert args.historical
  records=extract(args.raw,args.historical,args.patch,args.out)
  pool=read(args.out/'case1_candidate_pool.csv')
 else:
  records=read(args.data/'classical_selected_candidates.csv');pool=read(args.data/'case1_candidate_pool.csv')
 assess(records,metrics,density,args.out);verify_pool(pool,components,numpy_grid,args.out)
 print('PASS: independent test and ranking score audit.')
if __name__=='__main__':main()
