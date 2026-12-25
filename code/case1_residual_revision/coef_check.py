"""Small deterministic coefficient-fit check, not a symbolic-search campaign."""
import os,math,csv,importlib.util,argparse
from pathlib import Path
from case_paths import source_case_folder
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',USE_CUDA='0',
                  FP_NUM_X='50',FP_NUM_T='50',FP_TEST_X='40',FP_TEST_T='40',
                  FP_LR='1',FP_T='1',FP_X='1',FP_W_PDE='1',FP_W_IC='1',FP_W_BC='1')
import torch
from fp_core import CFGBasedModel,apply_rank_seed
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=1000)
    args=p.parse_args()
    os.environ['FP_EPOCHS']=str(args.epochs)
    torch.set_num_threads(1)
    rows=[]
    for case,expression in ((3,'x * exp(w_0 * t)'),(5,'x * x * exp(w_0 * t)')):
        src=Path(__file__).resolve().parent/'Fokker_Plank'/source_case_folder(case)/'Main.py'
        spec=importlib.util.spec_from_file_location('case%d'%case,str(src))
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        for seed in (2026,2027,2028):
            apply_rank_seed(seed)
            m=CFGBasedModel(expression)
            initial=[float(v.detach().item()) for v in m.weights.values()]
            score=float(mod.Solve(m))
            rows.append(dict(case=case,expression=expression,seed=seed,epochs=args.epochs,
                             initial=initial,loss=score,solution=m.getResult(),
                             optimizer_started=getattr(m,'optimization_started',False),
                             optimization_failed=getattr(m,'optimization_failed',False)))
    with open('coefficient_repeats.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('Six coefficient fits completed: coefficient_repeats.csv')
if __name__=='__main__':main()
