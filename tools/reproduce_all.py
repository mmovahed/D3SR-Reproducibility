"""Recompute the archived audits/plots without MPI, DDQN training or coefficient fitting."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"results/raw"
HIST=ROOT/"results/historical"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"regenerated")
    p.add_argument("--refinement",action="store_true",help="Also reevaluate 3056 fractional candidates at five L1 resolutions; potentially slower.")
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):env[k]="1"
    def run(script,*args):
        print(f"\n=== {script} ===",flush=True)
        subprocess.run([sys.executable,str(ROOT/"analysis"/script),*map(str,args)],cwd=ROOT,env=env,check=True)
    run("verify_policy.py",RAW/"core_300ep_3seeds.zip","--out",out/"random_search_ablation.csv")
    run("verify_cache.py",RAW,"--out",out)
    run("verify_reward.py",RAW,"--out",out)
    run("verify_novelty.py",RAW/"core_300ep_3seeds.zip","--historical-report",HIST/"old_results_report_runs.csv","--out",out)
    run("verify_routing.py",RAW/"core_300ep_3seeds.zip","--historical-directory",HIST,"--out",out)
    run("verify_classical_test.py","--raw",RAW/"case1_residual_2000ep_3seeds.zip","--historical",HIST/"old_results_report.json","--out",out/"classical")
    # reproduce_mass.py writes its two *_recomputed.csv next to the source files.
    run("reproduce_mass.py")
    for f in (ROOT/"analysis").glob("*_recomputed.csv"):f.replace(out/f.name)
    run("reproduce_revision_figures.py","--out",out/"figures")
    if a.refinement:run("reproduce_fractional_refinement.py","--raw-dir",RAW,"--out",out/"fractional_refinement")
    print("\nPASS: requested offline reproductions completed. Outputs:",out)
if __name__=="__main__":main()
