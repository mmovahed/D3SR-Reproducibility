"""Paired filter experiment report. Read logs, never change selected candidates."""
import argparse
import json
import math
from pathlib import Path
from case_paths import source_case_folder
from audit_results import audit, read, true

ROOT=Path(__file__).resolve().parent
CASES={"filter":3, "filter_case4":5}

def load_run(group, arm, seed, episodes, epochs, steps, root=ROOT, case=None):
    if case is None:case=CASES[group]
    label="Rev_%s_%s_s%d_e%d_k%d_m%d"%(group,arm,seed,episodes,epochs,steps)
    folder=Path(root)/"Fokker_Plank"/source_case_folder(case)/label
    runs=[p.parent for p in sorted(folder.glob("*/run_config.csv")) if read(p) and read(p.parent/"summary.csv")]
    if not runs:raise ValueError("Missing complete run: "+label)
    # Never choose by error or runtime: last completed run by timestamp.
    run=runs[-1]
    result=audit(run)
    if result is None:raise ValueError("Missing logs: "+label)
    cfg=result["config"]
    if str(cfg["seed"])!=str(seed) or str(cfg["episodes"])!=str(episodes) or str(cfg["fp_epochs"])!=str(epochs) or str(cfg["max_steps"])!=str(steps):
        raise ValueError("Configuration mismatch: "+label)
    if true(cfg.get("local_reject")) != (arm=="local_filter"):
        raise ValueError("Filter flag mismatch: "+label)
    if not result["request_accounting_consistent"]:
        raise ValueError("Request accounting mismatch: "+label)
    if not read(run/"solver_log.csv"):
        # A tiny filter smoke can have zero routed requests; full tests should
        # not be counted if there is no eligible work at all.
        raise ValueError("No routed evaluations: "+label)
    rows=read(run/"expression_log.csv")
    if len({(r["rank"],r["episode"],r["step"]) for r in rows})!=len(rows):
        raise ValueError("Duplicate worker action keys: "+label)
    for r in rows:
        local=true(r.get("locally_rejected"))
        if local and (r["eval_status"] not in ("invalid","incomplete")
                      or true(r.get("valid_expression")) or float(r["loss"])!=100
                      or r["assigned_solver"]!="-1" or r.get("from_cache","")!=""):
            raise ValueError("Local guard contract violation: "+label)
        if arm=="local_filter" and local!= (not true(r.get("valid_expression"))):
            raise ValueError("Filter did not exactly match original validity guard: "+label)
    if arm=="legacy" and result["locally_rejected_requests"]:
        raise ValueError("Baseline bypassed requests: "+label)
    result["completed_run_candidates"]=len(runs)
    return result,rows

def trace_comparison(base,filt):
    def keyed(rows):
        return {(r["rank"],r["episode"],r["step"]):r for r in rows}
    a,b=keyed(base),keyed(filt)
    all_keys=set(a)|set(b); matched=set(a)&set(b)
    same_expr=same_loss=same_reward=same_novelty=same_solution=same_planned=0
    for k in matched:
        x,y=a[k],b[k]
        if x["expression_hash"]!=y["expression_hash"]:continue
        same_expr+=1
        same_loss+=math.isclose(float(x["loss"]),float(y["loss"]),rel_tol=1e-8,abs_tol=1e-12)
        same_reward+=math.isclose(float(x["reward"]),float(y["reward"]),rel_tol=1e-8,abs_tol=1e-12)
        same_novelty+=float(x["novelty"])==float(y["novelty"])
        same_solution+=x.get("solution","")==y.get("solution","")
        same_planned+=x.get("planned_solver",x.get("assigned_solver"))==y.get("planned_solver",y.get("assigned_solver"))
    return dict(union_action_keys=len(all_keys),common_action_keys=len(matched),
                matching_expression_actions=same_expr,matching_loss_given_same_expression=same_loss,
                matching_reward_given_same_expression=same_reward,matching_novelty_given_same_expression=same_novelty,
                matching_solution_given_same_expression=same_solution,matching_planned_solver_given_same_expression=same_planned,
                identical_expression_trace=(same_expr==len(all_keys)),
                identical_expression_and_loss_trace=(same_expr==same_loss==len(all_keys)),
                identical_expression_and_reward_trace=(same_expr==same_reward==len(all_keys)))

def compact(r):
    cfg=r["config"];test=r.get("independent_test") or {};selected=r.get("selected") or {}
    return dict(
        path=r["path"],local_filter=true(cfg.get("local_reject")),
        generated_actions=r["generated_actions"],local_rejections=r["locally_rejected_requests"],
        local_rejection_fraction=r["local_rejection_fraction"],
        original_guard_rejection_fraction=r["original_guard_rejection_fraction"],
        solver_requests=r["solver_requests"],solver_evaluation_messages=r["solver_evaluation_messages"],
        cache_hits=r["cache_hits"],routed_cache_hit_rate=r["all_request_hit_rate"],
        cache_hits_per_generated_action=r["cache_hits_per_generated_action"],
        optimizer_starts=r["optimizer_starts"],avoided_optimizer_starts=r["avoided_optimizer_starts"],
        wall_seconds=float(cfg["wall_time_seconds"]),selection_score=selected.get("recorded_selection_score"),
        best_expression=selected.get("solution"),test_mae=test.get("mae"),test_residual_mse=test.get("pde_mse"),
        request_accounting_consistent=r["request_accounting_consistent"],completed_run_candidates=r["completed_run_candidates"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",choices=list(CASES),default="filter")
    p.add_argument("--seeds",default="2026")
    p.add_argument("--episodes",type=int,default=300)
    p.add_argument("--epochs",type=int,default=1000)
    p.add_argument("--max-steps",type=int,default=30)
    p.add_argument("--out",default="filter_report.json")
    args=p.parse_args()
    pairs=[]
    for seed in [int(v) for v in args.seeds.split(",")]:
        args_shared=(seed,args.episodes,args.epochs,args.max_steps)
        base,br=load_run(args.group,"legacy",*args_shared)
        filt,fr=load_run(args.group,"local_filter",*args_shared)
        # Compare actual matching configurations, disregarding only arm and run label.
        import ast
        def env(r):
            e=ast.literal_eval(r["config"]["environment_variables"])
            return {k:v for k,v in e.items() if k not in ("FP_LOCAL_REJECT","FP_RUN_LABEL")}
        if env(base)!=env(filt):raise ValueError("Environment differs across paired arms")
        for key in ("hostname","os","python_version","pytorch_version","mpi_size","num_solvers","num_workers"):
            if base["config"].get(key)!=filt["config"].get(key):
                raise ValueError("Runtime differs across paired arms: "+key)
        b,f=compact(base),compact(filt)
        pair=dict(seed=seed,baseline=b,filtered=f,
                  trace=trace_comparison(br,fr),
                  actual_solver_request_reduction_fraction=1-f["solver_requests"]/b["solver_requests"],
                  within_filtered_run_local_rejection_fraction=f["local_rejection_fraction"],
                  observed_wall_speedup=b["wall_seconds"]/f["wall_seconds"])
        pairs.append(pair)
        print("Seed",seed,"solver requests",b["solver_requests"],"->",f["solver_requests"],
              "local rejects",f["local_rejections"],"observed wall speedup",round(pair["observed_wall_speedup"],3),flush=True)
    out=dict(design="paired original guard vs opt-in local guard; all other run settings held fixed",
             limitations=["Novelty order may differ under asynchronous MPI; exact search trace is measured, not assumed.",
                          "Counts of evaluation messages exclude root novelty and other MPI traffic.",
                          "Routed cache hit rate has a different denominator from baseline.",
                          "Single seed gives a pilot, not a population speedup estimate."],
             group=args.group,episodes=args.episodes,epochs=args.epochs,max_steps=args.max_steps,pairs=pairs)
    Path(args.out).write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
    print("Saved",args.out,flush=True)
if __name__=="__main__":main()
