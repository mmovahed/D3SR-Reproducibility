"""Run only the corrected fractional cases, pilot first, full only explicitly."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from case_paths import source_case_folder
from statistics import median

from run_revision import plan, complete, ROOT


def load_one(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return next(csv.DictReader(f))


def get_results(c, label, episodes, backend):
    root = ROOT / "Fokker_Plank" / source_case_folder(c) / label
    paths = sorted(p for p in root.glob("*/run_config.csv") if p.with_name("summary.csv").exists()
                   and p.with_name("solver_log.csv").exists())
    if not paths:
        raise RuntimeError("Missing complete raw logs for " + label)
    config_path = paths[-1]
    config = load_one(config_path)
    summary = load_one(config_path.with_name("summary.csv"))
    assert int(config["episodes"]) == episodes and int(config["fp_epochs"]) == 1000
    assert config["local_reject"] == "False" and config["policy"] == "legacy"
    with config_path.with_name("solver_log.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    fits = [r for r in records if r["from_cache"].lower() == "false" and r["eval_status"] in ("optimized", "optimization_failed")]
    fit_times = [float(r["solver_solve_time_seconds"]) for r in fits]
    wall = float(config["wall_time_seconds"])
    return dict(manuscript_case=c-1, source_case=c, backend=backend, episodes=episodes,
                fp_epochs=1000, wall_seconds=wall, wall_minutes=wall/60,
                generated_actions=int(summary["total_generated_expressions"]),
                solver_requests=len(records), optimizer_starts=len(fits),
                optimizer_successes=sum(r["eval_status"] == "optimized" for r in fits),
                optimizer_service_seconds=sum(fit_times), median_fit_seconds=median(fit_times) if fit_times else None,
                extrapolated_2000_hours=wall*2000/episodes/3600 if len(fits)>=5 else None,
                best_loss=summary["best_loss"], best_solution=summary["best_solution"],
                source_directory=str(config_path.parent.relative_to(ROOT)),
                estimate_note="Linear rough projection; not a measured runtime. Unavailable if fewer than 5 actual optimizer starts.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    p.add_argument("--episodes", type=int, help="Pilot defaults to 60; full must be 2000")
    p.add_argument("--cases", default="5,6", help="Manuscript case numbers")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--backend", choices=("fast", "reference"), default="fast")
    p.add_argument("--mpi", default="mpiexec")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    episodes = args.episodes if args.episodes is not None else (60 if args.stage=="pilot" else 2000)
    if args.stage == "pilot" and not 1 <= episodes <= 300:
        p.error("Pilot must use 1 to 300 episodes")
    if args.stage == "full" and episodes != 2000:
        p.error("Full stage uses exactly 2000 episodes")
    cases = [int(x) for x in args.cases.split(",")]
    if not cases or not set(cases) <= {5, 6}:
        p.error("Only manuscript Cases 5 and 6")
    rows = plan("fractional", [args.seed], episodes, 1000, 30, cases)
    prepared = []
    for c, label, env in rows:
        label = label.replace("Rev_fractional_legacy_", "Rev_fractional_" + args.backend + "_legacy_")
        env.update(FP_RUN_LABEL=label, FP_FRACTIONAL_BACKEND=args.backend)
        prepared.append((c, label, env))
        print("PLAN manuscript Case%d, source Case%d, %d episodes, 1000 epochs, 5 MPI ranks, %s" %
              (c-1, c, episodes, args.backend), flush=True)
    if args.dry_run:
        return
    os.chdir(str(ROOT))
    if args.backend == "fast":
        subprocess.run([args.python, str(ROOT / "verify_fractional.py")], cwd=str(ROOT), check=True)
    if args.stage == "full":
        pilot_path = ROOT / "fractional_pilot_report.json"
        if not pilot_path.exists():
            p.error("Run the pilot first. Full run has not been started.")
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        covered = {r["manuscript_case"] for r in pilot["runs"] if r["backend"] == args.backend
                   and r["optimizer_starts"] >= 5 and r["optimizer_successes"] > 0}
        if not set(cases) <= covered:
            p.error("Pilot lacks sufficient real coefficient fits for these cases; review the pilot first.")
    results = []
    out = ROOT / ("fractional_" + args.stage + "_report.json")
    for c, label, env in prepared:
        if not complete(c, label):
            proc_env = os.environ.copy()
            proc_env.update(env)
            cmd = [args.mpi, "-n", "5", args.python, str(ROOT / "Fokker_Plank" / source_case_folder(c) / "Main.py")]
            print("START", label, flush=True)
            subprocess.run(cmd, cwd=str(ROOT), env=proc_env, check=True)
        row = get_results(c, label, episodes, args.backend)
        results.append(row)
        out.write_text(json.dumps(dict(stage=args.stage, seed=args.seed, requested_cases=cases,
                                      completed=False, runs=results), indent=2), encoding="utf-8")
        print("CASE %d: %.2f minutes; %d optimizer starts; rough 2000-episode hours: %s" %
              (row["manuscript_case"], row["wall_minutes"], row["optimizer_starts"], row["extrapolated_2000_hours"]), flush=True)
    out.write_text(json.dumps(dict(stage=args.stage, seed=args.seed, requested_cases=cases,
                                  completed=True, runs=results), indent=2), encoding="utf-8")
    # Keep independent evaluation and original raw logs available.
    subprocess.run([args.python, str(ROOT/"audit_results.py"), "Fokker_Plank",
                    "--out", "fractional_" + args.stage + "_audit.json"], cwd=str(ROOT), check=True)
    print("DONE:", out.name, flush=True)

if __name__ == "__main__":
    main()
