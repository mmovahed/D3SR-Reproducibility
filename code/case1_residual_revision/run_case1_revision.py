"""Case 1 only: physics residual ranking, original search architecture/budget."""
import argparse
import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "Fokker_Plank" / "Case1" / "Main.py"
VERSION = "residual_pde_ic_bc_v1"


def verify():
    # Test the actual patched scorer using known fields; never enter RL search.
    import torch

    ns = runpy.run_path(str(MAIN), run_name="case1_rank_test")
    assert ns["CASE1_RANKING_VERSION"] == VERSION
    score = ns["ranking_residual"]
    device = torch.device("cpu")

    class Field(torch.nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = torch.nn.Parameter(torch.tensor(a))

        def forward(self, x, t):
            return x + t + self.a * x * x

    nx, nt = 40, 40
    a = 0.125
    good, wrong = Field(0.0), Field(a)
    x = torch.linspace(0, 1, nx)
    # For u=x+t+a*x^2: R=-2*a*(x+1); IC error=a*x^2;
    # left BC error=0; right BC error=a.
    expected = (4*a*a*torch.mean((x+1)**2)
                + a*a*torch.mean(x**4) + a*a).item()
    zero = score(good, nx, nt, 1.0, device)
    nonzero = score(wrong, nx, nt, 1.0, device)
    assert abs(zero) < 1e-12, zero
    assert abs(nonzero - expected) < 2e-6, (nonzero, expected)
    assert wrong.a.grad is None and abs(wrong.a.item()-a) < 1e-9
    print("CASE1 RESIDUAL CHECK PASSED: exact score=%g; perturbed score=%g (expected=%g)"
          % (zero, nonzero, expected), flush=True)


def last_row(file):
    if not file.exists():
        return None
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def completed(label, seed, episodes):
    parent = ROOT / "Fokker_Plank" / "Case1" / label
    for p in sorted(parent.glob("*/run_config.csv"), reverse=True):
        cfg = last_row(p)
        if not cfg or not last_row(p.with_name("summary.csv")):
            continue
        required = ("expression_log.csv", "solver_log.csv", "episode_log.csv")
        if not all(p.with_name(n).exists() for n in required):
            continue
        expected = dict(case="Case1", seed=str(seed), mpi_size="5",
                        num_solvers="2", num_workers="2", num_islands="2",
                        episodes=str(episodes), fp_epochs="1000", max_steps="30",
                        policy="legacy", disable_cache="False",
                        disable_hash_routing="False", disable_novelty="False",
                        disable_migration="False")
        # Final_Revision predates local filtering and has no local_reject
        # column. Only allow the absent column on that legacy implementation.
        # A filter-capable implementation must explicitly record False.
        core = (ROOT / "fp_core.py").read_text(encoding="utf-8-sig")
        logging_source = (ROOT / "fp_logging.py").read_text(encoding="utf-8-sig")
        if ("local_reject" in cfg or "FP_LOCAL_REJECT" in core
                or "local_reject" in core or "local_reject" in logging_source):
            expected["local_reject"] = "False"
        mismatches = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
        if mismatches:
            raise RuntimeError("Unexpected run configuration: " + repr(mismatches))
        return p.parent, cfg
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    p.add_argument("--seeds", help="Comma-separated seeds. Pilot default 2026; full default 2026,2027,2028.")
    p.add_argument("--episodes", type=int, help="Pilot defaults to 100; full always 2000 per worker.")
    p.add_argument("--mpi", default="mpiexec")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Inspect existing completed runs without launching MPI.")
    args = p.parse_args()
    for path in (MAIN, ROOT/"fp_core.py", ROOT/"run_revision.py", ROOT/"audit_results.py"):
        if not path.is_file():
            p.error("Missing %s. Extract the patch inside the existing Revision/code directory." % path)
    if VERSION not in MAIN.read_text(encoding="utf-8"):
        p.error("Patched Main.py is missing. Do not execute the old MAE-ranked source.")
    if args.verify_only:
        verify()
        return

    from run_revision import plan

    episodes = args.episodes if args.episodes is not None else (100 if args.stage == "pilot" else 2000)
    if args.stage == "full" and episodes != 2000:
        p.error("Full stage uses exactly 2000 episodes.")
    if args.stage == "pilot" and not 1 <= episodes <= 300:
        p.error("Pilot uses 1 to 300 episodes.")
    try:
        seeds = list(dict.fromkeys(int(s.strip()) for s in
                   (args.seeds or ("2026" if args.stage == "pilot" else "2026,2027,2028")).split(",")))
    except ValueError:
        p.error("Invalid seeds; use e.g. --seeds 2026,2027,2028.")
    if any(s < 0 or s >= 2**32 for s in seeds):
        p.error("Seeds must be in [0, 2**32).")
    source_hash = hashlib.sha256(MAIN.read_bytes()).hexdigest()
    rows = plan("classical", seeds, episodes, 1000, 30, [1])
    prepared = []
    cmd = [args.mpi, "-n", "5", args.python, str(MAIN)]
    for case, _, env in rows:
        assert case == 1
        seed = int(env["FP_SEED"])
        label = "Rev_case1_residual_%s_legacy_s%d_e%d_k1000_m30" % (source_hash[:10], seed, episodes)
        env["FP_RUN_LABEL"] = label
        env["FP_LOCAL_REJECT"] = "0"  # Legacy cores ignore this; newer cores explicitly disable filtering.
        prepared.append((seed, label, env))
        print("PLAN", label, "| 5 MPI ranks |", episodes, "episodes per worker", flush=True)
    if args.dry_run:
        print("MPI COMMAND:", subprocess.list2cmdline(cmd), flush=True)
        return

    if args.check_only:
        for seed, label, _ in prepared:
            found = completed(label, seed, episodes)
            if found:
                path, cfg = found
                print("ALREADY COMPLETE; SKIP", label, "| %.2f minutes" % (float(cfg["wall_time_seconds"])/60), flush=True)
            else:
                print("NOT COMPLETE", label, flush=True)
        return

    # Tests run on the SAME interpreter used by MPI, before expensive experiments.
    subprocess.run([args.python, str(Path(__file__).resolve()), "--verify-only"],
                   cwd=str(ROOT), check=True)
    prefix = "case1_residual_" + args.stage
    report_path = ROOT / (prefix + "_report.json")
    audit_path = ROOT / (prefix + "_audit.json")
    report = dict(stage=args.stage, scoring=VERSION, case=1, source_sha256=source_hash,
                  episodes_per_worker=episodes, fit_epochs=1000, max_steps=30,
                  requested_seeds=seeds, completed=False, runs=[])
    paths = []
    for seed, label, env in prepared:
        found = completed(label, seed, episodes)
        if found is None:
            print("START", label, flush=True)
            proc_env = os.environ.copy()
            proc_env.update(env)
            subprocess.run(cmd, env=proc_env, cwd=str(ROOT), check=True)
            found = completed(label, seed, episodes)
        else:
            print("ALREADY COMPLETE; SKIP", label, flush=True)
        if found is None:
            raise RuntimeError("No complete logs for " + label)
        path, cfg = found
        paths.append(path)
        summary = last_row(path/"summary.csv")
        row = dict(seed=seed, label=label, path=str(path.relative_to(ROOT)),
                   wall_seconds=float(cfg["wall_time_seconds"]),
                   best_logged_score=summary.get("best_loss"),
                   best_logged_solution=summary.get("best_solution"))
        if args.stage == "pilot":
            row["rough_full_hours"] = row["wall_seconds"]*2000/episodes/3600
            row["runtime_note"] = "Linear extrapolation only; coefficient fits and cache hits vary."
        report["runs"].append(row)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("COMPLETED seed %d: %.2f minutes" % (seed,row["wall_seconds"]/60), flush=True)
        # Audit ONLY the new completed runs; never mix historical MAE runs.
        subprocess.run([args.python, str(ROOT/"audit_results.py"),
                        *map(str, paths), "--out", str(audit_path)],
                       cwd=str(ROOT), check=True)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if len(audit["runs"]) != len(paths):
            raise RuntimeError("Incomplete independent audit; inspect logs.")
        by_path = {Path(r["path"]).resolve(): r for r in audit["runs"]}
        for run, runpath in zip(report["runs"], paths):
            r = by_path[runpath.resolve()]
            run["selected"] = r.get("selected")
            run["independent_test"] = r.get("independent_test")
            run["test_note"] = r.get("test_note")
            run["hit_rate"] = r.get("all_request_hit_rate")
            run["optimizer_starts"] = r.get("optimizer_starts")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["completed"] = True
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    bundle = ROOT / (prefix + "_results.zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in (report_path, audit_path, ROOT/(prefix+"_audit_runs.csv"),
                     ROOT/(prefix+"_audit_solvers.csv")):
            if path.exists():
                z.write(path, path.name)
        for directory in paths:
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix.lower() in (".csv", ".txt", ".json"):
                    z.write(path, str(path.relative_to(ROOT)))
    print("DONE. Send", report_path.name, "and", audit_path.name,
          "(raw logs are in", bundle.name + ").", flush=True)


if __name__ == "__main__":
    main()
