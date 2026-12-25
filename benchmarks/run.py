"""Select recorded experiments by manuscript case number (1–6)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = {
    "retained_classical_archive",
    "completed_revision_experiment",
    "active_revision",
}
SOURCE_CASE = {1: "Case1", 2: "Case3", 3: "Case4", 4: "Case5",
               5: "Case6", 6: "Case7"}


def main(case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if case is None:
        parser.add_argument("--case", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--list", action="store_true", help="List recorded experiments (default).")
    parser.add_argument("--id", type=int, help="Record ID from the selected case.")
    parser.add_argument("--execute", action="store_true", help="Launch MPI; default is dry-run.")
    parser.add_argument("--mpi", default="mpiexec")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    case = args.case if case is None else case
    records = json.loads((ROOT / "analysis/run_configurations.json").read_text(encoding="utf-8"))
    selected = {
        i: r for i, r in enumerate(records, 1)
        if r["manuscript_case"] == case and r["status"] in ACTIVE
        and r["configuration"]["case"] == SOURCE_CASE[case]
    }
    if not selected:
        parser.error("No active recorded experiments for this case.")
    print(f"Manuscript Case {case}", flush=True)
    if args.list or args.id is None:
        if args.execute or args.id is not None:
            parser.error("Use --id ID --execute to launch a listed experiment.")
        for i, r in selected.items():
            c = r["configuration"]
            label = r["label"]
            if label.startswith("PaperScale_Case"):
                label = "PaperScale"
            print(f"{i:3d}  {label}  seed={c['seed']}  "
                  f"episodes={c['episodes']}  MPI={c['mpi_size']}")
        return
    if args.id not in selected:
        parser.error("Record ID is not an active experiment for this manuscript case.")
    cmd = [sys.executable, str(ROOT / "analysis/replay_run.py"),
           "--id", str(args.id), "--mpi", args.mpi, "--python", args.python]
    if args.execute:
        cmd.append("--execute")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
