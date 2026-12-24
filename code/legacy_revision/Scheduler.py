import argparse
import os
import subprocess
import sys


CASE_DIRS = {
    1: r"Fokker_Plank\Case1",
    2: r"Fokker_Plank\Case2",
    3: r"Fokker_Plank\Case3",
    4: r"Fokker_Plank\Case4",
    5: r"Fokker_Plank\Case5",
    6: r"Fokker_Plank\Case6",
    7: r"Fokker_Plank\Case7",
}


def parse_cases(value):
    if value.lower() == "all":
        return list(CASE_DIRS)

    cases = []
    for part in value.split(","):
        case_id = int(part.strip())
        if case_id not in CASE_DIRS:
            raise argparse.ArgumentTypeError(f"Unknown Fokker-Planck case: {case_id}")
        cases.append(case_id)
    return cases


def parse_processes(value):
    if "-" in value:
        start, end = [int(x.strip()) for x in value.split("-", 1)]
        if start < 1 or end < start:
            raise argparse.ArgumentTypeError("Process range must look like 1-12")
        return list(range(start, end + 1))

    processes = []
    for part in value.split(","):
        n = int(part.strip())
        if n < 1:
            raise argparse.ArgumentTypeError("MPI process counts must be positive")
        processes.append(n)
    return processes


def main():
    parser = argparse.ArgumentParser(description="Run Fokker-Planck D3SR experiments.")
    parser.add_argument("--cases", type=parse_cases, default=list(CASE_DIRS),
                        help="Case list such as 1,2,6 or all. Default: all.")
    parser.add_argument("--processes", type=parse_processes, default=[1],
                        help="MPI process counts such as 1,4,8 or 1-12. Default: 1.")
    parser.add_argument("--label", default=None,
                        help="Output run label. Case1-6 default to their in-file defaults; Case7 defaults to its base folder.")
    parser.add_argument("--episodes", type=int, default=None,
                        help="Override FP_RL_EPISODES for quick tests or long runs.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Override FP_MAX_STEPS.")
    parser.add_argument("--seed", default=None,
                        help="Base seed forwarded as FP_SEED. Each MPI rank derives a deterministic rank seed from it.")
    parser.add_argument("--python", default="py",
                        help="Python launcher used by mpiexec. Default: py.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing them.")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.label is not None:
        env["FP_RUN_LABEL"] = args.label
    if args.episodes is not None:
        env["FP_RL_EPISODES"] = str(args.episodes)
    if args.max_steps is not None:
        env["FP_MAX_STEPS"] = str(args.max_steps)
    if args.seed is not None:
        env["FP_SEED"] = str(args.seed)

    for case_id in args.cases:
        script = os.path.join(CASE_DIRS[case_id], "Main.py")
        for nproc in args.processes:
            cmd = ["mpiexec", "-n", str(nproc), args.python, script]
            print("Running:", " ".join(cmd))
            if args.dry_run:
                continue

            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                print(f"Command failed: case={case_id}, processes={nproc}", file=sys.stderr)
                return proc.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
