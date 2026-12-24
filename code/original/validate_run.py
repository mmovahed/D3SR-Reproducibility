import argparse
import ast
import csv
import glob
import os
import sys
from collections import Counter

from fp_logging import (
    EPISODE_FIELDS,
    EXPRESSION_FIELDS,
    ROOT_FIELDS,
    RUN_CONFIG_FIELDS,
    SEED_FIELDS,
    SOLVER_FIELDS,
    SUMMARY_FIELDS,
    merge_shards,
)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def header(path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        return next(reader, [])


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def as_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def as_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def parse_counts(value):
    if not value:
        return {}
    try:
        parsed = ast.literal_eval(value)
    except Exception:
        return {}
    return {str(k): int(v) for k, v in dict(parsed).items()}


def compare_float(name, observed, expected, errors, tolerance=1e-9):
    if abs(float(observed) - float(expected)) > tolerance:
        errors.append(f"{name} mismatch: summary={observed}, recomputed={expected}")


def compare_int(name, observed, expected, errors):
    if int(observed) != int(expected):
        errors.append(f"{name} mismatch: summary={observed}, recomputed={expected}")


def validate_required_file(run_dir, filename, fields, errors):
    path = os.path.join(run_dir, filename)
    if not os.path.exists(path):
        errors.append(f"Missing required file: {filename}")
        return
    missing = [field for field in fields if field not in header(path)]
    if missing:
        errors.append(f"{filename} missing columns: {missing}")


def validate_run(run_dir):
    errors = []
    warnings = []

    try:
        merge_shards(run_dir)
    except Exception as exc:
        errors.append(f"Unable to merge shard files: {exc}")

    required = {
        "run_config.csv": RUN_CONFIG_FIELDS,
        "summary.csv": SUMMARY_FIELDS,
        "run_manifest.csv": ["key", "value"],
        "seed_log.csv": SEED_FIELDS,
        "episode_log.csv": EPISODE_FIELDS,
        "expression_log.csv": EXPRESSION_FIELDS,
        "solver_log.csv": SOLVER_FIELDS,
        "root_log_rank0.csv": ROOT_FIELDS,
    }

    for filename, fields in required.items():
        if fields is None:
            path = os.path.join(run_dir, filename)
            if not os.path.exists(path):
                errors.append(f"Missing required file: {filename}")
            continue
        validate_required_file(run_dir, filename, fields, errors)

    run_config_path = os.path.join(run_dir, "run_config.csv")
    mpi_size = None
    if os.path.exists(run_config_path):
        rows = read_rows(run_config_path)
        if rows:
            mpi_size = as_int(rows[-1].get("mpi_size", ""))

    if mpi_size is None:
        seed_shards = glob.glob(os.path.join(run_dir, "seed_log_rank*.csv"))
        mpi_size = len(seed_shards)

    for rank in range(mpi_size):
        for prefix, fields in (
            ("seed_log", SEED_FIELDS),
            ("episode_log", EPISODE_FIELDS),
            ("expression_log", EXPRESSION_FIELDS),
            ("solver_log", SOLVER_FIELDS),
        ):
            filename = f"{prefix}_rank{rank}.csv"
            validate_required_file(run_dir, filename, fields, errors)

    seed_rows = read_rows(os.path.join(run_dir, "seed_log.csv")) if os.path.exists(os.path.join(run_dir, "seed_log.csv")) else []
    episode_rows = read_rows(os.path.join(run_dir, "episode_log.csv")) if os.path.exists(os.path.join(run_dir, "episode_log.csv")) else []
    expression_rows = read_rows(os.path.join(run_dir, "expression_log.csv")) if os.path.exists(os.path.join(run_dir, "expression_log.csv")) else []
    solver_rows = read_rows(os.path.join(run_dir, "solver_log.csv")) if os.path.exists(os.path.join(run_dir, "solver_log.csv")) else []
    summary_rows = read_rows(os.path.join(run_dir, "summary.csv")) if os.path.exists(os.path.join(run_dir, "summary.csv")) else []

    if not seed_rows:
        errors.append("seed_log.csv is empty")
    if mpi_size and len(seed_rows) != mpi_size:
        errors.append(f"seed_log.csv row count mismatch: rows={len(seed_rows)}, mpi_size={mpi_size}")
    if not episode_rows:
        errors.append("episode_log.csv is empty")
    if not expression_rows:
        errors.append("expression_log.csv is empty")
    if mpi_size and mpi_size > 1 and not solver_rows:
        errors.append("solver_log.csv is empty for a multi-rank run")
    if not summary_rows:
        errors.append("summary.csv is empty")
        return errors, warnings

    summary = summary_rows[-1]
    total_expr = len(expression_rows)
    unique_expr = len({row.get("expression_hash", "") for row in expression_rows if row.get("expression_hash", "")})
    novel_count = sum(1 for row in expression_rows if as_float(row.get("novelty", 0)) != 0)
    novelty_ratio = novel_count / total_expr if total_expr else 0

    cache_hits = sum(1 for row in solver_rows if is_true(row.get("from_cache", "")))
    cache_misses = sum(1 for row in solver_rows if not is_true(row.get("from_cache", "")))
    cache_total = cache_hits + cache_misses
    cache_hit_ratio = cache_hits / cache_total if cache_total else 0

    solver_assignment_counts = Counter()
    for row in expression_rows:
        solver = str(row.get("assigned_solver", "")).strip()
        if solver and solver != "-1":
            solver_assignment_counts[solver] += 1

    solver_cache_hit_counts = Counter()
    solver_actual_solve_counts = Counter()
    for row in solver_rows:
        solver = str(row.get("solver_rank", "")).strip()
        if not solver:
            continue
        if is_true(row.get("from_cache", "")):
            solver_cache_hit_counts[solver] += 1
        else:
            solver_actual_solve_counts[solver] += 1

    compare_int("total_generated_expressions", summary.get("total_generated_expressions", 0), total_expr, errors)
    compare_int("total_unique_expressions", summary.get("total_unique_expressions", 0), unique_expr, errors)
    compare_float("novelty_ratio", as_float(summary.get("novelty_ratio", 0)), novelty_ratio, errors)
    compare_int("total_cache_hits", summary.get("total_cache_hits", 0), cache_hits, errors)
    compare_int("total_cache_misses", summary.get("total_cache_misses", 0), cache_misses, errors)
    compare_float("cache_hit_ratio", as_float(summary.get("cache_hit_ratio", 0)), cache_hit_ratio, errors)
    compare_int("total_actual_solves", summary.get("total_actual_solves", 0), cache_misses, errors)

    if parse_counts(summary.get("solver_assignment_counts", "")) != dict(solver_assignment_counts):
        errors.append(
            "solver_assignment_counts mismatch: "
            f"summary={summary.get('solver_assignment_counts', '')}, recomputed={dict(solver_assignment_counts)}"
        )
    if parse_counts(summary.get("solver_cache_hit_counts", "")) != dict(solver_cache_hit_counts):
        errors.append(
            "solver_cache_hit_counts mismatch: "
            f"summary={summary.get('solver_cache_hit_counts', '')}, recomputed={dict(solver_cache_hit_counts)}"
        )
    if parse_counts(summary.get("solver_actual_solve_counts", "")) != dict(solver_actual_solve_counts):
        errors.append(
            "solver_actual_solve_counts mismatch: "
            f"summary={summary.get('solver_actual_solve_counts', '')}, recomputed={dict(solver_actual_solve_counts)}"
        )

    return errors, warnings


def main():
    parser = argparse.ArgumentParser(description="Validate a D3SR CSV logging run directory.")
    parser.add_argument("run_dir", help="Canonical run directory produced by an experiment.")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print(f"ERROR: not a directory: {run_dir}", file=sys.stderr)
        return 2

    errors, warnings = validate_run(run_dir)
    for warning in warnings:
        print(f"WARNING: {warning}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"PASS: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
