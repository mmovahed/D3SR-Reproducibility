import csv
import datetime
import glob
import json
import os
import re
import time
from collections import Counter


RUN_CONFIG_FIELDS = [
    "case", "seed", "seed_policy", "mpi_size", "num_solvers", "num_workers",
    "num_islands", "episodes", "max_steps", "fp_epochs", "novelty_beta",
    "migrate_every", "migrate_pull_every", "cache_max", "use_cuda",
    "disable_novelty", "disable_cache", "disable_migration",
    "disable_hash_routing", "command_line", "environment_variables",
    "hostname", "os", "python_version", "pytorch_version",
    "cuda_available", "cuda_device_name", "rank_role_map",
    "start_time", "end_time", "wall_time_seconds",
]

SEED_FIELDS = [
    "rank", "role", "base_seed", "rank_seed", "seed_formula",
]

EPISODE_FIELDS = [
    "rank", "island", "episode", "total_reward", "best_episode_reward_so_far",
    "epsilon", "number_of_steps", "best_loss_in_episode",
    "best_expression_in_episode", "terminal_reason",
]

EXPRESSION_FIELDS = [
    "rank", "island", "episode", "step", "action_sequence", "expression",
    "expression_hash", "assigned_solver", "novelty", "loss", "reward",
    "valid_expression", "from_cache", "worker_eval_roundtrip_seconds",
    "solver_solve_time_seconds", "expression_length", "number_of_coefficients",
]

SOLVER_FIELDS = [
    "solver_rank", "expression_hash", "from_cache", "loss",
    "solver_solve_time_seconds", "cache_size", "cache_hit_count",
    "cache_miss_count", "cache_eviction_count",
]

ROOT_FIELDS = [
    "event_type", "source_rank", "island", "expression_hash", "novelty",
    "seen_size", "migration_score", "migration_source_island",
    "migration_target_island",
]

SUMMARY_FIELDS = [
    "total_generated_expressions", "total_unique_expressions", "novelty_ratio",
    "total_cache_hits", "total_cache_misses", "cache_hit_ratio",
    "total_actual_solves", "best_loss", "best_expression", "best_solution",
    "time_to_best", "episode_to_best", "total_migrations_sent",
    "total_migrations_received", "migration_pull_attempts",
    "successful_migration_pulls", "empty_migration_pulls",
    "valid_expression_count", "invalid_expression_count", "not_solve_count",
    "cache_eviction_count", "final_cache_size", "solver_assignment_counts",
    "solver_actual_solve_counts", "solver_cache_hit_counts",
]

MANIFEST_FIELDS = ["key", "value"]

HEADERS = {
    "run_config.csv": RUN_CONFIG_FIELDS,
    "seed_log.csv": SEED_FIELDS,
    "episode_log.csv": EPISODE_FIELDS,
    "expression_log.csv": EXPRESSION_FIELDS,
    "solver_log.csv": SOLVER_FIELDS,
    "root_log_rank0.csv": ROOT_FIELDS,
    "summary.csv": SUMMARY_FIELDS,
    "run_manifest.csv": MANIFEST_FIELDS,
}

SHARD_PATTERNS = [
    (re.compile(r"^seed_log_rank\d+\.csv$"), SEED_FIELDS),
    (re.compile(r"^episode_log_rank\d+\.csv$"), EPISODE_FIELDS),
    (re.compile(r"^expression_log_rank\d+\.csv$"), EXPRESSION_FIELDS),
    (re.compile(r"^solver_log_rank\d+\.csv$"), SOLVER_FIELDS),
]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).astimezone()


def timestamp_for_path(dt=None):
    dt = dt or utc_now()
    return dt.strftime("%Y%m%d_%H%M%S_%f")


def sanitize(value):
    text = str(value if value not in (None, "") else "none")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text)
    return text.strip("-") or "none"


def env_flag(name):
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def make_run_dir(case_name, base_dir, run_label, seed, mpi_size, num_solvers, num_islands):
    stamp = timestamp_for_path()
    dirname = (
        f"{sanitize(case_name)}_label-{sanitize(run_label)}_seed-{sanitize(seed)}_"
        f"mpi-{mpi_size}_solvers-{num_solvers}_islands-{num_islands}_{stamp}"
    )
    path = os.path.join(base_dir, dirname)
    os.makedirs(path, exist_ok=True)
    return path + os.sep, stamp


def fields_for(filename):
    if filename in HEADERS:
        return HEADERS[filename]
    for pattern, fields in SHARD_PATTERNS:
        if pattern.match(filename):
            return fields
    raise KeyError(f"No CSV schema registered for {filename}")


def ensure_csv(run_dir, filename):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, filename)
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields_for(filename)).writeheader()


def init_csv_files(run_dir, rank=None, is_root=False):
    os.makedirs(run_dir, exist_ok=True)
    if is_root:
        for filename in ("run_config.csv", "summary.csv", "run_manifest.csv", "root_log_rank0.csv"):
            ensure_csv(run_dir, filename)
    if rank is not None:
        for prefix in ("seed_log", "episode_log", "expression_log", "solver_log"):
            ensure_csv(run_dir, f"{prefix}_rank{rank}.csv")


def append_csv(run_dir, filename, row):
    fields = fields_for(filename)
    ensure_csv(run_dir, filename)
    path = os.path.join(run_dir, filename)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writerow({field: row.get(field, "") for field in fields})


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(run_dir, filename, rows):
    path = os.path.join(run_dir, filename)
    fields = fields_for(filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def merge_shards(run_dir):
    merged = {}
    for prefix, output in (
        ("seed_log", "seed_log.csv"),
        ("episode_log", "episode_log.csv"),
        ("expression_log", "expression_log.csv"),
        ("solver_log", "solver_log.csv"),
    ):
        rows = []
        pattern = os.path.join(run_dir, f"{prefix}_rank*.csv")
        for shard in sorted(glob.glob(pattern)):
            rows.extend(read_csv_rows(shard))
        write_csv_rows(run_dir, output, rows)
        merged[output] = len(rows)
    return merged


def coefficient_count(expression):
    return len(set(re.findall(r"\bw_\d+\b", expression or "")))


def new_stats():
    return {
        "total_generated_expressions": 0,
        "unique_hashes": set(),
        "novel_count": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "actual_solves": 0,
        "cache_eviction_count": 0,
        "final_cache_size": 0,
        "migration_pull_attempts": 0,
        "successful_migration_pulls": 0,
        "empty_migration_pulls": 0,
        "valid_expression_count": 0,
        "invalid_expression_count": 0,
        "not_solve_count": 0,
        "best_loss": None,
        "best_expression": "",
        "best_solution": "",
        "time_to_best": "",
        "episode_to_best": "",
        "migrations_sent": 0,
        "migrations_received": 0,
        "solver_assignment_counts": Counter(),
        "solver_actual_solve_counts": Counter(),
        "solver_cache_hit_counts": Counter(),
    }


def note_expression(stats, expr_hash, novelty, loss, expression, solution, start_time, episode, solver, from_cache, valid_expression):
    stats["total_generated_expressions"] += 1
    if valid_expression:
        stats["valid_expression_count"] += 1
    else:
        stats["invalid_expression_count"] += 1
    if expr_hash:
        stats["unique_hashes"].add(expr_hash)
    if int(novelty or 0):
        stats["novel_count"] += 1
    if solver not in ("", None, -1):
        stats["solver_assignment_counts"][str(solver)] += 1
    try:
        numeric_loss = float(loss)
    except Exception:
        stats["not_solve_count"] += 1
        return
    if numeric_loss >= 100:
        stats["not_solve_count"] += 1
    best = stats["best_loss"]
    if best is None or numeric_loss < best:
        stats["best_loss"] = numeric_loss
        stats["best_expression"] = expression or ""
        stats["best_solution"] = solution or ""
        stats["time_to_best"] = time.perf_counter() - start_time
        stats["episode_to_best"] = episode


def serializable_stats(stats):
    out = dict(stats)
    out["unique_hashes"] = list(stats.get("unique_hashes", set()))
    for key in ("solver_assignment_counts", "solver_actual_solve_counts", "solver_cache_hit_counts"):
        out[key] = dict(stats.get(key, {}))
    return out


def merge_stats(items):
    merged = new_stats()
    for item in items:
        if not item:
            continue
        merged["total_generated_expressions"] += int(item.get("total_generated_expressions", 0))
        merged["unique_hashes"].update(item.get("unique_hashes", []))
        merged["novel_count"] += int(item.get("novel_count", 0))
        merged["cache_hits"] += int(item.get("cache_hits", 0))
        merged["cache_misses"] += int(item.get("cache_misses", 0))
        merged["actual_solves"] += int(item.get("actual_solves", 0))
        merged["cache_eviction_count"] += int(item.get("cache_eviction_count", 0))
        merged["final_cache_size"] += int(item.get("final_cache_size", 0))
        merged["migrations_sent"] += int(item.get("migrations_sent", 0))
        merged["migrations_received"] += int(item.get("migrations_received", 0))
        merged["migration_pull_attempts"] += int(item.get("migration_pull_attempts", 0))
        merged["successful_migration_pulls"] += int(item.get("successful_migration_pulls", 0))
        merged["empty_migration_pulls"] += int(item.get("empty_migration_pulls", 0))
        merged["valid_expression_count"] += int(item.get("valid_expression_count", 0))
        merged["invalid_expression_count"] += int(item.get("invalid_expression_count", 0))
        merged["not_solve_count"] += int(item.get("not_solve_count", 0))
        for key in ("solver_assignment_counts", "solver_actual_solve_counts", "solver_cache_hit_counts"):
            merged[key].update(item.get(key, {}))
        best = item.get("best_loss", None)
        if best in ("", None):
            continue
        best = float(best)
        if merged["best_loss"] is None or best < merged["best_loss"]:
            merged["best_loss"] = best
            merged["best_expression"] = item.get("best_expression", "")
            merged["best_solution"] = item.get("best_solution", "")
            merged["time_to_best"] = item.get("time_to_best", "")
            merged["episode_to_best"] = item.get("episode_to_best", "")
    return merged


def write_summary(run_dir, stats):
    total = int(stats.get("total_generated_expressions", 0))
    unique = len(stats.get("unique_hashes", []))
    hits = int(stats.get("cache_hits", 0))
    misses = int(stats.get("cache_misses", 0))
    cache_total = hits + misses
    row = {
        "total_generated_expressions": total,
        "total_unique_expressions": unique,
        "novelty_ratio": (stats.get("novel_count", 0) / total) if total else 0,
        "total_cache_hits": hits,
        "total_cache_misses": misses,
        "cache_hit_ratio": (hits / cache_total) if cache_total else 0,
        "total_actual_solves": stats.get("actual_solves", 0),
        "best_loss": stats.get("best_loss", ""),
        "best_expression": stats.get("best_expression", ""),
        "best_solution": stats.get("best_solution", ""),
        "time_to_best": stats.get("time_to_best", ""),
        "episode_to_best": stats.get("episode_to_best", ""),
        "total_migrations_sent": stats.get("migrations_sent", 0),
        "total_migrations_received": stats.get("migrations_received", 0),
        "migration_pull_attempts": stats.get("migration_pull_attempts", 0),
        "successful_migration_pulls": stats.get("successful_migration_pulls", 0),
        "empty_migration_pulls": stats.get("empty_migration_pulls", 0),
        "valid_expression_count": stats.get("valid_expression_count", 0),
        "invalid_expression_count": stats.get("invalid_expression_count", 0),
        "not_solve_count": stats.get("not_solve_count", 0),
        "cache_eviction_count": stats.get("cache_eviction_count", 0),
        "final_cache_size": stats.get("final_cache_size", 0),
        "solver_assignment_counts": dict(stats.get("solver_assignment_counts", {})),
        "solver_actual_solve_counts": dict(stats.get("solver_actual_solve_counts", {})),
        "solver_cache_hit_counts": dict(stats.get("solver_cache_hit_counts", {})),
    }
    append_csv(run_dir, "summary.csv", row)


def append_manifest(run_dir, data):
    for key in sorted(data):
        value = data[key]
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, sort_keys=True)
        append_csv(run_dir, "run_manifest.csv", {"key": key, "value": value})
