# Experiment Checklist

This checklist defines the experiments needed for the paper. Run commands from
the `D3SR` directory unless noted otherwise.

Use a fixed base seed for reproducibility and repeat the main paper experiments
with several seeds, for example `2026`, `2027`, `2028`, `2029`, and `2030`.
After every run, validate the produced directory:

```powershell
py validate_run.py Fokker_Plank\Case1\<Label>\<RunDirectory>
```

Every run directory should contain `run_config.csv`, `run_manifest.csv`,
`summary.csv`, `root_log_rank0.csv`, rank-sharded CSV logs, merged
`seed_log.csv`, `episode_log.csv`, `expression_log.csv`, `solver_log.csv`, and
the legacy `.txt` logs.

## Common Environment

Set these values unless an experiment overrides them:

```powershell
$env:FP_EPOCHS='1000'
$env:FP_RL_EPISODES='2000'
$env:FP_MAX_STEPS='30'
$env:NOVELTY_BETA='0.9'
$env:MIGRATE_EVERY='20000'
$env:MIGRATE_PULL_EVERY='20000'
$env:SOLVER_CACHE_MAX='50000'
$env:NUM_ISLANDS='2'
```

Case6 defaults to more episodes and fewer max steps. Use its default settings
for the final paper run unless a controlled comparison requires identical
budgets.

## E1. Accuracy Benchmark

- Objective: measure final solution quality across all Fokker-Planck benchmark
  cases using the full method.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperAccuracy --seed 2026
```

- Required environment variables: common environment; no ablation flags.
- Expected output files: all standard CSV logs, `summary.csv`, `run_manifest.csv`,
  `expression_log.csv`, `solver_log.csv`, `episode_log.csv`, legacy `.txt` logs.
- Figures that can be produced: best loss by case, reward trajectory by episode,
  best-so-far loss trajectory, discovered expression examples by case.
- Tables that can be produced: final best expression and loss per case, success
  rate across seeds, time-to-best, episode-to-best, validity rate.

## E2. Repeated-Seed Accuracy

- Objective: estimate run-to-run variability and statistical confidence for
  accuracy claims.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperSeeds --seed 2026
py Scheduler.py --cases all --processes 5 --label PaperSeeds --seed 2027
py Scheduler.py --cases all --processes 5 --label PaperSeeds --seed 2028
py Scheduler.py --cases all --processes 5 --label PaperSeeds --seed 2029
py Scheduler.py --cases all --processes 5 --label PaperSeeds --seed 2030
```

- Required environment variables: common environment; no ablation flags.
- Expected output files: one canonical run directory per case, seed, and MPI
  size; all standard CSV logs.
- Figures that can be produced: box plots of best loss by case, confidence bands
  for reward/loss trajectories.
- Tables that can be produced: mean, median, standard deviation, best, worst,
  and success rate by case.

## E3. MPI Scalability

- Objective: measure wall-clock scaling as MPI process count increases.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 1,2,3,4,5,6,8,10,12 --label PaperScale --seed 2026
```

- Required environment variables: common environment; no ablation flags.
- Expected output files: one canonical run directory for each case and MPI size;
  `run_config.csv`, `summary.csv`, merged logs, rank shards.
- Figures that can be produced: wall time versus MPI size, speedup versus MPI
  size, expressions evaluated per second, time-to-best versus MPI size.
- Tables that can be produced: wall time, speedup, efficiency, total generated
  expressions, total actual solves, best loss by MPI size.

## E4. Solver Cache Analysis

- Objective: quantify the benefit and behavior of the solver cache.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperCacheOn --seed 2026
$env:DISABLE_CACHE='1'
py Scheduler.py --cases all --processes 5 --label PaperCacheOff --seed 2026
Remove-Item Env:\DISABLE_CACHE
```

- Required environment variables: common environment; set
  `DISABLE_CACHE=1` only for the cache-off arm.
- Expected output files: all standard CSV logs; compare `summary.csv` and
  `solver_log.csv` between cache-on and cache-off runs.
- Figures that can be produced: cache hit ratio by case, cache hits over time,
  actual solves saved by cache, wall time with and without cache.
- Tables that can be produced: total cache hits, total cache misses,
  cache_hit_ratio, total_actual_solves, final_cache_size, cache_eviction_count,
  best loss with and without cache.

## E5. Cache Capacity Sweep

- Objective: test sensitivity to cache capacity.
- Command to run:

```powershell
$env:SOLVER_CACHE_MAX='100'
py Scheduler.py --cases all --processes 5 --label PaperCache100 --seed 2026
$env:SOLVER_CACHE_MAX='1000'
py Scheduler.py --cases all --processes 5 --label PaperCache1000 --seed 2026
$env:SOLVER_CACHE_MAX='50000'
py Scheduler.py --cases all --processes 5 --label PaperCache50000 --seed 2026
```

- Required environment variables: common environment with varied
  `SOLVER_CACHE_MAX`.
- Expected output files: all standard CSV logs.
- Figures that can be produced: hit ratio versus cache size, eviction count
  versus cache size, wall time versus cache size.
- Tables that can be produced: cache capacity, cache_hit_ratio,
  cache_eviction_count, final_cache_size, total_actual_solves, best loss.

## E6. Novelty Reward Ablation

- Objective: measure the contribution of novelty tracking/reward.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperNoveltyOn --seed 2026
$env:DISABLE_NOVELTY='1'
py Scheduler.py --cases all --processes 5 --label PaperNoveltyOff --seed 2026
Remove-Item Env:\DISABLE_NOVELTY
```

- Required environment variables: common environment; set
  `DISABLE_NOVELTY=1` only for the novelty-off arm.
- Expected output files: all standard CSV logs; compare `root_log_rank0.csv`,
  `expression_log.csv`, and `summary.csv`.
- Figures that can be produced: novelty ratio by case, unique expressions over
  time, best loss with and without novelty, reward trajectories.
- Tables that can be produced: novelty_ratio, total_unique_expressions,
  total_generated_expressions, best loss, time-to-best, validity rate.

## E7. Novelty Weight Sweep

- Objective: evaluate sensitivity to the novelty reward coefficient.
- Command to run:

```powershell
$env:NOVELTY_BETA='0.0'
py Scheduler.py --cases all --processes 5 --label PaperBeta0 --seed 2026
$env:NOVELTY_BETA='0.3'
py Scheduler.py --cases all --processes 5 --label PaperBeta03 --seed 2026
$env:NOVELTY_BETA='0.9'
py Scheduler.py --cases all --processes 5 --label PaperBeta09 --seed 2026
$env:NOVELTY_BETA='1.5'
py Scheduler.py --cases all --processes 5 --label PaperBeta15 --seed 2026
```

- Required environment variables: common environment with varied `NOVELTY_BETA`.
- Expected output files: all standard CSV logs.
- Figures that can be produced: best loss versus novelty beta, novelty ratio
  versus beta, unique expression count versus beta.
- Tables that can be produced: novelty beta, best loss, novelty_ratio,
  total_unique_expressions, total_generated_expressions, time-to-best.

## E8. Migration Ablation

- Objective: measure the contribution of island migration.
- Command to run:

```powershell
$env:MIGRATE_EVERY='50'
$env:MIGRATE_PULL_EVERY='50'
py Scheduler.py --cases all --processes 5 --label PaperMigrationOn --seed 2026
$env:DISABLE_MIGRATION='1'
py Scheduler.py --cases all --processes 5 --label PaperMigrationOff --seed 2026
Remove-Item Env:\DISABLE_MIGRATION
```

- Required environment variables: common environment; use shorter migration
  periods for observable migration events; set `DISABLE_MIGRATION=1` only for
  the migration-off arm.
- Expected output files: all standard CSV logs; migration events in
  `root_log_rank0.csv`; counters in `summary.csv`.
- Figures that can be produced: migration events over time, successful versus
  empty migration pulls, best loss with and without migration.
- Tables that can be produced: total_migrations_sent,
  successful_migration_pulls, empty_migration_pulls, migration_pull_attempts,
  best loss, time-to-best.

## E9. Island Count Sweep

- Objective: measure sensitivity to the number of islands.
- Command to run:

```powershell
$env:NUM_ISLANDS='1'
py Scheduler.py --cases all --processes 5 --label PaperIslands1 --seed 2026
$env:NUM_ISLANDS='2'
py Scheduler.py --cases all --processes 5 --label PaperIslands2 --seed 2026
$env:NUM_ISLANDS='4'
py Scheduler.py --cases all --processes 8 --label PaperIslands4 --seed 2026
```

- Required environment variables: common environment with varied `NUM_ISLANDS`.
- Expected output files: all standard CSV logs.
- Figures that can be produced: best loss versus island count, migration success
  rate versus island count, per-island worker activity.
- Tables that can be produced: island count, MPI size, migration counters,
  best loss, total generated expressions, novelty_ratio.

## E10. Hash Routing Ablation

- Objective: measure the effect of deterministic hash-based solver routing.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperHashRoutingOn --seed 2026
$env:DISABLE_HASH_ROUTING='1'
py Scheduler.py --cases all --processes 5 --label PaperHashRoutingOff --seed 2026
Remove-Item Env:\DISABLE_HASH_ROUTING
```

- Required environment variables: common environment; set
  `DISABLE_HASH_ROUTING=1` only for the round-robin arm.
- Expected output files: all standard CSV logs; compare `expression_log.csv`,
  `solver_log.csv`, and `summary.csv`.
- Figures that can be produced: solver assignment distribution, cache hit ratio
  with and without hash routing, solver load balance.
- Tables that can be produced: solver_assignment_counts,
  solver_actual_solve_counts, solver_cache_hit_counts, cache_hit_ratio,
  total_actual_solves.

## E11. Full Ablation Grid

- Objective: isolate the effect of each major system component under the same
  computational budget.
- Command to run:

```powershell
py Scheduler.py --cases all --processes 5 --label PaperFull --seed 2026
$env:DISABLE_CACHE='1'
py Scheduler.py --cases all --processes 5 --label PaperAblNoCache --seed 2026
Remove-Item Env:\DISABLE_CACHE
$env:DISABLE_NOVELTY='1'
py Scheduler.py --cases all --processes 5 --label PaperAblNoNovelty --seed 2026
Remove-Item Env:\DISABLE_NOVELTY
$env:DISABLE_MIGRATION='1'
py Scheduler.py --cases all --processes 5 --label PaperAblNoMigration --seed 2026
Remove-Item Env:\DISABLE_MIGRATION
$env:DISABLE_HASH_ROUTING='1'
py Scheduler.py --cases all --processes 5 --label PaperAblNoHashRouting --seed 2026
Remove-Item Env:\DISABLE_HASH_ROUTING
```

- Required environment variables: common environment; exactly one ablation flag
  per ablated arm.
- Expected output files: all standard CSV logs for each arm.
- Figures that can be produced: grouped bar chart of best loss by ablation,
  wall time by ablation, cache/novelty/migration metric changes.
- Tables that can be produced: full-method versus ablated-method metrics:
  best loss, time-to-best, total generated expressions, novelty_ratio,
  cache_hit_ratio, total_actual_solves, migration counters.

## E12. Logging Validation Run

- Objective: prove that the experimental logging architecture is complete and
  machine-checkable.
- Command to run:

```powershell
$env:FP_EPOCHS='1'
$env:MIGRATE_EVERY='1'
$env:MIGRATE_PULL_EVERY='1'
py Scheduler.py --cases 1 --processes 5 --label LoggingValidation --episodes 2 --max-steps 2 --seed 777
py validate_run.py Fokker_Plank\Case1\LoggingValidation\<RunDirectory>
```

- Required environment variables: `FP_EPOCHS=1`, `MIGRATE_EVERY=1`,
  `MIGRATE_PULL_EVERY=1`.
- Expected output files: one canonical run directory, all rank shards, merged
  CSV logs, `summary.csv`, `run_manifest.csv`, legacy `.txt` logs.
- Figures that can be produced: none required for the paper body; optional
  logging architecture diagram.
- Tables that can be produced: validation checklist table showing required
  files, shard files, merged files, and counter consistency status.

## Experiment Coverage Matrix

| Experiment | Accuracy | Scalability | Cache analysis | Novelty analysis | Migration analysis | Ablation study |
| --- | --- | --- | --- | --- | --- | --- |
| E1. Accuracy Benchmark | Required |  |  |  |  |  |
| E2. Repeated-Seed Accuracy | Required |  |  |  |  |  |
| E3. MPI Scalability |  | Required |  |  |  |  |
| E4. Solver Cache Analysis |  |  | Required |  |  | Required |
| E5. Cache Capacity Sweep |  |  | Required |  |  |  |
| E6. Novelty Reward Ablation |  |  |  | Required |  | Required |
| E7. Novelty Weight Sweep |  |  |  | Required |  |  |
| E8. Migration Ablation |  |  |  |  | Required | Required |
| E9. Island Count Sweep |  | Required |  |  | Required |  |
| E10. Hash Routing Ablation |  |  | Required |  |  | Required |
| E11. Full Ablation Grid | Required |  | Required | Required | Required | Required |
| E12. Logging Validation Run |  |  |  |  |  |  |

## Minimum Paper Set

For a compact but defensible paper, run E1, E2, E3, E4, E6, E8, E10, E11, and
E12. Add E5, E7, and E9 when space allows sensitivity analysis.
