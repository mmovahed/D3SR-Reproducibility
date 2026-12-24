# Fokker-Planck Benchmarks

This directory contains the active Fokker-Planck benchmark suite. Each case
defines only the physics-specific `Solve(model)` routine; the shared DDQN,
MPI, seeding, solver-cache, island migration, and CSV logging runtime lives in
`..\fp_core.py`.

Result files in the case folders are important experiment artifacts. Keep them
in place unless an explicit archival or cleanup step is planned.

## Case Reference

| Case | Type | Main validation signal | Default label | Default episodes | Default max steps |
| --- | --- | --- | --- | ---: | ---: |
| Case1 | Classical | exact solution `u(x,t)=x+t` | `Fifth` | 2000 | 30 |
| Case2 | Backward Kolmogorov | residual plus IC/BC | `Fifth` | 2000 | 30 |
| Case3 | Nonlinear | residual plus IC/BC | `Fifth` | 2000 | 30 |
| Case4 | Classical | residual plus IC/BC | `Fifth` | 2000 | 30 |
| Case5 | Nonlinear | residual plus IC/BC | `Fifth` | 2000 | 30 |
| Case6 | Time-fractional | residual plus IC/BC | `Third` | 2000 | 30 |
| Case7 | Time-fractional | residual plus IC/BC | none | 20000 | 15 |

## How To Run

Run from the project root:

```powershell
cd D3SR
```

Smoke test:

```powershell
py Scheduler.py --cases 1 --processes 1 --label Smoke --episodes 2 --max-steps 3 --seed 123
```

Run selected cases and MPI sizes:

```powershell
py Scheduler.py --cases 1,2,6 --processes 1,4,8 --label PaperRun --seed 2026
```

Run everything:

```powershell
py Scheduler.py --cases all --processes 1-12 --label Full --seed 2026
```

## Output Layout

Each run writes to a unique directory below the selected case and label:

```text
Fokker_Plank\Case1\PaperRun\Case1_label-PaperRun_seed-2026_mpi-4_solvers-1_islands-2_YYYYMMDD_HHMMSS_microseconds\
```

Rank 0 creates this unique directory once and broadcasts the path to every MPI
rank. The unique directory contains both legacy `.txt` logs and CSV logs:

- `run_config.csv`
- `run_manifest.csv`
- `seed_log_rank{rank}.csv`
- `episode_log_rank{rank}.csv`
- `expression_log_rank{rank}.csv`
- `solver_log_rank{rank}.csv`
- `root_log_rank0.csv`
- merged `seed_log.csv`, `episode_log.csv`, `expression_log.csv`, `solver_log.csv`
- `summary.csv`

Use `summary.csv` for run-level comparisons. Use `expression_log.csv` and
`solver_log.csv` when you need to audit discovered expressions, cache behavior,
or timing.

Validate a completed run directory from `D3SR` with:

```bash
py validate_run.py Fokker_Plank\Case1\PaperRun\<run-directory>
```

## Seed Policy

Set a base seed with `--seed` or `FP_SEED`.

Every MPI rank derives its own deterministic rank seed:

```text
rank_seed = (base_seed + 1000003 * rank) mod 2^32
```

The runtime applies the rank seed to Python `random`, NumPy, and PyTorch. CUDA
RNGs are seeded when CUDA is available. The concrete seed for every rank is
recorded in `seed_log_rank{rank}.csv` and merged into `seed_log.csv`.

## Runtime Controls

Core controls:

- `FP_RUN_LABEL`: output folder label
- `FP_SEED`: base seed
- `FP_RL_EPISODES`: DDQN episode count
- `FP_MAX_STEPS`: grammar action limit per episode
- `FP_EPOCHS`: optimizer epochs inside the physics solver
- `FP_NUM_X`, `FP_NUM_T`: training grid resolution
- `FP_TEST_X`, `FP_TEST_T`: validation grid resolution
- `FP_LR`: optimizer learning rate inside `Solve(model)`
- `USE_CUDA`: set to `1` to use CUDA when available

Distributed controls:

- `NUM_SOLVERS`: requested solver count; bounded by MPI size
- `NUM_ISLANDS`: worker island count
- `NOVELTY_BETA`: novelty reward weight
- `MIGRATE_EVERY`: migration push period
- `MIGRATE_PULL_EVERY`: migration pull period
- `SOLVER_CACHE_MAX`: maximum solver cache entries

Ablation switches:

- `DISABLE_NOVELTY=1`
- `DISABLE_CACHE=1`
- `DISABLE_MIGRATION=1`
- `DISABLE_HASH_ROUTING=1`

When hash routing is disabled, solver assignment is round-robin.

## Editing A Case

To change a benchmark equation, edit only that case's `Solve(model)` unless the
shared algorithm itself needs to change. `Solve(model)` is responsible for:

- moving the candidate model to the desired device
- building collocation, IC, BC, and test points
- optimizing candidate coefficients
- returning a scalar loss or residual score

The shared runtime handles expression generation, validity checks, DDQN,
MPI communication, cache behavior, migration, seeding, and logging.
