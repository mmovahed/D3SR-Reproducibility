# D3SR Fokker-Planck Experiments

This project is the Fokker-Planck branch of D3SR: a decoupled, distributed
deep symbolic reinforcement learning workflow for discovering approximate
analytical solutions to Fokker-Planck benchmark equations.

The active project surface is:

- `Scheduler.py`: experiment launcher for one or more cases and MPI sizes
- `fp_core.py`: shared DDQN, MPI, solver-cache, migration, seeding, and logging runtime
- `fp_logging.py`: CSV logging helpers
- `Fokker_Plank/Case1` through `Fokker_Plank/Case7`: case-specific `Solve(model)` functions
- `Fokker_Plank/ReadMe.md`: benchmark-suite reference

Do not delete the result files under the Fokker-Planck case folders. They are
experiment artifacts and are part of the research record.

## Architecture

Each case uses the same distributed execution model:

- rank 0: root process for novelty tracking, island migration, and final summary
- solver ranks: expression-conditioned physics evaluation with an optional LRU cache
- worker ranks: DDQN exploration and policy updates

The repeated runtime code lives in `fp_core.py`. The case-specific logic lives in
each `Fokker_Plank/Case*/Main.py` file, mostly inside `Solve(model)`.

## Cases

| Case | Type | Validation |
| --- | --- | --- |
| Case1 | Classical | exact solution `u(x,t)=x+t` |
| Case2 | Backward Kolmogorov | residual plus IC/BC consistency |
| Case3 | Nonlinear | residual plus IC/BC consistency |
| Case4 | Classical | residual plus IC/BC consistency |
| Case5 | Nonlinear | residual plus IC/BC consistency |
| Case6 | Time-fractional | residual consistency |
| Case7 | Time-fractional | residual consistency |

## Requirements

Run from a Python environment with:

- `mpi4py`
- `torch`
- `numpy`
- an MPI launcher that provides `mpiexec`

On Windows, the scheduler defaults to the `py` launcher. You can override it:

```powershell
cd D3SR
py Scheduler.py --cases 1 --processes 1 --python python
```

## Quick Start

Preview commands without running them:

```powershell
cd D3SR
py Scheduler.py --cases 1,6,7 --processes 1,4 --dry-run
```

Run a quick smoke test:

```powershell
cd D3SR
py Scheduler.py --cases 1 --processes 1 --label Smoke --episodes 2 --max-steps 3 --seed 123
```

Run all seven cases with MPI process counts 1 through 12:

```powershell
cd D3SR
py Scheduler.py --cases all --processes 1-12 --label Full --seed 123
```

## Scheduler Options

- `--cases`: comma-separated case list such as `1,2,6`, or `all`
- `--processes`: comma-separated MPI sizes such as `1,4,8`, or ranges such as `1-12`
- `--label`: run label forwarded as `FP_RUN_LABEL`
- `--episodes`: DDQN episode override forwarded as `FP_RL_EPISODES`
- `--max-steps`: grammar-step override forwarded as `FP_MAX_STEPS`
- `--seed`: base seed forwarded as `FP_SEED`
- `--python`: Python launcher used by `mpiexec`
- `--dry-run`: print commands only

## Reproducibility And Seeds

Every run has a base seed. The base seed comes from `--seed`, `FP_SEED`, `SEED`,
or defaults to `0`.

Each MPI rank derives a deterministic rank-local seed:

```text
rank_seed = (base_seed + 1000003 * rank) mod 2^32
```

The rank-local seed is applied to:

- Python `random`
- NumPy
- PyTorch CPU RNG
- PyTorch CUDA RNGs when CUDA is available

The policy is recorded in `run_config.csv`, and each rank writes its concrete
seed to `seed_log.csv`.

Example:

```powershell
cd D3SR
py Scheduler.py --cases 1 --processes 4 --label Seeded --seed 2026
```

## Output Layout

Each run creates a unique directory with this shape:

```text
Fokker_Plank\Case1\Smoke\Case1_label-Smoke_seed-123_mpi-4_solvers-1_islands-2_20260630_123456_123456\
```

The directory name includes:

- case name
- run label
- base seed
- MPI process count
- active solver count
- island count
- timestamp

Rank 0 creates this directory once and broadcasts it to all MPI ranks. The old
`.txt` logs are still written. CSV logs are added next to them.

## CSV Logs

Each run directory contains:

- `run_config.csv`: case, seed policy, MPI shape, runtime knobs, provenance, start/end time
- `run_manifest.csv`: command line, selected environment variables, host, OS, Python, PyTorch, CUDA, and rank role map
- `seed_log_rank{rank}.csv`, `episode_log_rank{rank}.csv`, `expression_log_rank{rank}.csv`, `solver_log_rank{rank}.csv`: rank-sharded raw logs
- `root_log_rank0.csv`: novelty and migration events handled by rank 0
- `seed_log.csv`, `episode_log.csv`, `expression_log.csv`, `solver_log.csv`: merged logs produced from the rank shards
- `summary.csv`: aggregate run-level metrics

Use `summary.csv` for run comparisons and the detailed logs for paper tables,
debugging, and ablation analysis.

Validate a completed run directory with:

```bash
py validate_run.py Fokker_Plank\Case1\PaperRun\<run-directory>
```

## Runtime Environment Variables

Common controls:

- `FP_RUN_LABEL`: output label, for example `First`, `Second`, `Smoke`
- `FP_SEED`: base seed
- `FP_RL_EPISODES`: DDQN episode count
- `FP_MAX_STEPS`: grammar action limit per episode
- `FP_EPOCHS`: optimizer epochs inside `Solve(model)`
- `FP_NUM_X`, `FP_NUM_T`: training grid sizes
- `FP_TEST_X`, `FP_TEST_T`: validation grid sizes
- `FP_LR`: optimizer learning rate inside `Solve(model)`
- `USE_CUDA`: set to `1` to use CUDA when available

Distributed/runtime controls:

- `NUM_SOLVERS`: requested solver count; the runtime bounds this by MPI size
- `NUM_ISLANDS`: worker island count
- `NOVELTY_BETA`: novelty reward weight
- `MIGRATE_EVERY`: migration push period
- `MIGRATE_PULL_EVERY`: migration pull period
- `SOLVER_CACHE_MAX`: maximum solver LRU cache entries

Ablation switches:

- `DISABLE_NOVELTY=1`
- `DISABLE_CACHE=1`
- `DISABLE_MIGRATION=1`
- `DISABLE_HASH_ROUTING=1`

When hash routing is disabled, solvers are assigned round-robin.

## Paper Results Dashboard

The paper dashboard is a read-only Streamlit app that discovers experiment run
directories under `Fokker_Plank\Case*\*\*` and computes paper tables and figures
directly from CSV logs. It does not modify experiment outputs.

Use a separate virtual environment for the dashboard. This keeps Streamlit,
Plotly, Starlette, and FastAPI dependencies away from the experiment/MPI Python
environment.

```powershell
cd D3SR
py -3.11 -m venv .venv-dashboard
py -3.11 -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements_dashboard.txt
```

Run the dashboard:

```powershell
cd D3SR
.\.venv-dashboard\Scripts\python.exe -m streamlit run paper_results_dashboard.py
```

The dashboard includes tabs for results overview, accuracy, seed robustness,
discovery-time scalability, cache analysis, novelty analysis, hash routing,
solver diagnostics, paper tables, paper figures, and raw CSV exploration.
The scalability section uses Time-to-Target as the primary metric because the
system is an RL-based symbolic discovery workflow with fixed episode budgets.
Figure export to PDF, SVG, and 600-dpi PNG uses Plotly's Kaleido backend.

If Windows reports that a file inside `.venv-dashboard` is locked while
installing packages, close other terminals or Python/Streamlit processes and run
the install command again. If the virtual environment was only created for the
dashboard, it is also safe to delete `.venv-dashboard` and recreate it.

## Adding A New Case

Create `Fokker_Plank/Case8/Main.py` with:

```python
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from fp_core import run_case


CASE_NAME = "Case8"
DEFAULT_RUN_LABEL = "First"
DEFAULT_EPISODES = 2000
DEFAULT_MAX_STEPS = 30
DEFAULT_FP_EPOCHS = 1000
Not_Solve_Penalty = "10"


def Solve(model):
    # Define the PDE residual, IC/BC losses, optimizer, and validation metric here.
    return float(Not_Solve_Penalty)


if __name__ == "__main__":
    run_case(
        CASE_NAME,
        DEFAULT_RUN_LABEL,
        DEFAULT_EPISODES,
        DEFAULT_MAX_STEPS,
        DEFAULT_FP_EPOCHS,
        Solve,
    )
```

Then add the case to `CASE_DIRS` in `Scheduler.py`.

## Notes

- `Fokker_Plank` is intentionally spelled as it appears in the existing project.
- The runtime keeps old text logs for compatibility.
- CSV logging is append-only within each unique run directory.
