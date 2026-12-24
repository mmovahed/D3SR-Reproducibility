# Time-to-Target Scalability Interpretation

- Target threshold used: `best/loss <= 0.01`.
- Reference MPI size by case: `{'Case3': 3}`.
- Scalability is aggregated across seeds by `(case, MPI size)`: Case3 mpi=3: n=3, Case3 mpi=5: n=3, Case3 mpi=8: n=3, Case3 mpi=12: n=3.
- Discovery speedup is computed as `TTT(reference) / TTT(p)`.
- Discovery efficiency is computed as `Discovery speedup / (p / p_ref)`.
- Runs that do not reach the target are marked as `not reached`; discovery speedup and efficiency are not computed for them.
- Exact TTT is computed first from timestamped `DDQN_Results_<rank>.txt` discovery logs.
- If DDQN discovery timestamps are unavailable, the dashboard uses exact `expression_log.csv` timestamps when present, then `summary.csv:time_to_best` only as a last-resort approximation.
- TTT is more appropriate than final wall time because this RL symbolic discovery system is useful when it first discovers an acceptable symbolic solution, while final wall time reflects completion of a fixed episode budget.
- Non-reaching runs: Case3 mpi=3, Case3 mpi=3.

## Automatic Interpretation
- The fixed solver pool may be limiting discovery-time scalability.
