# A Cache-Aware Distributed Framework for Physics-Informed Symbolic Solution Discovery of Fokker–Planck Equations

**Mahdi Movahedian Moghaddam and Kourosh Parand**

Research code and reproducibility data for the manuscript.

This repository provides the implementation, recorded experiment configurations,
raw outputs, validation scripts, and figure-generation code for the cache-aware
distributed symbolic-discovery framework described in the manuscript.
The manuscript and correspondence are not included.

## Repository layout

| Directory | Contents |
| --- | --- |
| `code/original/` | Original implementation and utilities (source Cases 1–7). |
| `code/legacy_revision/` | Original-policy revision experiments. |
| `code/filter_revision/` | Optional local-filter experiments. |
| `code/fractional_revision/` | Corrected fractional objectives and fast evaluation backend. |
| `code/case1_residual_revision/` | Corrected residual-ranked Case 1. |
| `analysis/` | Recorded configurations, derived tables, numerical audits, replay and plotting scripts. |
| `results/raw/` | Six archives containing **32 completed revision runs**. |
| `results/historical/` | **61 original run archives**, archival reports and inventory (60 runs in historical audits). |
| `results/reports/` | Revision validation reports. |
| `figures/` | Archived result graphics and editable framework diagram. |
| `tools/` | Integrity verification and offline reproduction entrypoints. |

Code snapshots are separate deliberately; they must not be combined into
one new implementation. The historical Case 1 reference-ranked criterion and
earlier fractional objectives are superseded, not revised benchmark evidence.
Manuscript Cases 1–6 correspond to source Cases 1, 3, 4, 5, 6, 7.
Original Case 2 is included for archival completeness.

## Reproduce the reported analyses (no training)

Use Python 3.11 and an environment with NumPy and Matplotlib installed.
From the repository root:

```bash
python tools/verify_bundle.py
python tools/reproduce_all.py
```

If needed, install the analysis dependencies with
`python -m pip install -r requirements-analysis.txt` in your chosen Python
environment. The second command writes derived tables and figures to
`regenerated/`. It does not launch MPI or fit coefficients.
For additional fixed-candidate temporal refinement:
`python tools/reproduce_all.py --refinement`.

## Repeat a recorded experiment (optional; may take hours)

The training dependencies are listed in `requirements-training.txt`.
A compatible MPI runtime and MPI-enabled mpi4py are required.
The original runs used Windows, Python 3.11 and PyTorch (recorded per run);
an equivalent compatible environment is needed, not a byte-identical machine.

```bash
python analysis/replay_run.py --list
python analysis/replay_run.py --id 1
```

The second command is a dry run. Choose a record with an active status.
Only add `--execute` when you intend to launch the recorded experiment.
Historical superseded runs require explicit opt-in. The configuration index
contains 96 records: 60 historical, 32 completed revision, and four
pilot/smoke configuration records (not part of the final result counts).
The underlying private, machine-specific PBS launchers are not necessary for
the portable MPI replay interface.

## Data provenance

Original pinned source snapshot: `1d95693e21d1b1b8fbb9680023fb1dc4a85f9da3`.
The original tracked raw run archives were verified against the pinned Git
blob IDs before preparation of this release. The six revision archives were
verified against the supplied checksum manifest. Raw CSV and TXT members are
retained; the public copy replaces local hostnames, command lines and absolute
paths in metadata. Scientific values and run identifiers are not changed.
Archive checksums are recalculated for this public snapshot.
`results/archive_manifest.csv` and `results/historical/archive_manifest.csv`
index the two sets of raw archives. `SHA256SUMS.json` verifies the release.
Archived debug/prototype packages, duplicate ZIPs, IDE metadata, private
cluster wrappers and article files are excluded from this public snapshot.

## Citation

When referring to this work, use the manuscript title and authors listed above.
The historical project identifier is retained in archived paths and source
snapshots for provenance and reproducibility.
No article DOI or open-source license is asserted by this snapshot.
