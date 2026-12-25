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
| `benchmarks/` | Paper-facing experiment entrypoints: manuscript Cases 1–6. |
| `code/original/` | Original implementation and utilities (manuscript-numbered folders). |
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

The six manuscript cases are the active benchmark interface in `benchmarks/`.
Implementation snapshots are retained separately in `code/` to reproduce recorded
experiments exactly. The historical Case 1 reference-ranked criterion and earlier
fractional objectives are superseded. All implementation case directories now use manuscript numbering, including
all five source variants. The recorded source-case identifiers inside original
logs and configuration metadata remain unchanged for provenance and exact audits:


| Manuscript case | Archived source case |
| --- | --- |
| 1 | 1 |
| 2 | 3 |
| 3 | 4 |
| 4 | 5 |
| 5 | 6 |
| 6 | 7 |

The current source tree contains only the six manuscript benchmarks. The
unreported original source Case 2 is excluded from the current implementations;
its historical result and original source revision are retained for provenance.
The `source_entrypoint` field uses current file paths;
`original_source_entrypoint` and the recorded configuration preserve the
original identifiers. Only folder paths and launch/output routing were changed;
no numerical objective, model, or raw result was altered.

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
python benchmarks/Case1/Main.py --list
python benchmarks/Case1/Main.py --id 94
python benchmarks/Case2/Main.py --list
```

Recorded configurations take precedence over defaults in the original source.
In particular, the last fractional case historically defaults to 20,000
episodes and 15 steps, but every reported full-budget run explicitly sets
`FP_RL_EPISODES=2000`, `FP_MAX_STEPS=30`, and `FP_EPOCHS=1000`. Use the
recorded benchmark interface rather than executing an unconfigured Main.py.

The second command is a dry run. The same interface is available in all six
case directories, or through `python benchmarks/run.py --case 1 --list`.
The lists expose active recorded experiments (including reported ablations),
and exclude superseded objectives and pilot/smoke runs. Add `--execute` only
when you intend to launch the selected experiment. For archival replay, use
`python analysis/replay_run.py --list`; superseded runs require explicit opt-in. The configuration index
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
