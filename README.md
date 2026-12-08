# Controller-aware economic screening of thermal storage

**LUT University · School of Energy Systems · KAUTE research**

Code and saved data for the manuscript *Controller-aware economic screening of thermal storage for industrial high-temperature heat pumps with a light neural model*, prepared for **Energy**; not yet submitted. Author list and the eventual paper/repository citation will be added to the release metadata after author confirmation.

Real day-ahead prices, measured part-load shapes, a guarded heat-pump cycle and a stratified tank are combined with a daily rolling optimizer to calculate operating bills, savings and investment value. A light neural network estimates the economics from nine plant coordinates and two monthly price summaries. The optimizer remains the operating controller; direct grid simulation gives the final size. The network was trained jointly with an auxiliary operating output, which is not used as the plant controller in this package's economic interface.

These are simulation-based economic estimates. Measured part-load shapes do not constitute validation of a megawatt industrial installation. Oversizing and storage savings are kept separate. Costs, constant demand, service lives and price repetition are scenario assumptions. The sizing grid ends at 8 h; the explained neural quantity is total saving, not storage-only value or causality. The manuscript contains the full limitations.

## Layout

| Path | Contents |
|---|---|
| `src/p01/` | Cycle adapter, rolling optimizer, tank replay, economics, sampler, jointly trained network, economic inference, sizing and exact Shapley calculations |
| `src/hthp/` | Thermodynamic cycle and fluid-property library used by the adapter |
| `scripts/` | Saved-result reproduction, model scoring, explicit reconstruction, figures and export |
| `data/` | Six price histories, measured curves, guarded cycle table, plants/splits, saved model coefficients, economic rows and hashes |
| `results/` | Audited summary CSVs, every main/supplementary table and plotted observations |
| `figures/` | Audited figures in PDF and PNG |
| `tests/` | Short computational checks, including one existing full base trajectory |
| `config.yaml` | Fixed study settings and method fingerprints; an informational record, not a tuning interface |

This repository contains only the reviewed file list in `PACKAGE_FILES.txt`. `scripts/export_package.py` creates that standalone tree, excluding caches and generated work.

## Environment

Tested with Python **3.12.11** on macOS ARM64, an existing `/usr/bin/cc`, and the exact installed versions in `requirements.txt`. POSIX filesystem/process support is required for reconstruction. No dependency was installed while preparing this package. To create a separate environment when desired:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Use the chosen environment's `python` for the commands below. Figure rendering requires legally installed Times New Roman regular/bold/italic/bold-italic files. On macOS the system font directory is used; elsewhere set `P01_FONT_DIR` to their folder. Fonts are not distributed as standalone files. No command fetches prices or contacts an API.

## Reproduce the reported results

Each command writes to a new directory and preserves the included reference outputs. The stage labels retain the study's original numbering.

| Result | Command | Source observations |
|---|---|---|
| S1 base economics and tank increment | `python scripts/reproduce.py S1 --output work/base` | Saved full-precision annual/period base accounts; rounded display tables are preserved separately |
| S3 design, split membership and coverage | `python scripts/reproduce.py S3 --output work/design` | Fixed sampler, saved plants, split IDs and physical coverage record |
| S4 economic accuracy and investment decisions | `python scripts/reproduce.py S4 --output work/accuracy` | Every declared annual economic row for each split/seed |
| S5a sizing comparison | `python scripts/reproduce.py S5a --output work/sizing` | The 24 saved proposed-versus-grid comparisons |
| S5b economic explanations | `python scripts/reproduce.py S5b --output work/explanations` | All 108 saved annual economic attribution rows |
| All of the above | `python scripts/reproduce.py all --output work/publication` | Same sources, with all publication tables copied without changing display precision |
| Predictions from coefficients and monthly bills | `python scripts/score_models.py --output work/model_scores` | All 21 saved fits and the monthly economic inputs; compares the annual values with the saved rows |
| All six figures | `python scripts/figures.py --output work/figures` | Included plotted observations; `figstyle.py` produces PDF/EPS/SVG and 1000 dpi TIFF/PNG |

`results/tables/` contains the exact audited table CSVs, including the complete grid money tables. The summary scripts recalculate quantities from saved observations; they do not rerun the large simulation/training campaign. Table 2's displayed increments derive from the rounded Table S2 cells, so the full-precision S1 reconstruction can differ by up to one euro after rounding. Table S3 holds the error-distribution summaries. The main accuracy summaries use medians. Decision agreement uses single-year-equivalent plant-year NPVs, exact negative/zero/positive signs and the same scored economic population as Table 4; the always-yes rate refers to a positive simulated tank increment.

Figures 1, 2, 4, 5 and 6 retain the saved drawing logic. The portable Figure 3 adapter reads the exact saved week/day display rows and redraws their layout; it does not select new windows or restart the trajectory. The audited PDF/PNG files remain unchanged in `figures/`.

## Numerical reconstruction

The numerical routines are supplied as a separate, explicit path. They use the included immutable prices, curves, cycle table, sampled plants, memberships and model definitions. They do not retrieve data or resample the design. These longer commands were not run during package preparation; the short base replay and saved model/summary checks below were run.

```sh
python scripts/regenerate.py S1
python scripts/regenerate.py S3
python scripts/regenerate.py S4-cache
python scripts/regenerate.py S4-train
python scripts/regenerate.py S5a
python scripts/regenerate.py S5b
```

`P01_WORK` optionally selects an empty reconstruction directory. S1 reconstructs the base cases and fixed investment design with cost scenarios. S3 writes resumable 20-plant lossless blocks, retaining daily layer snapshots for the first block and month-opening/final states thereafter. S4-cache prepares the training arrays from those blocks; S4-train retains the original grouped validation and all-hour validation calculation. S5a and S5b use the included chronological seed-11 fit and saved explanation backgrounds, reproducing the original design and explanation analysis independently of any new training execution. Reconstructed training coefficients are kept in the work directory and never replace the included audited models automatically. New raw reconstruction outputs are not substituted into publication tables automatically; compare them with the saved observations first.

Reconstruction checks the 10 GiB free-space reserve and checkpoints between trajectories/blocks. CPU accounting stops at the applicable recorded allowance. Original study timings, which include tasks outside these portable drivers, were about 8.7 CPU-hours for dataset generation, 1.38 CPU-hours for training alone and 0.925 CPU-hours for the complete sizing move. These are provenance timings, not predictions for another machine. Large hourly intermediates are regenerated locally and are not release files.

## Local verification, 8 December 2026

Verification results and clean-export timings are recorded in `VALIDATION.json`. The checks cover input hashes, sampler/split identity, daylight-saving-aware publication windows, cycle rejection, independent discounted-cash-flow arithmetic, the existing FI base replay, agreement between two network implementations and exact Shapley additivity. Saved-result reproduction compares all six split/seed economic summaries against the audited outputs. The complete historical simulation and training campaign was not repeated for packaging.

| Check on the standalone export | Observed result |
|---|---|
| Short computational suite | 8 checks completed in 2.90 seconds, with no discrepancies |
| All saved-result summaries | Completed in 1.23 seconds; six split/seed economic summaries match the audited values |
| Model scoring from coefficients | All 21 saved fits reproduce the six annual split/seed files, including unavailable-reference rows |
| Base physics | Existing Finland 2019–2024 replay reproduces every saved period NPV |
| Figures | Six figures rendered in all five formats; font and resolution checks completed |
| Export | 178 files, approximately 83.1 MiB; largest file approximately 24.7 MiB; no detected credential markers or absolute user paths |

## Provenance and rights

`data/SOURCE_MAP.json` records each copied or transformed source, original SHA-256, destination and transformation. `data/SHA256SUMS` fixes the included inputs; `PACKAGE_SHA256SUMS` fixes the export. New adapters change paths and bookkeeping, while numerical extracts retain their original definitions. Original scientific records stay in the research workspace.

Price data and the two Bayreuth measured curves retain their **CC BY 4.0** attributions in `data/ATTRIBUTION.md`; they are not relicensed with the code. The original study code is provided under **CC0-1.0**; see `LICENSE`. The third-party input data retain their own attribution and licensing terms.
