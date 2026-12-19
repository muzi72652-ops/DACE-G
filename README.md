# DACE-G (`liupan-fusion`)

Official source code and de-identified evaluation outputs for the manuscript:

> **An Availability-Constrained Evaluation and Risk-Controlled Gating Method for Multi-Source Meteorological Data Fusion over Complex Terrain**  
> Baofeng Duan, Xiangdong Chen, and Jiening Liang (Corresponding Author: `liangjn@lzu.edu.cn`)  
> Submitted to *IEEE Sensors Journal*  
> Repository: https://github.com/muzi72652-ops/DACE-G

## Overview

DACE-G implements an availability-constrained and nested leave-one-station-out (NLOSO-CV) evaluation and gating framework for near-surface multi-source meteorological data fusion over sparse mountainous station networks:

- **Available-Input Predictor Contract**: Restricts target-location inputs to co-simulated WRF-LES fields and static grid-level terrain and surface features (`fusion_project/station_fusion.py`).
- **Nested Cross-Station Validation**: Performs inner leave-one-station-out candidate selection and refits inside outer training station sets (`NLOSO-CV`), alongside factorial ablations (`LOSO-Direct`, `R5F-Nested`, `R5F-Direct`) in `fusion_project/cross_validation.py`.
- **Synchronized Block Bootstrap & Dual Deployment Gating**: Preserves contemporaneous cross-station dependence via synchronized moving-block bootstrap resampling with Benjamini-Yekutieli multiplicity adjustment, supporting both a network-wide ungauged transfer gate (`A_j`) and frozen station-selective applicability masks (`M_{j,s}`) for audited-node temporal re-deployment (`fusion_project/gating.py`).
- **Physical & Scale Diagnostics**: Supports known-effect injection sensitivity tests, surface thermodynamic consistency ablation (`MLP` with optional PyTorch), horizontal neighborhood smoothing diagnostics (`neighbourhood_sensitivity.csv`), and 0-3 km boundary-layer vertical increment analysis (`fusion_project/vertical_profiles.py`).

## Software and Hardware Requirements

- **Language**: Python `>= 3.9` (verified on Python `3.9.7`)
- **Core Dependencies**: `numpy`, `pandas`, `PyYAML`, `scikit-learn`, `scipy`, `xarray`, `netCDF4`, `matplotlib`, `openpyxl`
- **Optional Dependency**: `torch` (required only for the MLP surface thermodynamic consistency ablation)
- **Hardware**: Runs on standard CPU workstations without GPU acceleration

## Installation

```bash
pip install -e .
# Or install exact pinned dependencies:
pip install -r requirements.lock.txt
```

## Repository Structure

```text
├── configs/
│   └── liupan_les256_48h.yaml   # Primary experiment configuration template
├── fusion_project/              # Core library modules (CV, gating, QC, fusion, diagnostics, CLI)
├── outputs/paper/               # De-identified evaluation CSV tables reported in the manuscript
├── tests/                       # Standalone unit and synthetic-fixture test suite
├── main.py                      # End-to-end project runner
├── pyproject.toml               # Package metadata and dependencies
├── requirements.lock.txt        # Pinned dependency versions
└── LICENSE                      # MIT License
```

## Usage

Inspect available CLI subcommands:

```bash
python -m fusion_project.cli --help
```

Key subcommands include `inventory`, `qc-sample`, `station-fusion`, and `results`. Raw Liupan Mountains meteorological station records and raw WRF-LES NetCDF outputs are subject to institutional data-access restrictions and are omitted from this repository; all de-identified paired evaluation summaries and diagnostic tables reported in the manuscript are provided under `outputs/paper/`.

## Verification Tests

Run the standalone unit and synthetic-fixture test suite:

```bash
python -m pytest -q
```

## License

Released under the MIT License (see [LICENSE](LICENSE)).
