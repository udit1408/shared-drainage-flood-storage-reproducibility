# Shared Drainage Outages and Neighbourhood Flood Storage — Reproducibility Code

Code-only reproducibility repository accompanying the *Nature Cities* manuscript:

> **Outages of shared drainage set the limits of neighbourhood flood storage**
> Udit Bhatia\*, Ashish Kumar\*, and Sampada Saxena
> (\*Equal contribution; Machine Intelligence and Resilience Laboratory, Indian Institute of Technology Gandhinagar)

## Scope (Code Only)

This repository contains **source code only** under the **Apache License 2.0** (`LICENSE`, with third-party attributions in `NOTICE`). **No input datasets and no simulation outputs are redistributed here.** See [`DATA_ACCESS.md`](DATA_ACCESS.md) for all open third-party dataset DOIs and institutional access pathways for restricted municipal datasets in Gurugram and Surat.

## Repository Structure

| Path | Contents |
|---|---|
| `engine/` | Coupled 1D–2D GPU-accelerated finite-volume shallow-water hydrodynamic solver (release tag `R1.9`, engine source commit `5edbc09`), including CUDA (`CuPy`), Apple silicon (`MLX`/Metal), and float64 NumPy CPU reference backends, unit tests, and analytic shallow-water benchmarks. |
| `case_and_scoring/` | City case preparation scripts (`irs_global/` for Bangkok, Jakarta, Rotterdam, and Houston; `irs_surat/case/` for Surat; `irs_gurugram_c4/` for Gurugram), simulation launch drivers (`drivers/`), exposure scoring scripts (`scoring/`), and per-file provenance checksums (`MANIFEST.tsv`). |
| `DATA_ACCESS.md` | Data availability, canonical public dataset DOIs, and restricted municipal data enquiry pathways. |
| `MANIFEST_SHA256.txt` | SHA-256 integrity manifest covering all source files in this repository. |
| `verify.py` | Standalone verification script checking SHA-256 integrity across all files (and optional CPU NumPy unit tests). |
| `LICENSE`, `NOTICE` | Apache License 2.0 and required third-party notices (Apple MLX MIT; Norbert Juffa BSD-2-Clause). |
| `CITATION.cff`, `.zenodo.json` | Software citation and Zenodo archival metadata. |

## Verification & Quick Start

Python 3.12 or newer is required.

```bash
# 1. Verify SHA-256 integrity of every source file in this repository
python3 verify.py

# 2. Optional: install the coupled 1D-2D solver in editable mode and run CPU unit tests
pip install -e ./engine
python3 verify.py --run-tests
```

Full city simulations require GPU acceleration (`CuPy` on NVIDIA CUDA GPUs or `MLX`/Metal on Apple silicon unified-memory GPUs) and local copies of the city input datasets documented in [`DATA_ACCESS.md`](DATA_ACCESS.md) and Supplementary Table 1 of the manuscript.

## Provenance & External Benchmarks

- Engine source in `engine/src/` is byte-identical to release tag `R1.9` (source commit `5edbc09`).
- `case_and_scoring/MANIFEST.tsv` records both the released and original as-executed SHA-256 checksums for every case, driver, and scoring file (22 of 137 files had local machine paths and hostnames replaced with neutral placeholders such as `$PROJECT` and `$HOME`).
- No third-party commercial hydraulic solver code is included; commercial 1D–2D outputs in Surat were used strictly as read-only external benchmarks.

## Licence & Archival

Released under the OSI-approved **Apache License 2.0** (`Apache-2.0`). Upon manuscript acceptance, the final release will be permanently archived on Zenodo with a citable DOI.
