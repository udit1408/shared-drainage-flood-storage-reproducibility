# FloodAstra+

A modular, fully coupled 1D–2D GPU flood model from the MIR Lab, IIT Gandhinagar. It runs on:

- **macOS** (Apple MLX / Metal), for development and large single runs
- **NVIDIA DGX** (CUDA via CuPy and dedicated kernels), for batch scenario queues
- **NumPy** (float64 reference), for tests and debugging

FloodAstra+ consolidates the lab's FloodAstra code (Gurugram city model, Navsari design runners, Vijayawada riverine runner) into one engine. City, design and research projects configure the engine; they do not fork it.

## Status

`0.1.0`: production status and validation in `docs/PRODUCTION_STATUS.md`.
Validated against MIKE+ on Surat (1.66 M cells, 867-node creek network): CSI 0.90–0.92,
max-depth bias −0.08 m; 14 h event in ~10 min (Mac) / ~11 min (DGX).

- `src/floodastra/core/` is the engine imported **unchanged** from `flood_model/src/gpu_flood`. Only the import paths were rewritten; see `provenance/`.
- `tests/legacy/` contains the engine tests imported unchanged.
- New code is added as components around the core, following `docs/decisions/`.

## Quick start (macOS)

```sh
python3.12 -m venv ~/.venvs/floodastra-plus          # keep the venv OUTSIDE ~/Documents (see note)
~/.venvs/floodastra-plus/bin/pip install -e ".[mlx,dev]"
~/.venvs/floodastra-plus/bin/pytest
```

Note: if the repository lives under an iCloud-synced `~/Documents`, macOS can mark files inside
an in-repo `.venv` as hidden; Python 3.12 then silently skips the editable-install `.pth` file and
`import floodastra` fails. Keeping the environment in `~/.venvs/` avoids this.

On the DGX, install with `.[cuda,dev]` instead.

## Test gates

- **Mac:** `sh tools/hooks/install.sh` once per checkout. Every `git push` then runs the full suite and refuses to push on a failure.
- **DGX:** the bare repository's `post-receive` hook (`tools/hooks/post-receive`) tests each pushed commit on CUDA in a scratch tree.
  - Each result goes in `ci/<commit>.log`.
  - The latest line is in `ci/latest`: `ssh ci-host cat lab_research/git/FloodAstraPlus.git/ci/latest`.

## Rules

1. General capabilities only. No project- or paper-specific code in the engine (ADR-0003).
2. A feature is done when its tests pass on NumPy, MLX and CUDA (ADR-0002).
3. Every published or delivered number cites a tagged release and a case hash.
4. No data, results or credentials in the repository.

## Layout

```
src/floodastra/core/      2D engine (imported, then fused GPU kernels added)
src/floodastra/kernels/   fused CUDA and Metal kernels (2D step, sources, bank exchange)
src/floodastra/physics/   1D channel network, hydraulic structures
src/floodastra/coupling/  conservative 1D-2D bank coupling (coupler)
src/floodastra/forcing/   time series, stage boundaries, inflows, point sources
src/floodastra/outputs/   event maxima, class accounting, polygon budgets
src/floodastra/io/        MIKE .mesh and lateral-link readers
src/floodastra/mesh/      vectorised edges, Morton reorder, sliver cleanup
tests/legacy/          imported engine tests
docs/decisions/        architecture decision records (ADRs)
provenance/            import records with source commit and file hashes
```
