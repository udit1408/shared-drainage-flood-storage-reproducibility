# Naming conventions

One name, one meaning. Release names appear only as tags; nothing else may look like a release.

## Engine (this repo)

| Thing | Pattern | Example |
|---|---|---|
| Release tag | `R<major>.<minor>[.<patch>]` | `R1.2` |
| Work branch | `<type>/<topic>`, type = `feat`, `fix`, `perf`, `docs`, `refactor` | `feat/flux-lines`, `fix/section-walls` |
| Release worktree (detached at a tag) | `FloodAstraPlus-R<x.y>` | `~/Documents/FloodAstraPlus-R1.2` |
| Work-branch worktree | `FloodAstraPlus-<type>-<topic>` | `~/Documents/FloodAstraPlus-feat-flux-lines` |
| Unreleased build in run metadata | `dev-<short hash>` | `dev-a58b342` |

Rules:
- Branches never start with `r`/`R` followed by a digit. On case-insensitive filesystems (macOS) a branch `r1.2` and a tag `R1.2` resolve ambiguously.
- A branch is deleted once it is merged; the merge commit keeps the history.
- Release numbering: see `RELEASES.md` (major = physics or results change, minor = capability or speed within tolerance, patch = fix with results unchanged).

## Cases (case repos, e.g. `irs_surat`)

| Thing | Pattern | Example |
|---|---|---|
| Case tag | `<case>-R<x.y>[-c<n>]` (`-c<n>` = case-only input change) | `surat-R1.2` |
| Run folder | `<case>_<scenario>_<release>[_<event>][_<experiment>-<setting>][_<host>]` | `surat_S3_R1.2_E2-deepen0.50m`, `surat_B_R1.2_jun2025_dgx` |

Run-folder parts:
- `<release>`: the engine tag, or `dev-<hash>` before a release.
- `<event>`: an observed event (`jun2025`, `sep2025`); omitted for the July 2026 design event.
- `<experiment>-<setting>`: experiment ID and value with units, e.g. `E2-deepen0.50m`, `E5-rain1.5x`, `INF-storage50pct`, `TAPI-cn70`.
- `<host>`: `dgx` for DGX runs; Mac runs carry no suffix.
- Every run's `summary.json` records the engine commit and the case commit.
