# ADR-0001: Consolidate from flood_model/src/gpu_flood

- Status: accepted (2026-10-22)
- Decided by: Udit Bhatia, with Claude

## Context

The lab's flood engine exists in several diverging copies:
- `flood_model/src/gpu_flood` (newest; Gurugram v2)
- the `FloodAstra/flood_model_core` copy (older)
- per-run snapshots in the Navsari runners
- DGX working copies with dedicated CUDA kernels

Capabilities are spread across them: tide and open channels in Navsari, river inflow in Vijayawada, CUDA kernels on the DGX.

## Decision

- Start FloodAstra+ from the working tree of `flood_model/src/gpu_flood`. Copy it unchanged into `floodastra.core`, rewriting only its import paths. Record the source commit and file hashes in `provenance/`.
- Port features from the other copies as tested components, each with its own provenance record.
- Do not edit the source trees, which are in active use by other sessions.

## Consequences

- Behaviour is preserved at import, and legacy tests act as the first regression net.
- Refactoring into components (ADR-0004, to come) happens behind those tests.
- Old copies are frozen once their cases migrate (milestone M8).
