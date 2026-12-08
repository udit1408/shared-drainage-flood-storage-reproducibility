# ADR-0003: No project- or paper-specific code in the engine

- Status: accepted (2026-10-22)
- Decided by: Udit Bhatia

## Decision

FloodAstra+ contains only general capabilities, for example:
- boundaries, sources and channels
- structures
- flux lines
- accounting by user-supplied class maps

Project and paper material lives in separate repositories that depend on a tagged FloodAstra+ release:
- case files and data
- metric definitions (e.g. the IRS risk-sharing metrics)
- scenario sweeps, figures, manuscripts

Specifically:
- No city or paper special cases (`if surat`, `if gurugram`) in engine code.
- A capability needed by a project enters the engine only if it is generally useful, with tests and documentation, through normal review.
- Projects pin an exact engine tag. Later engine changes do not alter published results unless the project deliberately re-runs.
- The engine repository holds only small, shareable benchmark cases. Large or restricted validation data stays with its project and is referenced by path and hash.
