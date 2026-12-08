# ADR-0004: Scalability and interoperability across cities and use cases

- Status: proposed (2026-10-22)

## Context

FloodAstra+ must serve very different cases on one engine:
- Gurugram: urban drainage, city DSS, nowcast
- Navsari / PM MITRA: design study, tide-locked outfalls, 1D creeks
- Vijayawada: riverine, canal inflow
- Surat: tidal river, creeks, wetlands, scenario research
- future cities, each arriving with different data

## Decision

1. **A city is a project, not a fork.** Each city is a separate project package (its own repo or folder) containing:
   - case YAML files (versioned schema)
   - an input manifest (paths + SHA-256)
   - project-specific analysis

   The engine never changes per city (ADR-0003).
2. **Onboarding pipeline** (CLI): `init → doctor → inventory → build-domain → validate → run → report`.
   - `doctor`/`inventory` check inputs against data contracts: CRS, units, extents, nodata, gaps.
   - `validate` checks the case against engine capabilities before allocating memory.
3. **Importers at the edges.** Readers convert external formats into the engine's internal SI arrays:
   - DEM/DTM (GeoTIFF)
   - land cover (ESA WorldCover, municipal maps)
   - drains (shapefile/GeoPackage, SWMM .inp)
   - MIKE+ (sqlite, .mesh, cross-section text)
   - HEC-RAS geometry
   - forcing (CSV, NetCDF, IMD, radar)

   New sources mean a new importer, not engine changes.
4. **Capability declarations.** A case declares the processes it needs (tide, inflow, point sources, pipes, open channels, structures, infiltration, later groundwater). The component registry assembles exactly those. An unsupported request fails at `validate` with a clear message.
5. **Scale path:**
   - adaptive meshes
   - an active (wet) cell set
   - automatic memory budgeting per machine (Mac 512 GB, GB10 121 GB)
   - streamed and compressed outputs
   - for domains beyond one GPU: **domain decomposition** into tiles with halo exchange (multi-GPU or multi-machine), behind the same component interfaces
6. **Standard outputs for interoperability:**
   - rasters: Cloud-Optimised GeoTIFF
   - time series and fields: NetCDF-CF/Zarr
   - tables: GeoParquet/CSV
   - documented variable names and units
   - a stable Python and HTTP API for DSS and digital-twin front ends

   Accounting outputs work with any class map.
7. **Each city contributes a small regression case** to CI. Adding a feature for one city cannot silently break another.
8. **Versioning:** semantic versions for the engine; versioned case schema with automatic migrations; deprecations announced one minor release ahead.
9. **Operations:** one job queue across the Mac and DGX, scenario manifests, and provenance for every run (ADR-0002, plan §8).

## Consequences

- Onboarding a new city becomes data work (importers, QA, case files), not engine surgery.
- Engine growth is driven by general capabilities, each tested against all city regression cases.
