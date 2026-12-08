"""Copy the Gurugram source inputs (read-only originals) into inputs/ and write inputs/PROVENANCE.md.

    python case/copy_inputs.py            # copies missing files, verifies sha256 of existing copies
Sources are never modified: files are read and written to the case repo only.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
G = Path("$HOME/Documents/flood_Agent_parallel")
FA = Path.home() / "Documents/flood_agents"
CTX = G / "flood_model/outputs/v2_physics/run_tree/production_context"
SCN = CTX / "scenario/GGM-SINGLE_CITYWIDE_adaptive"
UTIL = G / "data/gurugram/raw_downloads_2026-06-05/UTILITY_LAYER_LINE_AND_POINT_DATA_TILL_05-06-2026"
JOB = G / "flood_model/outputs/operational_dss/jobs/20260806T184442Z_july2025_critical_3h_107mm"
V2 = G / "flood_model/outputs/v2_physics/runs/v2_final_107mm"
RECH = G / "flood_model/outputs/gurugram_citywide_gpu/d_june_5_actual_assets_20260605/01_inputs/recharge"

SHP = (".shp", ".shx", ".dbf", ".prj", ".cpg")
FILES: list[tuple[Path, str, str]] = [   # (source, destination under inputs/, role)
    (SCN / "citywide_backend/mesh/citywide_anuga_mesh_arrays.npz", "mesh/citywide_anuga_mesh_arrays.npz",
     "production mesh arrays (nodes, triangles, terrain, buildings, roads, LULC, Horton, porosity, edge open fraction)"),
    (SCN / "citywide_backend/mesh/citywide_anuga_mesh_summary.json", "mesh/citywide_anuga_mesh_summary.json", "mesh manifest"),
    (V2 / "gpu_triangular/gpu_triangular_alpha_outputs.npz", "production/gpu_triangular_alpha_outputs.npz",
     "v2_final_107mm outputs: final hydraulic active mask (694,895 cells), production max depth (reference only)"),
    (V2 / "gurugram_triangular_alpha_report.json", "production/gurugram_triangular_alpha_report.json",
     "v2_final_107mm report: boundary mode, Manning rule, Horton guarded rule, ledger"),
    (JOB / "hyetograph.csv", "rain/hyetograph_107mm_3h.csv", "design hyetograph 107.3 mm / 3 h + 3 h dry (July 2025 critical window)"),
    (JOB / "hyetograph_summary.json", "rain/hyetograph_107mm_3h_summary.json", "hyetograph metadata"),
    (SCN / "forcing/rainfall_hyetograph_hourly.csv", "rain/hyetograph_133mm_12h.csv", "133 mm / 12 h 'July 2025 reported event' hyetograph"),
    (JOB / "external_boundary_inflow/gurugram_external_boundary_inflow_july2025_critical_3h_107mm.csv",
     "inflow/external_boundary_inflow_107mm.csv", "DEM-derived perimeter run-on, 1,637 receivers (107 mm event)"),
    (CTX / "drainage/trunk_drain_legs.geojson", "drainage/trunk_drain_legs.geojson", "Legs 1-3 alignment (Leg 3 = Badshahpur drain)"),
    (CTX / "drainage/trunk_drain_hydraulic_parameters.csv", "drainage/trunk_drain_hydraulic_parameters.csv", "trunk barrel sections"),
    (CTX / "drainage/leg4_provisional_alignment_public_osm_utm43n.geojson", "drainage/leg4_provisional_alignment_public_osm_utm43n.geojson",
     "Leg 4 provisional alignment (public OSM)"),
    (CTX / "drainage/outfall_inventory.geojson", "drainage/outfall_inventory.geojson", "main-leg discharge terminals"),
    (CTX / "drainage/main_leg_discharge_points.csv", "drainage/main_leg_discharge_points.csv", "main-leg discharge terminals (table)"),
    (CTX / "drainage/source_listed_outfalls.csv", "drainage/source_listed_outfalls.csv", "SWMM outfall nodes listed in the source (reference only)"),
    (CTX / "drainage/probable_outfalls.csv", "drainage/probable_outfalls.csv", "probable nallah/creek connections (67 points, reference only)"),
    (CTX / "scenario/exchange_tables/outfall_tailwater_table.csv", "drainage/outfall_tailwater_table.csv", "tailwater cases"),
    (RECH / "surface_recharge_exchange_table.csv", "recharge/surface_recharge_exchange_table.csv", "114 ponds + 333 RWH units: storage, recharge"),
    (RECH / "surface_recharge_summary.json", "recharge/surface_recharge_summary.json", "recharge assumption policy"),
] + [(UTIL / f"{stem}{ext}", f"receivers/{stem}{ext}", role)
     for stem, role in (("POND_POLY_MCG_LIMIT_AREA", "MCG pond polygons (52)"),
                        ("POND_POINT_MCG_LIMIT_AREA", "MCG pond points (78)"),
                        ("PARKS_MCG_LIMIT_AREA", "MCG park polygons (1,783)"))
     for ext in SHP]


# v73 research terrain package: copied by the coordinating session from spark-9474 (source paths from
# GURUGRAM_MANIFEST_v73.json); here only hashed and checked against the manifest.
V73_SRC = "spark-9474:$HOME/research/terrain/gurugram/results/terrain-v47-canonical-gap-city/continuous/"
V73 = {"dtm_1m.tif": "bare-ground DTM, 1 m (v47 candidate in v73 package)",
       "building_obstacles_1m.tif": "unbuffered building footprint prior, 1 m",
       "road_presence_1m.tif": "survey road polygons, 1 m",
       "road_drain_crossings.geojson": "2,597 MCG storm line x surveyed road crossings (no inverts)",
       "municipal_city_mask_1m.tif": "MCG limit mask, 1 m (298.25 km2)",
       "source_support_1m.tif": "source-support code per pixel (8 = coarse 30 m FABDEM-derived)",
       "native_information_scale_m.tif": "nominal information spacing (1 or 30 m)",
       "mapped_water_unverified_1m.tif": "mapped water bodies, bathymetry unverified (v54 water provenance)",
       "model_readiness.json": "readiness and engineering holds",
       "GURUGRAM_MANIFEST_v73.json": "package manifest (sha256 per file, holds, licence)"}
V73_HOLDS = ["Research / non-commercial only (FABDEM-derived coarse component CC BY-NC-SA 4.0); no external release",
             "Survey vertical datum and independent ground control unverified (absolute_accuracy_verified = false)",
             "Sources 105/106 CRS unqualified",
             "Mapped-water stage, submerged ground and bathymetry unverified",
             "19 local canopy cells with source-support discrepancy",
             "Road-drain crossings: verified openings and inverts unavailable; no buried-drain terrain carving",
             "7,932 cells influenced by unresolved source-87 ground anchors",
             "hydraulic_conditioning_complete = false; sink_filling = false; release_ready = false"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for src, rel, role in FILES:
        dst = REPO / "inputs" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        s_src, s_dst = sha256(src), sha256(dst)
        if s_src != s_dst:
            raise SystemExit(f"hash mismatch: {dst}")
        size = dst.stat().st_size
        rows.append((rel, src, size, s_dst, role, "no (>50 MB, gitignored)" if size > 50e6 else "yes"))
    lines = ["# Inputs provenance", "",
             "Copied read-only from the Gurugram production model folders by `case/copy_inputs.py`; sources were not modified.",
             "SHA-256 of each copy equals its source at copy time. Files above 50 MB are not in git.", "",
             "| Copy (inputs/) | Source | Size (bytes) | SHA-256 | In git | Role |", "|---|---|---|---|---|---|"]
    lines += [f"| `{r}` | `{s}` | {n:,} | `{h}` | {g} | {role} |" for r, s, n, h, role, g in rows]
    import json

    man = json.loads((REPO / "inputs/terrain_v73/GURUGRAM_MANIFEST_v73.json").read_text())["files"]
    lines += ["", "## v73 research terrain package (inputs/terrain_v73/)", "",
              f"Copied read-only from `{V73_SRC}` (mapped_water from terrain-v54-water-provenance) by the coordinating "
              "session; sha256 checked here against GURUGRAM_MANIFEST_v73.json. Files above 50 MB are not in git.", "",
              "| Copy | Size (bytes) | SHA-256 | Manifest match | In git | Role |", "|---|---|---|---|---|---|"]
    for f, role in V73.items():
        p = REPO / "inputs/terrain_v73" / f
        h = sha256(p)
        ref = man.get(f, {}).get("sha256")
        match = "n/a (manifest itself)" if ref is None else ("yes" if ref == h else "NO")
        size = p.stat().st_size
        lines.append(f"| `terrain_v73/{f}` | {size:,} | `{h}` | {match} | {'no (>50 MB, gitignored)' if size > 50e6 else 'yes'} | {role} |")
    lines += ["", "Holds (from the manifest and model_readiness.json):", ""] + [f"- {x}" for x in V73_HOLDS]
    (REPO / "inputs/PROVENANCE.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} files; total {sum(r[2] for r in rows)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
