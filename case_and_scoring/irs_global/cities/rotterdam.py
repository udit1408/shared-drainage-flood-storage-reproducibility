"""Rotterdam (Netherlands): X-ROT city extension (Udit, 6 Nov 2026). Schieland: the HHSK polders and boezem of central
and north Rotterdam, a pumped polder system below sea level. Heights in m NAP (AHN4 and the peilbesluit levels are
both NAP; no conversion).

Prepared by case/prepare_rotterdam.py (not case/prepare.py): grid in RD New metres, AHN4 5 m terrain, BGT water,
peilgebieden target levels, CBS 100 m population. Water leaves only through the pumping stations (case/pumps.py);
the dike-ringed perimeter is closed. Storm: 14 Jul 2011 (KNMI gauge-adjusted radar, 67.8 mm at station 344 against
75.3 mm on the gauge; inputs/rotterdam/knmi_radar_2026-11/README.md).
"""

CITY = {
    "name": "rotterdam",
    "country": "Netherlands",
    "crs": 28992,                                    # RD New
    "bbox_ll": (4.36, 51.89, 4.62, 52.01),           # approximate, for maps only; the grid is grid_rd
    "centre_ll": (4.479, 51.922),                    # Rotterdam Centraal
    "grid_rd": {"x0": 88000.0, "x1": 105000.0, "y0": 433880.0, "y1": 447000.0},
    "ahn4_box_rd": (80000.0, 425000.0, 105000.0, 447000.0),
    # 20 m: the boezem canals and singels are 15-40 m wide and must be at least one cell wide; 30 m (Houston) would
    # merge most of them into land cells. 20 m keeps the domain (~160 km2) under the 1.5 M-cell budget.
    "cell_m": 20.0,
    "dem_source": "ahn4",
    "dem_tiles": [f"ahn4_dtm5m_x{x}_y{y}" for x in (80000, 85000, 90000, 95000, 100000) for y in (425000, 436000)],
    "worldcover_dir": "impervious_2026-11/esa_worldcover",
    "worldcover_tiles": ["N51E003"],
    "cbs_gpkg_dir": "derived/rotterdam/cbs",  # unzipped from inputs/rotterdam/population/2026-cbs_vk100_2025_v1.zip
    "dsm_to_dtm": {"enable": False},
    "boundary": {"type": "none"},
    "land_perimeter": "closed",
    "initial_fill": False,
    "receiver": {"mode": "generic"},
    "storm_hours": 24.0,
    "run_hours": 48.0,
    "notes": [
        "Polder ditches narrower than half a 20 m cell are land in the model: their storage is missing (conservative "
        "for flooding).",
        "No sewer network (as Houston): rain reaches the canals over the surface only.",
        "Pump capacities from IMWA maximalecapaciteit, read as m3/min (unit not stated in the schema; inferred from "
        "the value ranges).",
    ],
}
