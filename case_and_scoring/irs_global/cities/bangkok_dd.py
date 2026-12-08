"""Bangkok, Din Daeng polder (Thailand): X-BKK city extension (lock A35, Udit 9 Nov 2026). The pumped polder of central
Bangkok enclosed by Khlong Saen Saep (south), Khlong Lat Phrao (east), Khlong Bang Sue (north) and Khlong Prem Prachakon
(west), which holds the BMA Din Daeng / Huai Khwang / Makkasan drainage system (JICA Urban Redevelopment Study, Final
Report ch. 3.5.3, Table 3.14; inputs/bangkok/projects_2026-11/jica/jica_11685708_05.pdf).

Prepared by case/prepare_bangkok_dd.py (not case/prepare.py) from the bangkok 30 m layers (Copernicus DSM -> DTM,
WorldCover 2021, GHS-POP 2020) cropped to the polder. Water leaves only through the pumps (case/pumps.py) against the
measured levels of the receiving khlongs (ThaiWater / HII gauges). Storm: 24-27 Sep 2026 (BMA disaster declaration,
all 50 districts), IMERG Late scaled per day to BMA gauges (case/bangkok_dd_event.py). Datum: m MSL (Thai datum, taken
= EGM2008, as cities/bangkok.py).
"""

CITY = {
    "name": "bangkok_dd",
    "inputs_from": "bangkok",
    "country": "Thailand",
    "crs": 32647,                                    # UTM 47N, same grid as derived/bangkok (30 m)
    "bbox_ll": (100.505, 13.735, 100.625, 13.815),   # crop window; the domain is the polder inside it
    "centre_ll": (100.560, 13.775),                  # Din Daeng
    "cell_m": 30.0,
    "dem_source": "deltadtm",
    "worldcover_tiles": ["N12E099"],
    "ghs_pop_tile": "R8_C28",
    "dsm_to_dtm": {"enable": False},                 # taken from derived/bangkok (already lowered)
    "boundary": {"type": "none"},
    "land_perimeter": "closed",
    "initial_fill": False,
    "receiver": {"mode": "generic"},
    "storm_hours": 60.0,
    "run_hours": 72.0,
    "notes": [
        "Terrain: Copernicus GLO-30 DSM lowered to a DTM (5-px window, <= 6 m), not a bare-earth survey; Bangkok subsides "
        "~1-2 cm/yr (no shift).",
        "Pumps: JICA Table 3.14 stations discharging to the major khlongs (P1 14, P2 9, P4 8, P6 2, P7 6 = 39 m3/s), "
        "placed at the polder outlets (positions of the stations are not public); P5 (Sam Sen <-> Makkasan pond) is "
        "represented by the gravity connection of the pond to the drains.",
        "Bank overtopping of the receiving khlongs into the polder is not represented (only the pump head effect).",
        "No sewer / micro-drain network: OSM khlongs, canals and drains only.",
    ],
}
