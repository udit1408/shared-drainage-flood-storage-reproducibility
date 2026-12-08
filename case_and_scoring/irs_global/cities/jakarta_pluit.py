"""Jakarta, Pluit polder (Indonesia): X-JKT city extension (Udit, 7 Nov 2026). The area drained by the Pluit pumping
station (Waduk Pluit reservoir -> Jakarta Bay), a pumped polder below high tide in North and Central Jakarta.

Prepared by case/prepare_jakarta.py (not case/prepare.py): UTM 48S, 20 m, DeltaDTM v1.1 bare-earth terrain (EGM2008,
2011-15 epoch, no subsidence shift), OSM drains burned, GHS-POP 2020, WorldCover 2021. Water leaves only through the
Pluit pumps (case/pumps.py) against the measured sea level (IOC koli); the perimeter is closed (Kanal Banjir Barat
and Ciliwung embankments, sea dike). Storm: 1 Jan 2020, IMERG Final half-hourly x 1.73 (lock A20, BMKG gauges).
Datum: m EGM2008 = mean sea level (as cities/jakarta.py); Priok Peil (mPP) = EGM2008 + PP_OFFSET_M (case/prepare_jakarta.py).
"""

CITY = {
    "name": "jakarta_pluit",
    "inputs_from": "jakarta",
    "country": "Indonesia",
    "crs": 32748,                                    # UTM 48S
    "bbox_ll": (106.755, -6.225, 106.875, -6.085),   # grid window; the domain is the Pluit drainage area inside it
    "centre_ll": (106.800, -6.118),                  # Waduk Pluit
    # 20 m (as X-ROT): the urban drains are 5-20 m wide; DeltaDTM itself is 1 arcsec (~30 m)
    "cell_m": 20.0,
    "dem_source": "deltadtm",
    "worldcover_tiles": ["S09E105"],
    "ghs_pop_tile": "R10_C29",
    "dsm_to_dtm": {"enable": False},                 # DeltaDTM is already bare earth
    "boundary": {"type": "none"},
    "land_perimeter": "closed",
    "initial_fill": False,
    "receiver": {"mode": "generic"},
    "storm_hours": 24.0,
    "run_hours": 48.0,
    "notes": [
        "Terrain epoch 2011-15 (DeltaDTM from Copernicus GLO-30); North Jakarta subsides ~3-10 cm/yr, so by 2020 the "
        "ground is ~0.2-0.7 m lower. No shift applied (no open subsidence field): stated limit.",
        "Single documented pumping station (Pluit, JICA 2017 ex-post evaluation). Pasar Ikan (6 x 5 m3/s, 2013, 3.4 km "
        "upstream) and other DSDA stations are not modelled.",
        "No sewer / micro-drain network: OSM drains, canals and rivers >= the OSM mapping only.",
    ],
}
