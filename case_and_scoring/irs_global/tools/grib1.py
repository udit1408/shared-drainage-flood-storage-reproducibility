"""Minimal GRIB1 reader (data only, no code execution) for NCEP Stage IV hourly precipitation files.

Supports: GDS type 5 (polar stereographic), BDS simple packing, optional bitmap. Returns the field and its
projected grid so a city box can be extracted:  read(path) -> dict(values (ny, nx) float32 with NaN for missing,
x (nx,), y (ny,) metres in the polar-stereographic plane, proj4 string).
"""

from __future__ import annotations

import math
import struct

import numpy as np


def _i3(b):
    return int.from_bytes(b, "big")


def _s3(b):
    v = _i3(b)
    return -(v & 0x7FFFFF) if v & 0x800000 else v


def _ibm_or_ieee(b):                 # GRIB1 reference value is IBM-format float
    s = -1.0 if b[0] & 0x80 else 1.0
    a = _i3(b[1:4])
    e = b[0] & 0x7F
    return s * a / 16777216.0 * 16.0 ** (e - 64)


def read(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"GRIB"
    p = 8
    pds_len = _i3(raw[p:p + 3])
    pds = raw[p:p + pds_len]
    flags = pds[7]
    dscale = struct.unpack(">h", bytes([pds[26] & 0x7F, pds[27]]))[0] * (-1 if pds[26] & 0x80 else 1)
    p += pds_len
    gds = None
    if flags & 0x80:
        gl = _i3(raw[p:p + 3])
        gds = raw[p:p + gl]
        p += gl
    bitmap = None
    if flags & 0x40:
        bl = _i3(raw[p:p + 3])
        bm = raw[p:p + bl]
        bitmap = np.unpackbits(np.frombuffer(bm[6:], np.uint8))
        p += bl
    bl = _i3(raw[p:p + 3])
    bds = raw[p:p + bl]
    assert gds is not None and gds[5] == 5, "only polar stereographic"
    nx, ny = struct.unpack(">HH", gds[6:10])
    la1, lo1, lov = _s3(gds[10:13]) / 1000.0, _s3(gds[13:16]) / 1000.0, _s3(gds[17:20]) / 1000.0
    dx, dy = _i3(gds[20:23]), _i3(gds[23:26])
    flags_b = bds[3]
    assert not (flags_b & 0xC0), "only simple packing on grid points"
    escale = struct.unpack(">h", bytes([bds[4] & 0x7F, bds[5]]))[0] * (-1 if bds[4] & 0x80 else 1)
    ref = _ibm_or_ieee(bds[6:10])
    nbits = bds[10]
    n = nx * ny
    if nbits:
        bits = np.unpackbits(np.frombuffer(bds[11:], np.uint8))
        m = int(bitmap[:n].sum()) if bitmap is not None else n
        bits = bits[: m * nbits].reshape(m, nbits)
        w = (1 << np.arange(nbits - 1, -1, -1)).astype(np.int64)
        packed = (bits.astype(np.int64) * w).sum(axis=1)
    else:
        m = int(bitmap[:n].sum()) if bitmap is not None else n
        packed = np.zeros(m, np.int64)
    vals = (ref + packed * 2.0 ** escale) / 10.0 ** dscale
    field = np.full(n, np.nan, np.float32)
    if bitmap is not None:
        field[bitmap[:n].astype(bool)] = vals
    else:
        field[:] = vals
    proj4 = f"+proj=stere +lat_0=90 +lat_ts=60 +lon_0={lov} +R=6371200 +units=m"
    from pyproj import Transformer
    x0, y0 = Transformer.from_crs(4326, proj4, always_xy=True).transform(lo1, la1)
    # scan: +i east, +j north (flag bit 0x40 set) for Stage IV; first point is the south-west corner
    jscan = bool(gds[27] & 0x40)
    x = x0 + dx * np.arange(nx)
    y = y0 + (dy if jscan else -dy) * np.arange(ny)
    return {"values": field.reshape(ny, nx), "x": x, "y": y, "proj4": proj4, "dx": dx, "dy": dy,
            "unit_scale": 1.0, "j_positive": jscan}
