"""RECONNECTED scenario (S4): the surviving tanks linked along the valley cascade (the rajakaluve role).

Rule (fixed before any run, 2026-10-26; Surat-S4-like):
1. Tanks = designated receiver cells, labelled (8-connected) into tanks.
2. From each tank, the outlet = the tank cell whose priority-flood pointer leaves the tank at the lowest filled level;
   follow the pointers (the DEM flow path) downstream until the path enters another tank, leaves the domain or
   exceeds max_path_m. Only paths that reach another tank are built.
3. Channel = the path cells outside tanks, one cell (30 m) wide (nominal rajakaluve width reported); invert graded
   linearly from the upstream tank's deepened outlet bed to the downstream tank's deepened entry bed, at least
   min_channel_depth_m below the ground of each cell, and non-increasing downstream. S4 bed = min(S3 bed, invert).
4. No walls on these channels (S2 walls stay on the OSM urban channels).
"""
from __future__ import annotations

import numpy as np


def build(c: dict, g, z_bed, rec, dom, down, channel):
    from scipy import ndimage

    r = c["reconnect"]
    dz = c["receiver"]["deepen_m"]
    lab, n = ndimage.label(rec & dom, structure=np.ones((3, 3)))
    flat_lab = lab.ravel()
    zf = z_bed.ravel()
    ny, nx = z_bed.shape
    maxsteps = int(r["max_path_m"] / g.cell * 1.5)
    cells = np.zeros(z_bed.size, bool)
    inv = np.full(z_bed.size, np.inf)
    links = []
    tank_cells = [np.flatnonzero(flat_lab == k) for k in range(n + 1)]
    for k in range(1, n + 1):
        tc = tank_cells[k]
        d = down[tc]
        exits = tc[(d >= 0) & (flat_lab[np.maximum(d, 0)] != k)]
        if exits.size == 0:
            continue
        out = exits[np.argmin(zf[exits])]
        path, cur, length, j = [], int(down[out]), 0.0, 0
        while cur >= 0 and len(path) < maxsteps:
            if flat_lab[cur] not in (0, k):
                j = int(flat_lab[cur])
                break
            if not dom.ravel()[cur]:
                break
            path.append(cur)
            cur = int(down[cur])
        if j == 0 or not path:
            continue
        p = np.array(path)
        rr, cc = np.divmod(p, nx)
        step = np.hypot(np.diff(np.r_[out // nx, rr]), np.diff(np.r_[out % nx, cc])) * g.cell
        s = np.cumsum(step)
        L = float(s[-1] + g.cell)
        if L > r["max_path_m"]:
            continue
        z_up, z_dn = zf[out] - dz, zf[cur] - dz
        lin = z_up + (z_dn - z_up) * s / L
        iv = np.minimum(lin, zf[p] - r["min_channel_depth_m"])
        iv = np.minimum.accumulate(iv)
        cells[p] = True
        inv[p] = np.minimum(inv[p], iv)
        links.append({"from": k, "to": j, "length_m": round(L, 1), "cells": int(p.size),
                      "cut_mean_m": float(np.mean(zf[p] - iv)), "cut_max_m": float(np.max(zf[p] - iv)),
                      "dug_m3": float(np.sum(np.maximum(zf[p] - iv, 0)) * g.cell ** 2)})
    cells &= ~channel.ravel()   # existing burned channels keep their bed, but take the invert if lower
    info = {"rule": __doc__.split("Rule")[1].strip(), "tanks": int(n), "links": len(links),
            "tanks_linked": len({l["from"] for l in links} | {l["to"] for l in links}),
            "channel_cells": int(cells.sum()), "channel_km": float(sum(l["length_m"] for l in links) / 1e3),
            "dug_m3_mesh": float(sum(l["dug_m3"] for l in links)),
            "dug_m3_nominal_width": float(sum(l["dug_m3"] for l in links) * r["nominal_width_m"] / g.cell),
            "nominal_width_m": r["nominal_width_m"], "links_detail": links[:300]}
    inv[~cells] = np.nan
    return cells.reshape(z_bed.shape), inv.reshape(z_bed.shape).astype(np.float32), info
