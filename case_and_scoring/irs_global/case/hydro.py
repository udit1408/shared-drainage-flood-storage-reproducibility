"""Flow routing on the grid: priority-flood (Barnes et al. 2014, Comput. Geosci. 62:117) from outlet cells, which gives
depression-filled elevations and, through the order cells are reached, a downstream pointer for every cell (flats and
filled pits drain towards the outlet they were reached from). Flow accumulation and HAND (height above the nearest
drainage cell along the flow path; Rennó et al. 2008, RSE 112:3469) follow from one pass each."""

from __future__ import annotations

import heapq

import numpy as np


def priority_flood(z: np.ndarray, outlet: np.ndarray, valid: np.ndarray):
    """Return (filled z, downstream index (flat; -1 at outlets), visit order (flat indices))."""
    ny, nx = z.shape
    zf = z.ravel().astype(np.float64).copy()
    ok = valid.ravel()
    seen = ~ok.copy()
    down = np.full(zf.size, -1, np.int64)
    order = np.empty(int(ok.sum()), np.int64)
    heap = []
    cnt = 0
    for i in np.flatnonzero(outlet.ravel() & ok):
        heap.append((zf[i], cnt, int(i)))
        cnt += 1
        seen[i] = True
    # domain edge cells of the valid area also act as outlets (water can leave the window)
    v2 = valid.copy()
    edge = v2 & ~(np.pad(v2, 1)[2:, 1:-1] & np.pad(v2, 1)[:-2, 1:-1] & np.pad(v2, 1)[1:-1, 2:] & np.pad(v2, 1)[1:-1, :-2])
    for i in np.flatnonzero(edge.ravel() & ~seen):
        heap.append((zf[i], cnt, int(i)))
        cnt += 1
        seen[i] = True
    heapq.heapify(heap)
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    k = 0
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        zc, _, i = pop(heap)
        order[k] = i
        k += 1
        r, c = divmod(i, nx)
        for dr, dc in offs:
            rr, cc = r + dr, c + dc
            if rr < 0 or rr >= ny or cc < 0 or cc >= nx:
                continue
            j = rr * nx + cc
            if seen[j]:
                continue
            seen[j] = True
            down[j] = i
            if zf[j] < zc:
                zf[j] = zc
            push(heap, (zf[j], cnt, j))
            cnt += 1
    return zf.reshape(ny, nx), down, order[:k]


def accumulation(down: np.ndarray, order: np.ndarray, weight: np.ndarray) -> np.ndarray:
    acc = weight.ravel().astype(np.float64).copy()
    for i in order[::-1]:
        d = down[i]
        if d >= 0:
            acc[d] += acc[i]
    return acc.reshape(weight.shape)


def hand(z: np.ndarray, down: np.ndarray, order: np.ndarray, drain: np.ndarray) -> np.ndarray:
    base = np.full(z.size, np.nan)
    zr, dr = z.ravel(), drain.ravel()
    for i in order:
        if dr[i]:
            base[i] = zr[i]
        else:
            d = down[i]
            base[i] = base[d] if d >= 0 else zr[i]
    return (zr - base).reshape(z.shape)


def through(down: np.ndarray, order: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Cells whose flow path passes through a seed cell (seed included)."""
    s = seed.ravel().copy()
    for i in order:
        d = down[i]
        if d >= 0 and s[d]:
            s[i] = True
    return s.reshape(seed.shape)


def outlet_of(down: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Flat index of the outlet cell each cell drains to."""
    out = np.arange(down.size)
    for i in order:
        d = down[i]
        if d >= 0:
            out[i] = out[d]
    return out
