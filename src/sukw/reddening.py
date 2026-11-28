"""Spatial interquartile width of local Gaia color excess."""

import numpy as np
from .isochrone import KCOLOUR

MIN_N, NEAR_K, MAX_SPLITS = 10, 6, 15


def to_tangent(ra, dec):
    ra = np.asarray(ra, float).copy()
    dec = np.asarray(dec, float)
    if ra.max() - ra.min() > 180.0:
        ra[ra > 180.0] -= 360.0
    ra_med = float(np.median(ra))
    dec_med = float(np.median(dec))
    x = (ra - ra_med) * np.cos(np.radians(dec_med)) * 60.0
    y = (dec - dec_med) * 60.0
    return x, y, ra_med, dec_med


def split_rec(rec, axis):
    xmin, xmax, ymin, ymax = rec
    if axis == 0:
        xmid = 0.5 * (xmin + xmax)
        return [[xmin, xmid, ymin, ymax], [xmid, xmax, ymin, ymax]]
    ymid = 0.5 * (ymin + ymax)
    return [[xmin, xmax, ymin, ymid], [xmin, xmax, ymid, ymax]]


def _count(x, y, rec):
    return int(
        np.count_nonzero((x >= rec[0]) & (x < rec[1]) & (y >= rec[2]) & (y < rec[3]))
    )


def build_grid(x, y, ebv, ebv_err, min_n=MIN_N, near_k=NEAR_K, max_splits=MAX_SPLITS):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ebv = np.asarray(ebv, float)
    ebv_err = np.asarray(ebv_err, float)
    n_tot = len(x)
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    eps = 1e-9 * span
    box = [xmin, xmax + eps, ymin, ymax + eps]
    area = (box[1] - box[0]) * (box[3] - box[2])
    init = np.sqrt(2.0 * area / max(n_tot, 1))
    nx = max(int((box[1] - box[0]) / init), 1)
    ny = max(int((box[3] - box[2]) / init), 1)
    xe = np.linspace(box[0], box[1], nx + 1)
    ye = np.linspace(box[2], box[3], ny + 1)
    sums, rests = [], []
    for i in range(nx):
        for j in range(ny):
            rec = [xe[i], xe[i + 1], ye[j], ye[j + 1]]
            (rests if _count(x, y, rec) >= min_n else sums).append(rec)
    splits = 0
    while rests and splits <= max_splits:
        splits += 1
        axis = splits % 2
        nxt = []
        for rec in rests:
            for sub in split_rec(rec, axis):
                (nxt if _count(x, y, sub) >= min_n else sums).append(sub)
        rests = nxt
    sums.extend(rests)
    cells = []
    for rec in sums:
        cx, cy = 0.5 * (rec[0] + rec[1]), 0.5 * (rec[2] + rec[3])
        m = (x >= rec[0]) & (x < rec[1]) & (y >= rec[2]) & (y < rec[3])
        n = int(m.sum())
        if n >= near_k:
            ce, we = ebv[m], ebv_err[m]
        else:
            idx = np.argsort((x - cx) ** 2 + (y - cy) ** 2)[:near_k]
            ce, we = ebv[idx], ebv_err[idx]
        w = 1.0 / np.clip(we, 1e-6, None) ** 2
        val = float(np.sum(ce * w) / np.sum(w))
        cells.append(
            dict(
                xmin=rec[0],
                xmax=rec[1],
                ymin=rec[2],
                ymax=rec[3],
                cx=cx,
                cy=cy,
                n=n,
                ebv=val,
                ebv_err=float(1.0 / np.sqrt(np.sum(w))),
            )
        )
    return cells, box


def assign_cells(x, y, cells):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.full(len(x), -1, dtype=int)
    for k, c in enumerate(cells):
        m = (x >= c["xmin"]) & (x < c["xmax"]) & (y >= c["ymin"]) & (y < c["ymax"])
        out[m] = k
    return out


def grid_diffext(cells, min_cell_n=1):
    vals = np.array([c["ebv"] for c in cells if c["n"] >= min_cell_n], float)
    if vals.size < 2:
        return np.nan, vals
    iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    return iqr, vals


def measure(members):
    good = members.dropna(subset=["ra", "dec", "ebpminrp_gspphot"])
    if len(good) < 6:
        return dict(n_color=len(good), n_reddening_cells=0, delta_E=np.nan)
    x, y, *_ = to_tangent(good.ra, good.dec)
    error = ((good.ebpminrp_gspphot_upper - good.ebpminrp_gspphot_lower) / 2).to_numpy(
        copy=True
    )
    valid = np.isfinite(error) & (error > 0)
    error[~valid] = np.median(error[valid]) if valid.any() else 1.0
    cells, _ = build_grid(x, y, good.ebpminrp_gspphot.to_numpy(), error)
    width, values = grid_diffext(cells)
    return dict(
        n_color=len(good),
        n_reddening_cells=len(values),
        delta_E=width / KCOLOUR,
    )
