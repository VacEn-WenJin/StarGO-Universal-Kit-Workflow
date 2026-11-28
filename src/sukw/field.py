"""Train or reuse a field SOM and identify a reference-anchored stellar group."""

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.spatial import cKDTree
from .catalog import cmd_mask


def features(stars):
    if {"X", "Y", "Z"}.issubset(stars):
        xyz = stars[["X", "Y", "Z"]].to_numpy(float)
    else:
        from astropy.coordinates import SkyCoord
        import astropy.units as u

        sky = SkyCoord(ra=stars.ra.to_numpy() * u.deg, dec=stars.dec.to_numpy() * u.deg)
        xyz = sky.galactic.cartesian.xyz.value.T * (
            1000 / stars.parallax.to_numpy()[:, None]
        )
    a = np.column_stack([xyz, stars.pmra, stars.pmdec])
    if not np.isfinite(a).all():
        raise ValueError("Field contains nonfinite astrometry")
    return a


def train(real, mock, size=100, epochs=1000, batch=64, seed=42, device="cpu"):
    import torch

    if size < 2 or min(epochs, batch) < 1:
        raise ValueError("Invalid SOM dimensions or training schedule")
    obs, sim = features(real), features(mock)
    lo, hi = np.percentile(np.vstack([obs, sim]), [2.5, 97.5], axis=0)
    scale = 1 / np.where(hi > lo, hi - lo, 1.0)
    offset = -lo * scale
    torch.manual_seed(seed)
    data = torch.as_tensor(obs * scale + offset, dtype=torch.float32, device=device)
    weights = torch.empty((size * size, obs.shape[1]), device=device)
    torch.nn.init.xavier_uniform_(weights)
    ij = torch.cartesian_prod(
        torch.arange(size, device=device), torch.arange(size, device=device)
    ).float()
    with torch.no_grad():
        for epoch in range(epochs):
            decay = 1 - epoch / epochs
            for rows in torch.randperm(len(data), device=device).split(batch):
                x = data[rows]
                bmu = torch.cdist(x, weights).argmin(dim=1)
                grid_distance = (ij[None, :, :] - ij[bmu, None, :]).square().sum(dim=2)
                h = torch.exp(-grid_distance / ((size * decay / 2) ** 2 + 1.0e-12))
                weights += (
                    0.3 * decay * (h.T @ x - h.sum(dim=0)[:, None] * weights) / len(x)
                )
    weights = weights.cpu().numpy().reshape(size, size, -1)
    dr = np.linalg.norm(np.diff(weights, axis=0), axis=2)
    dc = np.linalg.norm(np.diff(weights, axis=1), axis=2)
    logu = np.log(
        np.pad(dr[:, :-1] + dc[:-1, :], ((0, 1), (0, 1)), mode="edge") + 1.0e-12
    )
    return dict(weights=weights, scaler_scale=scale, scaler_min=offset, log_u=logu)


def cell_indices(frame, model):
    weights = model["weights"]
    shape = weights.shape[:2]
    v = features(frame) * model["scaler_scale"] + model["scaler_min"]
    i = cKDTree(weights.reshape(-1, weights.shape[-1])).query(v)[1]
    return np.array(np.unravel_index(i, shape)).T


def occupancy(cells, shape):
    h = np.zeros(shape, int)
    np.add.at(h, tuple(cells.T), 1)
    return h


def grow_patch(logu, counts, mock, seed):
    history = []
    chosen = None
    ratio = counts.sum() / mock.sum()
    for threshold in np.percentile(logu, np.arange(0.5, 40.01, 0.5)):
        groups, _ = label(logu <= threshold)
        mark = groups[tuple(seed)]
        if not mark:
            continue
        region = groups == mark
        n = int(counts[region].sum())
        m = int(mock[region].sum())
        history.append((n, m))
        if n < 5:
            continue
        old_n, old_m = history[max(0, len(history) - 17)]
        marginal = ratio * (m - old_m) / (n - old_n) if n > old_n else 0.0
        fraction = ratio * m / n
        if len(history) > 17 and (marginal > 0.5 or fraction > 0.25):
            break
        chosen = (region, fraction)
    return chosen


def clip_astrometry(stars):
    mask = np.ones(len(stars), bool)
    for _ in range(2):
        good = np.ones(len(stars), bool)
        for col in ("pmra", "pmdec", "parallax"):
            v = stars[col].to_numpy(float)
            ref = v[mask & np.isfinite(v)]
            if len(ref) < 10:
                continue
            center = np.median(ref)
            s = 1.4826 * np.median(np.abs(ref - center))
            if s > 0:
                good &= ~(np.isfinite(v) & (np.abs(v - center) > 3 * s))
        candidate = mask & good
        if candidate.sum() < 8 or np.array_equal(candidate, mask):
            break
        mask = candidate
    return stars.loc[mask].copy()


def cmd_clean(stars, track):
    """Apply the production CMD exclusion using the reddened reference track."""
    good = cmd_mask(stars)
    if good.sum() < 10:
        return stars
    cr = (track.G_BPmag - track.G_RPmag).to_numpy()
    gr = track.Gmag.to_numpy()
    points = np.column_stack(
        [
            (stars.phot_bp_mean_mag - stars.phot_rp_mean_mag)[good],
            (stars.phot_g_mean_mag + 5 * np.log10(stars.parallax) - 10)[good],
        ]
    )
    model = np.column_stack([cr, gr])
    off = points - model[cKDTree(model).query(points)[1]]
    vec = np.array([0.449, 0.789])
    a = off @ vec / (vec @ vec)
    edges = np.linspace(cr.min(), cr.max(), 41)
    centres = []
    mags = []
    for l, r in zip(edges[:-1], edges[1:]):
        use = (cr >= l) & (cr < r)
        if use.any():
            centres.append((l + r) / 2)
            mags.append(gr[use].max())
    binary = np.zeros(len(points), bool)
    if len(centres) >= 2:
        x, y = points.T
        delta = y - np.interp(x, centres, mags)
        binary = (
            (x >= centres[0]) & (x <= centres[-1]) & (delta < -0.375) & (delta > -0.9)
        )
    rejected = stars.index[good][~binary & (np.abs(a - np.median(a)) > 0.40)]
    return stars.drop(index=rejected)


def select(real, mock, model, hunt_ids, external_ids=(), track=None):
    rb = cell_indices(real, model)
    mb = cell_indices(mock, model)
    logu = model["log_u"]
    ro = occupancy(rb, logu.shape)
    mo = occupancy(mb, logu.shape)
    hunt_ids = set(hunt_ids)
    for source, ids in [("external", external_ids), ("Hunt", hunt_ids)]:
        matched = real.source_id.isin(ids).to_numpy()
        if matched.sum() < 5:
            continue
        occ = occupancy(rb[matched], logu.shape)
        seeds = np.argwhere(occ == occ.max())
        seed = seeds[np.argmin(logu[tuple(seeds.T)])]
        grown = grow_patch(logu, ro, mo, seed)
        if grown is None:
            continue
        mask, contam = grown
        stars = clip_astrometry(real.loc[mask[tuple(rb.T)]])
        if track is not None:
            stars = cmd_clean(stars, track)
        if len(stars) >= 8:
            if not stars.source_id.isin(hunt_ids).any():
                break
            return stars, dict(region=mask, rb=rb, anchor=source, contamination=contam)
    return real.iloc[:0].copy(), dict(
        region=np.zeros_like(logu, bool),
        rb=rb,
        anchor="unresolved",
        contamination=np.nan,
    )
