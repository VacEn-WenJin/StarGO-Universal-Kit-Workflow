"""Fit Gaia CMDs using a local table of PARSEC isochrones."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .catalog import cmd_mask

KG, KCOLOUR = 0.789, 1.083 - 0.634


class IsochroneGrid:
    def __init__(self, table):
        self.tracks = {}
        phot = ["G_BPmag", "G_RPmag", "Gmag"]
        valid = table.loc[np.isfinite(table[phot]).all(axis=1)]
        for (z, age), track in valid.groupby(["Zini", "logAge"], sort=True):
            t = track.sort_values("Mini")
            self.tracks[(round(float(z), 5), round(float(age), 4))] = np.c_[
                t.G_BPmag - t.G_RPmag, t.Gmag
            ]

    def fit(self, members, reference_age_yr, min_members=20):
        g = members.loc[cmd_mask(members)]
        if (
            len(g) < min_members
            or not np.isfinite(reference_age_yr)
            or reference_age_yr <= 0
        ):
            raise ValueError("Insufficient CMD photometry or invalid reference age")
        observed = np.c_[
            g.phot_bp_mean_mag - g.phot_rp_mean_mag,
            g.phot_g_mean_mag + 5 * np.log10(g.parallax) - 10,
        ]
        bounds = np.percentile(observed[:, 1], [1, 99]) + [-0.5, 0.5]
        keep_count = max(5, int(0.75 * len(g)))
        center = np.log10(reference_age_yr)

        def evaluate(track, av):
            shifted = track + [KCOLOUR * av, KG * av]
            keep = (shifted[:, 1] >= bounds[0]) & (shifted[:, 1] <= bounds[1])
            tree = cKDTree(shifted[keep] if keep.sum() >= 5 else shifted)
            distances = tree.query(observed)[0]
            return np.partition(distances, keep_count - 1)[:keep_count].mean()

        best = None
        for (z, age), track in self.tracks.items():
            if not center - 0.15 <= age <= center + 0.15:
                continue
            for av in np.arange(0.0, 3.8 + 1.0e-9, 0.1):
                score = evaluate(track, av)
                if best is None or score < best[0]:
                    best = (score, z, age, av)
        if best is None:
            raise ValueError("Reference age lies outside the supplied grid")
        _, z, age, coarse = best
        score, av = min(
            (evaluate(self.tracks[z, age], av), av)
            for av in np.arange(max(0.0, coarse - 0.3), coarse + 0.3 + 1.0e-9, 0.02)
        )
        return dict(
            n_fit=len(g),
            age_yr=10.0**age,
            Av_iso=av,
            metallicity_Z=z,
            iso_departure=score,
        )
