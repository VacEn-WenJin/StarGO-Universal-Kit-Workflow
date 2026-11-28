"""Resolve repeated detections and allocate conflicting Gaia memberships across fields."""

from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd

KEY = "cluster_name"
SID = "source_id"
AST = ["ra", "dec", "parallax", "pmra", "pmdec"]
PHOT = ["parallax", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]
FLOOR = np.array([0.01, 0.01, 0.02, 0.03, 0.03])


def cmd_mask(frame):
    return np.isfinite(frame[PHOT]).all(axis=1) & frame.parallax.gt(0)


def offsets(data, center):
    delta = np.asarray(data, dtype=float) - center
    delta[..., 0] = ((delta[..., 0] + 180) % 360 - 180) * np.cos(np.deg2rad(center[1]))
    return delta


def reference_model(frame):
    data = frame[AST].dropna().to_numpy(dtype=float)
    if not len(data):
        raise ValueError("Cannot resolve memberships without reference astrometry")
    center = np.median(data, axis=0)
    angles = np.deg2rad(data[:, 0])
    origin = np.rad2deg(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
    center[0] = (origin + np.median((data[:, 0] - origin + 180) % 360 - 180)) % 360
    scale = np.maximum(FLOOR, 1.4826 * np.median(np.abs(offsets(data, center)), axis=0))
    return center, scale


def reconcile(members, references, *, min_cmd=20, overlap=0.5, core_distance=2.0):
    """Inputs are candidate cluster/source pairs and their external astrometric references.

    Only repeated source IDs compete. An adopted detection retains its own candidate stars.
    All identifier columns must be exact integers on input. Returns the final member table,
    the cluster decisions, and pair-level evidence for the reconciliation.
    """
    for frame in (members, references):
        if not pd.api.types.is_integer_dtype(frame[SID]) or frame[SID].isna().any():
            raise ValueError("source_id must be read as a non-null integer")
        if frame.duplicated([KEY, SID]).any():
            raise ValueError("Duplicate source within a named input list")
    members = members.reset_index(drop=True)
    groups = {n: g for n, g in members.groupby(KEY, sort=True)}
    ref = {n: g for n, g in references[references.prob.ge(0.5)].groupby(KEY)}
    reference_ids = {n: set(g[SID]) for n, g in ref.items()}
    selected_ids = {n: set(g[SID]) for n, g in groups.items()}
    active = set(groups)
    decisions = {}
    repeated = members[members[SID].duplicated(False)]
    involved = sorted(repeated[KEY].unique())
    models = {
        n: reference_model(ref[n] if n in ref and len(ref[n]) >= 5 else groups[n])
        for n in involved
    }
    pairs = Counter()
    for _, g in repeated.groupby(SID):
        pairs.update(combinations(sorted(g[KEY]), 2))
    edges = {}
    evidence = []
    for (a, b), common in sorted(pairs.items()):
        selected = common / min(len(groups[a]), len(groups[b]))
        A, B = reference_ids.get(a, set()), reference_ids.get(b, set())
        share = len(A & B) / min(len(A), len(B)) if A and B else 0.0
        ca, sa = models[a]
        cb, sb = models[b]
        separation = np.linalg.norm(offsets(ca, cb) / np.hypot(sa, sb))
        duplicate = (
            selected > overlap
            and share > overlap
            and separation <= core_distance
            and min(len(A), len(B)) >= 5
        )
        evidence.append((a, b, common, selected, share, separation, duplicate))
        if duplicate:
            edges.setdefault(a, set()).add(b)
            edges.setdefault(b, set()).add(a)
    # Compare each detection directly with its representative; do not collapse a chain.
    priority = sorted(
        edges,
        key=lambda n: (
            -len(reference_ids[n]),
            -len(reference_ids[n] & selected_ids[n]),
            n,
        ),
    )
    for winner in priority:
        if winner in active:
            for loser in sorted(edges[winner] & active):
                active.remove(loser)
                decisions[loser] = ("repeated_detection", winner)
    repeated = repeated.copy()
    repeated["reference_probability"] = 0.0
    repeated["astrometric_cost"] = 0.0
    for name, indices in repeated.groupby(KEY).groups.items():
        block = repeated.loc[indices]
        if name in ref:
            probs = ref[name].set_index(SID).prob
            repeated.loc[indices, "reference_probability"] = (
                block[SID].map(probs).fillna(0.0)
            )
        center, scale = models[name]
        error = np.zeros((len(block), 5))
        for j, k in enumerate(["parallax_error", "pmra_error", "pmdec_error"], start=2):
            if k in block:
                error[:, j] = np.nan_to_num(block[k].to_numpy(float), nan=0.0)
        sigma = np.hypot(scale, error)
        cost = np.square(offsets(block[AST], center) / sigma) + 2 * np.log(sigma)
        repeated.loc[indices, "astrometric_cost"] = np.where(
            np.isfinite(cost).all(axis=1), np.sum(cost, axis=1), np.inf
        )
    ranking = repeated.sort_values(
        [SID, "reference_probability", "astrometric_cost", KEY],
        ascending=[True, False, True, True],
    )
    single = members.loc[~members[SID].duplicated(False)]
    while True:
        best = ranking[ranking[KEY].isin(active)].drop_duplicates(SID)
        keep = single.index[single[KEY].isin(active)].union(best.index)
        result = members.loc[keep].sort_values([KEY, SID]).reset_index(drop=True)
        counts = (
            result.loc[cmd_mask(result)]
            .groupby(KEY)
            .size()
            .reindex(sorted(active), fill_value=0)
        )
        failed = counts[counts < min_cmd]
        if failed.empty:
            break
        loser = failed.idxmin()
        active.remove(loser)
        decisions[loser] = ("insufficient_CMD_members", "")
    if not result[SID].is_unique or set(result[KEY]) != active:
        raise RuntimeError("Invalid final catalog membership")
    summary = pd.DataFrame(
        [(n, *decisions.get(n, ("retained", n))) for n in sorted(groups)],
        columns=[KEY, "decision", "representative"],
    )
    pair_table = pd.DataFrame(
        evidence,
        columns=[
            "first",
            "second",
            "shared",
            "field_fraction",
            "core_fraction",
            "core_separation",
            "repeated_detection",
        ],
    )
    return result, summary, pair_table
