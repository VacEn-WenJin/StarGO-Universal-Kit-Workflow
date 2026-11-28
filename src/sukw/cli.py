"""Command-line entry points for a field, a multi-field catalog, and CMD measurements."""

from pathlib import Path
from argparse import ArgumentParser
import os, tempfile, json
import numpy as np
import pandas as pd
from .catalog import reconcile
from .acquisition import GAIA_TAP, fetch_pair, prepare_field, field_volume
from .field import train, select
from .isochrone import IsochroneGrid, KG
from .reddening import measure


def read(path):
    path = Path(path)
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.table import Table

        return Table.read(path).to_pandas()
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"source_id": "int64"}, low_memory=False)


def write(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        frame.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fit_members(stars, ages, grid_path):
    if not stars.source_id.is_unique:
        raise ValueError("Run reconcile before measuring a catalog")
    if ages.cluster_name.duplicated().any():
        raise ValueError("Duplicate reference age")
    ages = ages.set_index("cluster_name").reference_age_yr
    grid = IsochroneGrid(read(grid_path))
    result = []
    for name, g in stars.groupby("cluster_name"):
        row = dict(
            cluster_name=name, n_members=len(g), **grid.fit(g, float(ages.loc[name]))
        )
        if {
            "ra",
            "dec",
            "ebpminrp_gspphot",
            "ebpminrp_gspphot_lower",
            "ebpminrp_gspphot_upper",
        }.issubset(g):
            row.update(measure(g))
        if "ag_gspphot" in g:
            measured = g.ag_gspphot.dropna()
            measured = measured[np.isfinite(measured)]
            row["n_Av_G"] = len(measured)
            row["Av_G"] = float(measured.median() / KG) if len(measured) else np.nan
        a0_col = next((k for k in ("azero_gspphot", "A0_gspphot") if k in g), None)
        if a0_col is not None:
            measured = g[a0_col].dropna()
            measured = measured[np.isfinite(measured)]
            row["n_A0"] = len(measured)
            row["A0_median"] = (
                float(measured.median()) if len(measured) >= 3 else np.nan
            )
        result.append(row)
    return pd.DataFrame(result)


def select_job(row, base):
    def path(key):
        return base / row[key]

    real, mock = read(path("real")), read(path("mock"))
    if not row.get("prepared", False):
        real, mock = prepare_field(
            real, mock, row["pmra"], row["pmdec"], row.get("pm_radius")
        )
    if row.get("map"):
        with np.load(path("map")) as d:
            model = dict(d)
        if "log_u" not in model:
            model["log_u"] = np.load(path("log_u"))
    else:
        model = train(real, mock, **row.get("training", {}))
    hunt = read(path("hunt")).source_id
    ext = read(path("anchors")).source_id if row.get("anchors") else []
    track = read(path("cmd_track")) if row.get("cmd_track") else None
    g, info = select(real, mock, model, hunt, ext, track)
    g = g.copy()
    g["cluster_name"] = row["name"]
    return g, model, info


def main(argv=None):
    parser = ArgumentParser(prog="sukw")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch", help="Retrieve Gaia DR3 and GeDR3mock fields")
    for key in ("ra", "dec"):
        a.add_argument("--" + key, type=float, required=True)
    extent = a.add_mutually_exclusive_group(required=True)
    extent.add_argument("--radius", type=float, help="Angular search radius in degrees")
    extent.add_argument(
        "--radius-pc", type=float, help="Radius of a sphere or sightline cylinder in pc"
    )
    a.add_argument(
        "--distance-pc",
        type=float,
        help="Heliocentric distance to the physical field center",
    )
    a.add_argument(
        "--half-length-pc",
        type=float,
        help="Use a sightline cylinder with this half-length",
    )
    a.add_argument(
        "--gaia-tap",
        default=GAIA_TAP,
        help="Gaia TAP endpoint providing the gaiadr3 schema",
    )
    a.add_argument(
        "--sync", action="store_true", help="Run a short TAP query synchronously"
    )
    a.add_argument("--mock-file", help="Use a saved GeDR3mock FITS or CSV field")
    a.add_argument("--out", required=True)
    a = sub.add_parser(
        "field", help="Train/replay one field and extract candidate members"
    )
    a.add_argument("config")
    a.add_argument("--out", required=True)
    a = sub.add_parser(
        "reconcile", help="Build a unique-source catalog from candidate lists"
    )
    a.add_argument("--members", required=True)
    a.add_argument("--references", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("fit", help="Fit ages and extinction for an exclusive catalog")
    for key in ("members", "ages", "grid", "out"):
        a.add_argument("--" + key, required=True)
    a = sub.add_parser(
        "run",
        help="Run field extraction, cross-field reconciliation, and cluster measurements",
    )
    a.add_argument("manifest")
    a.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.cmd == "fetch":
        geometry = None
        radius = args.radius
        if args.radius_pc is not None:
            if args.distance_pc is None:
                parser.error("--radius-pc requires --distance-pc")
            radius, geometry = field_volume(
                args.ra, args.dec, args.distance_pc, args.radius_pc, args.half_length_pc
            )
        elif args.distance_pc is not None or args.half_length_pc is not None:
            parser.error("Use --radius-pc for a physical sphere or cylinder")
        return fetch_pair(
            args.ra,
            args.dec,
            radius,
            out,
            args.gaia_tap,
            args.sync,
            geometry,
            args.mock_file,
        )
    if args.cmd == "field":
        path = Path(args.config)
        g, model, info = select_job(json.loads(path.read_text()), path.parent)
        write(g, out / "candidates.csv")
        np.savez_compressed(out / "map.npz", **model)
        np.savez_compressed(
            out / "selection.npz", region=info["region"], cells=info["rb"]
        )
        (out / "selection.json").write_text(
            json.dumps(
                {
                    "anchor": info["anchor"],
                    "n": len(g),
                    "mock_fraction": (
                        float(info["contamination"])
                        if np.isfinite(info["contamination"])
                        else None
                    ),
                }
            )
        )
        return
    if args.cmd == "fit":
        return write(fit_members(read(args.members), read(args.ages), args.grid), out)
    if args.cmd == "reconcile":
        m, h = read(args.members), read(args.references)
    else:
        path = Path(args.manifest)
        base = path.parent
        spec = json.loads(path.read_text())
        all_fields = [select_job(row, base)[0] for row in spec["fields"]]
        all_fields.extend(
            read(base / name) for name in spec.get("published_members", [])
        )
        m = pd.concat(all_fields, ignore_index=True)
        h = read(base / spec["references"])
    members, decisions, pairs = reconcile(m, h)
    measurements = None
    if args.cmd == "run":
        measurements = fit_members(
            members, read(base / spec["ages"]), base / spec["grid"]
        )
    write(decisions, out / "decisions.csv")
    write(pairs, out / "overlap_audit.csv")
    write(members, out / "members.csv")
    if measurements is not None:
        write(measurements, out / "clusters.csv")


if __name__ == "__main__":
    main()
