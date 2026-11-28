"""Acquire matching sky fields and apply the astrometric cuts used before SOM training."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"


def field_volume(ra, dec, distance_pc, radius_pc, half_length_pc=None):
    """Return the enclosing sky angle and the historical physical field geometry."""
    if (
        not np.isfinite([ra, dec, distance_pc, radius_pc]).all()
        or min(distance_pc, radius_pc) <= 0
    ):
        raise ValueError("The field distance and radius must be finite and positive")
    if half_length_pc is None:
        angle = (
            np.degrees(np.arcsin(radius_pc / distance_pc))
            if radius_pc < distance_pc
            else 180.0
        )
    else:
        if not np.isfinite(half_length_pc) or half_length_pc <= 0:
            raise ValueError("The cylinder half-length must be finite and positive")
        angle = (
            np.degrees(np.arctan2(radius_pc, distance_pc - half_length_pc))
            if half_length_pc < distance_pc
            else 180.0
        )
    return angle, (ra, dec, distance_pc, radius_pc, half_length_pc)


def volume_mask(ra, dec, parallax, geometry):
    from astropy.coordinates import angular_separation

    center_ra, center_dec, distance_pc, radius_pc, half_length_pc = geometry
    theta = angular_separation(
        np.radians(ra), np.radians(dec), np.radians(center_ra), np.radians(center_dec)
    )
    distance = np.divide(
        1000.0,
        parallax,
        out=np.full(len(parallax), np.nan),
        where=np.asarray(parallax) > 0,
    )
    transverse = distance * np.sin(theta)
    longitudinal = distance * np.cos(theta) - distance_pc
    if half_length_pc is None:
        return np.hypot(longitudinal, transverse) <= radius_pc
    return (np.abs(longitudinal) <= half_length_pc) & (transverse <= radius_pc)


def fetch_pair(
    ra,
    dec,
    radius,
    out,
    gaia_tap=GAIA_TAP,
    synchronous=False,
    geometry=None,
    mock_file=None,
):
    from pyvo.dal import TAPService

    if not (
        np.isfinite([ra, dec, radius]).all()
        and 0 <= ra < 360
        and -90 <= dec <= 90
        and 0 < radius <= 180
    ):
        raise ValueError("Invalid ICRS cone (degrees)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    common = "source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag"
    selections = [
        (
            "gaia",
            gaia_tap,
            "gaiadr3.gaia_source",
            common
            + ",l,b,pmra_error,pmdec_error,radial_velocity,radial_velocity_error,ruwe,ag_gspphot,azero_gspphot,ebpminrp_gspphot,ebpminrp_gspphot_lower,ebpminrp_gspphot_upper,astrometric_excess_noise,visibility_periods_used,phot_bp_rp_excess_factor,phot_g_mean_flux_over_error,phot_bp_mean_flux_over_error,phot_rp_mean_flux_over_error",
            "parallax_over_error>10",
        ),
        (
            "mock",
            "https://dc.zah.uni-heidelberg.de/tap",
            "gedr3mock.main",
            common + ",popid",
            "parallax_error>0 AND parallax/parallax_error>10 AND popid<>11",
        ),
    ]
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for name, url, table, cols, cut in selections:
            q = (
                f"SELECT {cols} FROM {table} WHERE parallax>0 AND {cut} AND "
                f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.10f},{dec:.10f},{radius:.10f}))"
            )
            if name == "mock" and mock_file is not None:
                from astropy.table import Table
                from astropy.coordinates import angular_separation

                table = Table.read(mock_file)
                sep = np.degrees(
                    angular_separation(
                        np.radians(table["ra"]),
                        np.radians(table["dec"]),
                        np.radians(ra),
                        np.radians(dec),
                    )
                )
                keep = (
                    (sep <= radius)
                    & (table["parallax_error"] > 0)
                    & (table["parallax"] > 10 * table["parallax_error"])
                )
                if "popid" in table.colnames:
                    keep &= table["popid"] != 11
                table = table[keep]
                q = (
                    "-- Equivalent sky query for local file "
                    + Path(mock_file).name
                    + "\n"
                    + q
                )
            else:
                service = TAPService(url)
                query = service.run_sync if synchronous else service.run_async
                result = query(q, maxrec=10000000)
                if str(result.status[0]).upper() != "OK":
                    raise RuntimeError(f"Incomplete TAP result: {result.status}")
                table = result.to_table()
            if geometry is not None:
                table = table[
                    volume_mask(table["ra"], table["dec"], table["parallax"], geometry)
                ]
            if len(table) == 0:
                advice = (
                    " Supply an archived comparison field with --mock-file if the service has no rows."
                    if name == "mock"
                    else ""
                )
                raise ValueError(
                    f"No {name} sources passed the field selection.{advice}"
                )
            table.write(stage / (name + ".fits"), overwrite=True)
            (stage / (name + ".adql")).write_text(q + "\n")
        import json

        field = dict(ra=ra, dec=dec, angular_radius_deg=radius)
        if geometry is not None:
            names = ("ra", "dec", "distance_pc", "radius_pc", "half_length_pc")
            field.update(dict(zip(names, geometry)))
        (stage / "geometry.json").write_text(json.dumps(field, indent=2))
        for artifact in stage.iterdir():
            artifact.replace(out / artifact.name)


def quality(frame, mock=False):
    p = frame.parallax.to_numpy(float)
    e = frame.parallax_error.to_numpy(float)
    good = (
        (e > 0)
        & (p > 10 * e)
        & np.isfinite(frame[["ra", "dec", "pmra", "pmdec"]]).all(axis=1)
    )
    if mock and "popid" in frame:
        good &= frame.popid.ne(11)
    for band in ["g", "bp", "rp"]:
        prefix = f"phot_{band}_mean_flux"
        if prefix + "_over_error" in frame:
            good &= frame[prefix + "_over_error"] > 10
        elif prefix in frame and prefix + "_error" in frame:
            good &= (frame[prefix + "_error"] > 0) & (
                frame[prefix] > 10 * frame[prefix + "_error"]
            )
    if not mock:
        if "astrometric_excess_noise" in frame:
            good &= frame.astrometric_excess_noise.lt(1)
        if "visibility_periods_used" in frame:
            good &= frame.visibility_periods_used.gt(5)
        if "phot_bp_rp_excess_factor" in frame:
            color2 = (frame.phot_bp_mean_mag - frame.phot_rp_mean_mag) ** 2
            good &= (frame.phot_bp_rp_excess_factor > 1 + 0.015 * color2) & (
                frame.phot_bp_rp_excess_factor < 1.3 + 0.06 * color2
            )
    return frame.loc[good].reset_index(drop=True)


def prepare_field(real, mock, pmra, pmdec, radius=None):
    real = quality(real)
    mock = quality(mock, mock=True)
    if not len(real):
        raise ValueError("No usable Gaia observations")

    def sep(frame):
        return np.hypot(frame.pmra - pmra, frame.pmdec - pmdec)

    if radius is None:
        radius = float(np.sort(sep(real))[min(9499, len(real) - 1)])
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid proper-motion radius")
    real = real.loc[sep(real) <= radius].reset_index(drop=True)
    mock = mock.loc[sep(mock) <= radius].reset_index(drop=True)
    if min(len(mock), len(real)) < 1:
        raise ValueError("Empty observed or comparison field")
    return real, mock
