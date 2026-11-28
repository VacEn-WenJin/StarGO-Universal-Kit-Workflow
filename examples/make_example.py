"""Small synthetic offline example for exercising every catalog stage."""

from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(8)


def field(n, offset, mock=False):
    i = np.arange(n)
    core = i < (4 if mock else 64)
    x = np.where(core, 0.0, 16.0) + rng.normal(0, 0.12, n)
    bp = rng.uniform(0, 2, n)
    g = 12 + 3 * bp + rng.normal(0, 0.02, n)
    return pd.DataFrame(
        dict(
            source_id=i + offset,
            ra=50 + x * 0.1,
            dec=rng.normal(17, 0.2, n),
            X=x,
            Y=rng.normal(0, 0.1, n),
            Z=rng.normal(0, 0.1, n),
            pmra=rng.normal(1, 0.03, n),
            pmdec=rng.normal(2, 0.03, n),
            parallax=rng.normal(2, 0.015, n),
            parallax_error=0.03,
            phot_g_mean_mag=g,
            phot_bp_mean_mag=g + bp / 2,
            phot_rp_mean_mag=g - bp / 2,
            ebpminrp_gspphot=rng.uniform(0.04, 0.12, n),
            ebpminrp_gspphot_lower=0.02,
            ebpminrp_gspphot_upper=0.14,
        )
    )


real = field(100, 10**17)
mock = field(100, 2 * 10**17, True)
real["ag_gspphot"] = 0.789 * 0.24
real["azero_gspphot"] = 0.25
real.to_csv(out / "real.csv", index=False)
mock.to_csv(out / "mock.csv", index=False)
ref = real.iloc[:35].copy()
ref["cluster_name"] = "Example"
ref["prob"] = 1.0
ref.to_csv(out / "ref.csv", index=False)
weights = np.ones((5, 5, 5)) * 50
weights[0, 0] = [0, 0, 0, 1, 2]
weights[4, 4] = [16, 0, 0, 1, 2]
logu = np.arange(25, dtype=float).reshape(5, 5)
np.savez(
    out / "map.npz",
    weights=weights,
    scaler_min=np.zeros(5),
    scaler_scale=np.ones(5),
    log_u=logu,
)
grid = []
for age in [7.9, 8.0, 8.1]:
    color = np.linspace(0, 2, 120)
    mag = 3.15 + 3 * color + (age - 8) * 0.5
    grid.append(
        pd.DataFrame(
            dict(
                Mini=np.arange(len(color)),
                Zini=0.0152,
                logAge=age,
                G_BPmag=mag + color / 2,
                G_RPmag=mag - color / 2,
                Gmag=mag,
            )
        )
    )
pd.concat(grid).to_csv(out / "grid.csv", index=False)
pd.DataFrame([dict(cluster_name="Example", reference_age_yr=1.0e8)]).to_csv(
    out / "ages.csv", index=False
)
job = dict(
    name="Example",
    real="real.csv",
    mock="mock.csv",
    map="map.npz",
    prepared=True,
    hunt="ref.csv",
)
(out / "field.json").write_text(json.dumps(job, indent=2))
(out / "manifest.json").write_text(
    json.dumps(
        dict(fields=[job], references="ref.csv", ages="ages.csv", grid="grid.csv"),
        indent=2,
    )
)
