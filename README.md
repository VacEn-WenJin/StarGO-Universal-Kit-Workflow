# StarGO Universal Kit Workflow (SUKW)

SUKW selects Gaia cluster members on a PyTorch self-organizing map, reconciles candidate lists from overlapping fields, and fits cluster ages and visual extinction in the Gaia color–magnitude diagram. Local GSP-Phot color excesses provide the spatial differential reddening measurement.

## Installation and example

The offline example runs on Python 3.10 or later. From a terminal:

```shell
git clone --branch v1.0.0 https://github.com/VacEn-WenJin/StarGO-Universal-Kit-Workflow.git
cd StarGO-Universal-Kit-Workflow
python -m pip install .
python examples/make_example.py demo-data
sukw run demo-data/manifest.json --out demo-output
```

The example generates synthetic Gaia-like stars, a stored self-organizing map and synthetic stellar tracks. Its outputs include one row per selected star in `demo-output/members.csv` and the cluster age, visual extinction and differential reddening in `demo-output/clusters.csv`.

To train a new map, query a TAP archive or read Parquet catalogs, install the optional dependencies from the repository root:

```shell
python -m pip install ".[training,archive,parquet]"
```

For a scientific analysis, supply observed Gaia stars, a matched GeDR3mock field and a PARSEC grid in the Gaia passbands. To run the included tests, use `python -m unittest discover -s tests -v`. The archive tests use a simulated TAP response.

## Inputs and stages

1. Retrieve matched ICRS sky cones with `sukw fetch --ra <deg> --dec <deg> --radius <deg> --out field-data`, or supply existing paired field catalogs. The fetch command saves the ADQL and two FITS files. It queries the ESA Gaia Archive by default. A Gaia partner data center with the same DR3 schema can be selected explicitly, for example with `--gaia-tap https://gaia.ari.uni-heidelberg.de/tap`. Use `--sync` for short interactive queries. An archived GeDR3mock FITS or CSV can be supplied with `--mock-file`. The same sky and physical cuts are applied to that file. Empty observed or simulated fields are reported explicitly. For a sphere, replace `--radius` with `--distance-pc D --radius-pc R`. Add `--half-length-pc L` to select the original line-of-sight cylinder. A bounding sky query precedes the three-dimensional cut on inverse-parallax positions, and the physical geometry is saved with the queries. Field size and target proper motion are scientific inputs. For the paper, use the archived field geometry and prepared inputs for exact field reproduction.
2. Describe each field using JSON as in `demo-data/field.json`. For unprepared inputs use `"prepared": false` and set `pmra` and `pmdec` in mas/yr. An optional `pm_radius` fixes the common selection radius. Positive parallaxes with signal-to-noise above ten are required. Available flux, astrometric and photometric quality fields control the remaining cuts. Missing flux-error columns leave those cuts untested. An optional `anchors` table supplies external catalog Gaia IDs. The `hunt` table supplies target-specific Hunt IDs. Paths in JSON are relative to the configuration file.
3. Use `sukw field field.json --out field-output` to inspect an individual selection. Omit `map` to train using real stars and a common real/mock percentile normalization. The optional `training` object sets `size`, `epochs`, `batch`, `seed` and `device`. A map may instead contain stored `weights`, `scaler_scale`, `scaler_min` and `log_u` arrays. A separate `log_u` NPY file is also accepted. When a reddened reference track with `G_BPmag`, `G_RPmag` and `Gmag` is available, set `cmd_track` to apply the CMD rejection used for the paper. Candidate stars, the reference region and the training context are saved.
4. Use `sukw run manifest.json --out catalog` for the full sequence. The manifest lists field configurations, any additional published member tables, the references, age table and model grid. Each extra list carries `cluster_name` and `source_id`. For existing candidate lists the same reconciliation runs with `sukw reconcile --members candidates.csv --references references.csv --out catalog`. Reference rows require `cluster_name,source_id,ra,dec,parallax,pmra,pmdec,prob`. Gaia IDs must be stored as exact integers. Only candidate lists with at least 20 CMD-usable stars enter the final release.
5. `sukw fit --members catalog/members.csv --ages ages.csv --grid parsec.parquet --out measurements.csv` remeasures an exclusive catalog. Reference ages are in years. The grid requires `Zini,logAge,Mini,Gmag,G_BPmag,G_RPmag`. The CMD fit uses individual positive parallaxes and Gaia apparent magnitudes. The package returns an age, metallicity, visual extinction, fit deviation and usable star count. When supplied, member GSP-Phot extinctions also give the median visual extinction converted from A_G and the median monochromatic A0, with their contributing star counts. If GSP-Phot BP−RP color excesses and their lower/upper limits are available, it also returns the interquartile width of the local means on the equivalent visual-extinction scale.

## Cross-field assignment

The public entry points use the same cross-field resolver as the revised catalog. A repeated detection requires a majority overlap of the smaller candidate list and of the smaller external reference core, together with consistent five-dimensional centers and at least five stars in each reference core. Reference cores comprise stars with published probability at least 0.5. The center separation is the quadrature sum of coordinate differences divided by the pooled robust dispersions of the two cores. The adopted limit is two. The larger reference core supplies the representative. Remaining conflicts are assigned among the fields that actually selected the star using reference membership probability followed by consistency in angular position, parallax and proper motion. Ties are deterministic. The CMD threshold is reapplied after assignment and relinquished stars can return to other eligible lists. The released source ID is unique. Decisions about repeat detections are catalog conventions in structured star-forming regions.

## Scientific references

The membership procedure builds on Yuan et al. (2018) and the cluster analyses of Pang et al. (2021, 2022, 2024). The spatial stellar positions and motions have Gaia conventions. The mock population follows Rybizki et al. (2020). The fit uses the PARSEC models of Bressan et al. (2012) and Marigo et al. (2017). The Gaia extinction coefficients follow Wang & Chen (2019) for G and the BP/RP coefficients used by Tadross & Elhosseiny (2022). The observed per-star color excesses are the Gaia DR3 GSP-Phot estimates of Andrae et al. (2023). Users supply these external models and observations under their respective distribution terms.

The research group will specify a software license separately.
