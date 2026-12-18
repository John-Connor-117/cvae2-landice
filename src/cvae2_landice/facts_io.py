"""FACTS-side I/O: the climate check, years and baseyear, fingerprints, and the netCDF layout.

Location file, fingerprint and writer functions are carried over from cvae-landice 0.1.0, which
matched emulandice v0.2.0 exactly and passes facts-total 0.2.1 (sea_level_change with dims
samples/years/locations, lat/lon present, uniform years).
"""

import time

import netCDF4
import numpy as np
import xarray as xr
from scipy import interpolate


def check_climate(path: str, scenario: str) -> None:
    """Refuse anything but a fair2-climate climate.nc carrying both deep-ocean layers.

    Salma's read_fair() silently falls back to T1 only when T2/T3 are missing (e.g. FaIR v1
    fair-temperature output); a FACTS run must never take that path unnoticed.
    """
    with netCDF4.Dataset(path) as nc:
        groups = list(nc.groups)
        grp = nc.groups[scenario] if scenario in groups else (nc.groups[groups[0]] if groups else nc)
        if (
            "deep_ocean_temperature" not in grp.variables
            or grp.dimensions.get("layers") is None
            or len(grp.dimensions["layers"]) < 2
        ):
            raise SystemExit(
                f"{path}: needs fair2-climate's climate.nc with surface_temperature and "
                "deep_ocean_temperature (2 layers); fair-temperature (FaIR v1) is not supported"
            )
        if groups and scenario not in groups:
            raise SystemExit(f"{path}: scenario {scenario!r} not in climate file groups {groups}")


def target_years(pyear_start: int, pyear_end: int, pyear_step: int, model_years: np.ndarray) -> np.ndarray:
    years = np.arange(pyear_start, pyear_end + 1, pyear_step)
    missing = sorted(set(years) - set(model_years.tolist()))
    if missing:
        raise SystemExit(
            f"years {missing} are outside the emulator's {model_years[0]}-{model_years[-1]}; "
            f"set pyear_start >= {model_years[0]} and pyear_end <= {model_years[-1]}"
        )
    return years


def to_facts(x_cm: np.ndarray, model_years: np.ndarray, years: np.ndarray, baseyear: int) -> np.ndarray:
    """(samples, model years) cm vs 2015 -> (samples, years) mm vs baseyear."""
    if baseyear not in model_years:
        raise SystemExit(
            f"baseyear {baseyear} is outside the emulator's {model_years[0]}-{model_years[-1]}; "
            "the CVAE is trained relative to 2015 and nothing before it is invented"
        )
    idx = {int(y): i for i, y in enumerate(model_years)}
    mm = x_cm * 10.0
    return mm[:, [idx[int(y)] for y in years]] - mm[:, [idx[baseyear]]]


def read_locations(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FACTS location file: tab-separated name, id, lat, lon; lines starting with # are skipped."""
    ids, lats, lons = [], [], []
    with open(path) as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        _, i, la, lo = line.split("\t")
        ids.append(int(i))
        lats.append(float(la))
        lons.append(float(lo))
    return np.array(ids), np.array(lats), np.array(lons)


def fingerprint(path: str, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """emulandice AssignFP: bilinear interpolation of the fingerprint grid, times 1000."""
    with netCDF4.Dataset(path) as nc:
        fp, fp_lats, fp_lons = (np.asarray(nc.variables[v][:]) for v in ("fp", "lat", "lon"))
    order = np.argsort(fp_lats)
    spline = interpolate.RectBivariateSpline(fp_lats[order], fp_lons, fp[order, :], kx=1, ky=1)
    return spline.ev(lats, np.mod(lons, 360)) * 1000


def glacier_fingerprint_map(path: str) -> dict[int, str]:
    """fingerprint_region_map.csv (CR line endings): RGI region number -> fingerprint id, e.g. 5 -> 'gis'."""
    with open(path, newline="") as f:
        rows = f.read().replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")
    header = rows[0].split(",")
    out = {}
    for row in rows[1:]:
        rec = dict(zip(header, row.split(",")))
        out[int(rec["IceID"])] = rec["FPID"]
    return out


def write_global(
    path: str,
    samples_mm: np.ndarray,
    years: np.ndarray,
    baseyear: int,
    scenario: str,
    pipeline_id: str,
    description: str,
    region: str,
) -> None:
    write(
        path,
        samples_mm[:, :, None],
        years,
        np.array([-1]),
        np.array([np.inf]),
        np.array([np.inf]),
        baseyear,
        scenario,
        f"FACTS: {pipeline_id}",
        description,
        region,
    )


def write(
    path: str,
    data: np.ndarray,
    years: np.ndarray,
    ids: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    baseyear: int,
    scenario: str,
    source: str,
    description: str,
    region: str,
) -> None:
    ds = xr.Dataset(
        {
            "sea_level_change": (("samples", "years", "locations"), data.astype(np.float32), {"units": "mm"}),
            "lat": (("locations",), lats.astype(np.float32)),
            "lon": (("locations",), lons.astype(np.float32)),
        },
        coords={"years": years, "locations": ids, "samples": np.arange(data.shape[0])},
        attrs={
            "description": description,
            "history": "Created " + time.ctime(),
            "source": source,
            "baseyear": baseyear,
            "scenario": scenario,
            "region": region,
            "emulator": "three-layer CVAE (Barkaoui et al.), trained on PROTECT, IMBIE/GlaMBIE-calibrated",
        },
    )
    ds.to_netcdf(path, encoding={"sea_level_change": {"zlib": True, "complevel": 4, "_FillValue": np.nan}})
