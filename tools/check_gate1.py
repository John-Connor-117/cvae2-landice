"""Gate 1: check a FACTS experiment run of fair2-climate -> cvae2-* -> facts-total.

    uv run python tools/check_gate1.py <experiment output dir> <scenario> [<Salma bundle dir>]

Checks: totals equal the sum of their modules sample by sample; the experiment's fair2 climate equals
Salma's for her scenarios; with baseyear 2015 the 2100 values reproduce her reference projections.
Prints the 2100 medians and 5-95% ranges in cm.
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr


def slc(p):
    return xr.open_dataset(p).sea_level_change


def q(x):
    lo, med, hi = np.percentile(x, [5, 50, 95])
    return f"{med:6.2f} [{lo:6.2f}, {hi:6.2f}]"


def main(out: str, scenario: str, salma: str | None = None) -> int:
    out = Path(out)
    ok = True
    parts = {
        "AIS": out / "cvae2-ais/output-gslr-ais.nc",
        "GIS": out / "cvae2-gis/output-gslr-gis.nc",
        "GLA": out / "cvae2-glaciers/output-gslr-glaciers.nc",
    }
    total = slc(out / "facts-total/all-modules_global_total.nc")
    s = sum(slc(p).values.astype(np.float64) for p in parts.values())
    d = float(np.abs(total.values - s).max())
    print(f"global total - sum of modules: {d:.2e} mm")
    ok &= d < 1e-2
    loc_total = slc(out / "facts-total/all-modules_local_total.nc")
    ls = sum(slc(str(p).replace("gslr", "lslr")).values.astype(np.float64) for p in parts.values())
    d = float(np.abs(loc_total.values - ls).max())
    print(f"local total - sum of modules:  {d:.2e} mm")
    ok &= d < 1e-2
    wep = sum(slc(out / f"cvae2-ais/output-gslr-{r}.nc").values.astype(np.float64) for r in ["wais", "eais", "pen"])
    d = float(np.abs(slc(parts["AIS"]).values - wep).max())
    print(f"AIS - (WAIS+EAIS+PEN):         {d:.2e} mm")
    ok &= d < 1e-2

    y = total.years.values
    i = int(np.flatnonzero(y == 2100)[0])
    print(f"\n{scenario} 2100, cm vs {xr.open_dataset(parts['AIS']).attrs['baseyear']}, median [5-95%]:")
    for k, p in parts.items():
        print(f"  {k:8s} {q(slc(p).values[:, i, 0] / 10)}")
    print(f"  {'LANDICE':8s} {q(total.values[:, i, 0] / 10)}")
    ny = loc_total.sel(locations=12) if 12 in loc_total.locations.values else None
    if ny is not None:
        print(f"  {'New York':8s} {q(ny.values[:, i] / 10)}")

    if salma:
        salma = Path(salma)
        ref_clim = salma / f"facts2_fair_inputs/{scenario}/climate.nc"
        if ref_clim.exists():
            a = xr.open_dataset(out / "fair2-climate/climate.nc", group=scenario)
            b = xr.open_dataset(ref_clim, group=scenario)
            dt = max(
                float(np.abs(a[v].values - b[v].values).max())
                for v in ["surface_temperature", "deep_ocean_temperature"]
            )
            print(f"\nfair2 climate vs Salma's: max {dt:.2e} degC")
            ok &= dt < 1e-5
            if xr.open_dataset(parts["AIS"]).attrs["baseyear"] == 2015:
                worst = 0.0
                for k, f in {"AIS": "AIS", "GIS": "GIS_ALL", "GLA": "GLA"}.items():
                    ref = slc(salma / f"projections/{scenario}_{f}_globalsl.nc").sel(years=y).values
                    worst = max(worst, float(np.abs(slc(parts[k]).values - ref).max()))
                ref = slc(salma / f"projections/{scenario}_LANDICE_globalsl.nc").sel(years=y).values
                worst = max(worst, float(np.abs(total.values - ref).max()))
                print(f"vs Salma's reference projections: max {worst:.2e} mm")
                ok &= worst < 1e-2
    print("\nGATE 1:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:4]))
