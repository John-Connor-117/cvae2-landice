"""Gate 0a: the module reproduces Salma's bundled reference projections, and the portable model files
give byte-identical results to her original pickles."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import ROOT, SCENARIOS

from cvae2_landice import project

VENDOR = ROOT / "src/cvae2_landice/vendor"
TOL_MM = 1e-3  # float32 rounding across platforms is ~2e-4 mm on values up to ~500 mm


def test_vendor_files_unchanged():
    for line in (VENDOR / "CHECKSUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, f"{name} differs from Salma's"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_reference_projections(salma, models, scenario):
    regions, years, _ = project.run(str(salma / f"facts2_fair_inputs/{scenario}/climate.nc"), scenario, str(models))
    allx = {**regions, **project.totals(regions)}
    refs = sorted((salma / "projections").glob(f"{scenario}_*_globalsl.nc"))
    assert len(refs) == 26
    for ref in refs:
        name = ref.name[len(scenario) + 1 : -len("_globalsl.nc")]
        d = xr.open_dataset(ref)
        assert np.array_equal(d.years.values, years)
        ours = (allx[name] * 10.0).astype(np.float32)
        assert np.abs(ours - d.sea_level_change.values[..., 0]).max() <= TOL_MM, name


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_portable_equals_pickle(salma, models, scenario):
    if not any((salma / "models").glob("*/*.pt")):
        pytest.skip("original .pt checkpoints not present")
    clim = str(salma / f"facts2_fair_inputs/{scenario}/climate.nc")
    a, _, _ = project.run(clim, scenario, str(models))
    b, _, _ = project.run(clim, scenario, str(salma / "models"), pickle=True)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_converted_models_complete(models):
    pairs = sorted(Path(models).glob("*/*.safetensors"))
    assert len(pairs) == 58
    assert all(p.with_suffix(".json").exists() for p in pairs)
