"""Gate C: FACTS2 compliance checks that can run without Docker or FEB.

Each check cites the FACTS2 rule it enforces:
  input data  - fact-sealevel.github.io docs/module_contributor_docs/module_input_data_guidelines.md
  outputs     - fact-sealevel/facts-total v0.2.1 src/facts_total/core.py
  repo layout - fact-sealevel/module-template
"""

import ast
import re
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from conftest import ROOT

SRC = ROOT / "src/cvae2_landice"
NOT_PORTABLE = (".pt", ".pth", ".pkl", ".pickle", ".joblib", ".rds", ".RData", ".rda")


def test_runtime_never_unpickles():
    """Guideline 1: the module must read portable formats, never pickles.

    Checked on the code itself (AST), not on prose. Salma's vendored files keep her torch.load loader
    byte for byte; it is reachable only through project.run(pickle=True), which the CLI never passes.
    """
    for py in SRC.rglob("*.py"):
        if py.parent.name == "vendor":
            continue
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not {"pickle", "joblib", "dill", "cloudpickle"} & set(names), f"{py}: imports a pickler"
            if isinstance(node, ast.Attribute) and node.attr == "load" and getattr(node.value, "id", "") == "torch":
                raise AssertionError(f"{py}: calls torch.load")
    cli = ast.parse((SRC / "cli.py").read_text())
    for node in ast.walk(cli):
        if isinstance(node, ast.keyword) and node.arg == "pickle":
            raise AssertionError("cli.py passes pickle=...; the FACTS path must use the portable files")


def test_model_dir_is_portable(models):
    """Guideline 1: no pickle-based files in the module's input data."""
    bad = [p for p in Path(models).rglob("*") if p.suffix in NOT_PORTABLE]
    assert not bad, bad


def test_archive_layout(models):
    """Guidelines 2, 3, 6: the data directory holds only the module's own files, no junk, no shared data."""
    root = Path(models).parent
    names = {p.name for p in root.rglob("*")}
    assert not names & {".DS_Store", "__MACOSX"}
    assert not any(n.startswith("._") for n in names)
    assert not names & {"FPRINT", "location.lst", "fingerprint_region_map.csv", "climate.nc"}


def test_output_passes_facts_total(tmp_path, salma, models):
    """facts-total 0.2.1: sea_level_change(samples, years, locations), lat/lon present, uniform years."""
    from click.testing import CliRunner

    from cvae2_landice.cli import main

    loc = tmp_path / "location.lst"
    loc.write_text("New_York\t12\t40.70\t-74.01\n")
    fp = Path.home() / "facts-workspace/data/shared_input_data/FPRINT/fprint_gis.nc"
    out = tmp_path / "gis.nc"
    lout = tmp_path / "gis_l.nc"
    args = [
        "gis",
        f"--climate-data-file={salma}/facts2_fair_inputs/ssp585/climate.nc",
        "--pipeline-id=t",
        "--scenario=ssp585",
        f"--location-file={loc}",
        f"--model-dir={models}",
        f"--fprint-gis-file={fp}",
        f"--output-gslr-file={out}",
    ] + ([f"--output-lslr-file={lout}"] if fp.exists() else [])
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0, r.output
    for f in [out] + ([lout] if fp.exists() else []):
        d = xr.open_dataset(f)
        assert set(d.sea_level_change.dims) == {"samples", "years", "locations"}
        assert "lat" in d and "lon" in d
        assert len(set(np.diff(d.years.values))) == 1
        assert d.attrs["region"] == "GIS.ALL" and d.attrs["baseyear"] == 2015
        assert d.sea_level_change.attrs["units"] == "mm"


def test_refuses_fair_v1(tmp_path):
    """A FaIR v1 climate file must stop the module rather than drop it to T1 only."""
    from cvae2_landice.facts_io import check_climate

    ds = xr.Dataset(
        {"surface_temperature": (("years", "samples"), np.zeros((3, 2)))},
        coords={"years": [2015, 2016, 2017], "samples": [0, 1]},
    )
    p = tmp_path / "v1.nc"
    ds.to_netcdf(p, group="ssp585")
    try:
        check_climate(str(p), "ssp585")
    except SystemExit as e:
        assert "deep_ocean_temperature" in str(e)
    else:
        raise AssertionError("FaIR v1 file was accepted")


def test_registry_entries():
    """FEB 0.7.0 conventions: climate from fair2's climate.nc, totals pass_to_total true, parts false."""
    for name in ["cvae2-ais", "cvae2-gis", "cvae2-glaciers"]:
        y = yaml.safe_load((ROOT / "registry" / name / f"{name.replace('-', '_')}_module.yaml").read_text())
        assert y["module_name"] == name and y["uses_climate_file"] is True
        assert re.fullmatch(r"ghcr\.io/john-connor-117/cvae2-landice:\d+\.\d+\.\d+", y["container_image"])
        clim = [i for i in y["arguments"]["inputs"] if i.get("climate_step_output")]
        assert [c["climate_step_output"] for c in clim] == ["output-climate-file"]
        for f in y["arguments"]["outputs"]["files"]:
            assert "pass_to_total" in f, f["name"]
            is_total = f["name"] in ("output-gslr-file", "output-lslr-file")
            assert f["pass_to_total"] is is_total, f["name"]


def test_repo_layout():
    """module-template: the files every FACTS2 module carries."""
    for f in [
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "Dockerfile",
        ".dockerignore",
        ".gitignore",
        "justfile",
        "README.md",
        "CHANGELOG.md",
        "LICENSE",
        ".github/workflows/container.yaml",
        ".github/workflows/pythonpackage.yaml",
    ]:
        assert (ROOT / f).exists(), f
    assert "linux/amd64,linux/arm64" in (ROOT / ".github/workflows/container.yaml").read_text()
    assert "data" in (ROOT / ".dockerignore").read_text().split()
    df = (ROOT / "Dockerfile").read_text()
    assert "USER 9876:9876" in df and 'ENTRYPOINT ["cvae2-landice"]' in df
