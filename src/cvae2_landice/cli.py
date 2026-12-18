"""cvae2-landice: FACTS2 module running Salma Barkaoui's three-layer CVAE land-ice emulator.

Each command reads fair2-climate's climate.nc (T1 surface, T2/T3 deep-ocean layers), replays her
full projection sequence so the random draws are hers, keeps its own ice source, references it to
--baseyear and writes FACTS global and local files.
"""

import os

import click
import numpy as np

from . import facts_io as io
from . import project

common = [
    click.option("--climate-data-file", required=True, help="fair2-climate climate.nc (T1 + two deep-ocean layers)."),
    click.option("--pipeline-id", required=True, help="Unique identifier for this instance of the module."),
    click.option("--scenario", required=True, help="SSP scenario; must be a group in the climate file."),
    click.option("--baseyear", type=int, default=2015, help="Year projections are referenced to (>= 2015)."),
    click.option("--pyear-start", type=int, default=2020, help="First projection year."),
    click.option("--pyear-end", type=int, default=2100, help="Last projection year (<= 2100)."),
    click.option("--pyear-step", type=int, default=10, help="Step between projection years."),
    click.option("--location-file", required=True, help="Tab-separated name, id, lat, lon."),
    click.option("--model-dir", required=True, help="Directory holding <ICE>/cvae3_<region>_2100_<variant>.*"),
    click.option(
        "--variant",
        type=click.Choice(["", "3layer_cal", "t1only_cal"]),
        default="",
        help="Empty = Salma's defaults (AIS, GIS 3layer_cal; GLA t1only_cal).",
    ),
    click.option("--seed", type=int, default=1234, help="Salma's --seed; shared by all three commands."),
    click.option("--no-cap", is_flag=True, help="Do not cap glacier regions at their volume (her --no-cap)."),
    click.option("--chunksize", type=int, default=50, help="Accepted for FACTS compatibility; unused."),
]


def with_common(f):
    for opt in reversed(common):
        f = opt(f)
    return f


def run(
    ice,
    climate_data_file,
    pipeline_id,
    scenario,
    baseyear,
    pyear_start,
    pyear_end,
    pyear_step,
    model_dir,
    variant,
    seed,
    no_cap,
):
    io.check_climate(climate_data_file, scenario)
    regions, model_years, inputs = project.run(climate_data_file, scenario, model_dir, seed, variant, not no_cap)
    years = io.target_years(pyear_start, pyear_end, pyear_step, model_years)
    mm = {k: io.to_facts(v, model_years, years, baseyear) for k, v in {**regions, **project.totals(regions)}.items()}
    for name in project.S.ICE[ice]["regions"]:
        tag = project.S.ICE[ice]["tag"](name)
        click.echo(f"{tag:8s} {inputs[tag][0]:9s} ({inputs[tag][1]})")
    return mm, years


def mkdirs(*paths):
    for p in paths:
        if p:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)


def localize(location_file, parts):
    """parts: list of (samples x years mm, fingerprint file). Returns ids, lats, lons, (samples, years, locations)."""
    ids, lats, lons = io.read_locations(location_file)
    return ids, lats, lons, sum(np.multiply.outer(mm, io.fingerprint(fp, lats, lons)) for mm, fp in parts)


@click.group(
    context_settings={
        "help_option_names": ["-h", "--help"],
        "show_default": True,
        "auto_envvar_prefix": "CVAE2_LANDICE",
    }
)
def main():
    """Project land-ice sea-level change with the three-layer CVAE emulator (FACTS2 module)."""


@main.command()
@with_common
@click.option("--fprint-wais-file", required=True)
@click.option("--fprint-eais-file", required=True)
@click.option("--output-gslr-file", required=True, help="AIS total (WAIS + EAIS + PEN), global.")
@click.option("--output-lslr-file", default=None, help="AIS total, local.")
@click.option("--output-gslr-wais-file", default=None)
@click.option("--output-gslr-eais-file", default=None)
@click.option("--output-gslr-pen-file", default=None)
def ais(
    climate_data_file,
    pipeline_id,
    scenario,
    baseyear,
    pyear_start,
    pyear_end,
    pyear_step,
    location_file,
    model_dir,
    variant,
    seed,
    no_cap,
    chunksize,
    fprint_wais_file,
    fprint_eais_file,
    output_gslr_file,
    output_lslr_file,
    output_gslr_wais_file,
    output_gslr_eais_file,
    output_gslr_pen_file,
):
    """Antarctic Ice Sheet: WAIS + EAIS + Peninsula."""
    mm, years = run(
        "AIS",
        climate_data_file,
        pipeline_id,
        scenario,
        baseyear,
        pyear_start,
        pyear_end,
        pyear_step,
        model_dir,
        variant,
        seed,
        no_cap,
    )
    mkdirs(output_gslr_file, output_lslr_file, output_gslr_wais_file, output_gslr_eais_file, output_gslr_pen_file)
    desc = "Global SLR contribution from Antarctica, three-layer CVAE"
    io.write_global(output_gslr_file, mm["AIS"], years, baseyear, scenario, pipeline_id, desc, "AIS.ALL")
    for path, name in [(output_gslr_wais_file, "WAIS"), (output_gslr_eais_file, "EAIS"), (output_gslr_pen_file, "PEN")]:
        if path:
            io.write_global(path, mm[name], years, baseyear, scenario, pipeline_id, f"{desc} ({name})", f"AIS.{name}")
    if output_lslr_file:
        # the Peninsula has no fingerprint of its own and is localized with WAIS, as in emulandice
        ids, lats, lons, loc = localize(
            location_file, [(mm["WAIS"] + mm["PEN"], fprint_wais_file), (mm["EAIS"], fprint_eais_file)]
        )
        io.write(
            output_lslr_file,
            loc,
            years,
            ids,
            lats,
            lons,
            baseyear,
            scenario,
            "FACTS: cvae2-landice",
            "Local SLR contribution from Antarctica, three-layer CVAE",
            "AIS.ALL",
        )


@main.command()
@with_common
@click.option("--fprint-gis-file", required=True)
@click.option("--output-gslr-file", required=True, help="Greenland (GIS ALL), global.")
@click.option("--output-lslr-file", default=None, help="Greenland, local.")
@click.option(
    "--output-basin-dir",
    default=None,
    help="Also run Salma's 6 basin models (no, ne, se, sw, cw, nw) and write them here; they are part "
    "of ALL and never summed with it.",
)
def gis(
    climate_data_file,
    pipeline_id,
    scenario,
    baseyear,
    pyear_start,
    pyear_end,
    pyear_step,
    location_file,
    model_dir,
    variant,
    seed,
    no_cap,
    chunksize,
    fprint_gis_file,
    output_gslr_file,
    output_lslr_file,
    output_basin_dir,
):
    """Greenland Ice Sheet (whole ice sheet; basins optional)."""
    mm, years = run(
        "GIS",
        climate_data_file,
        pipeline_id,
        scenario,
        baseyear,
        pyear_start,
        pyear_end,
        pyear_step,
        model_dir,
        variant,
        seed,
        no_cap,
    )
    mkdirs(output_gslr_file, output_lslr_file)
    io.write_global(
        output_gslr_file,
        mm["GIS_ALL"],
        years,
        baseyear,
        scenario,
        pipeline_id,
        "Global SLR contribution from Greenland, three-layer CVAE",
        "GIS.ALL",
    )
    if output_lslr_file:
        ids, lats, lons, loc = localize(location_file, [(mm["GIS_ALL"], fprint_gis_file)])
        io.write(
            output_lslr_file,
            loc,
            years,
            ids,
            lats,
            lons,
            baseyear,
            scenario,
            "FACTS: cvae2-landice",
            "Local SLR contribution from Greenland, three-layer CVAE",
            "GIS.ALL",
        )
    if output_basin_dir:
        # her --ice GIS --regions ALL,no,ne,se,sw,cw,nw: its own seeded sequence, as she runs it
        basins = ["no", "ne", "se", "sw", "cw", "nw"]
        x, my, _ = project.run(
            climate_data_file, scenario, model_dir, seed, variant, not no_cap, ice="GIS", regions=["ALL", *basins]
        )
        os.makedirs(output_basin_dir, exist_ok=True)
        for b in basins:
            io.write_global(
                os.path.join(output_basin_dir, f"gis_{b}_globalsl.nc"),
                io.to_facts(x[f"GIS_{b}"], my, years, baseyear),
                years,
                baseyear,
                scenario,
                pipeline_id,
                f"Global SLR contribution from Greenland basin {b}, three-layer CVAE",
                f"GIS.{b}",
            )


@main.command()
@with_common
@click.option("--fprint-glacier-dir", required=True)
@click.option("--fprint-map-file", required=True)
@click.option("--output-gslr-file", required=True, help="Glaciers total (19 RGI regions), global.")
@click.option("--output-lslr-file", default=None, help="Glaciers total, local.")
@click.option("--output-glacier-dir", default=None, help="Also write one global file per RGI region here.")
def glaciers(
    climate_data_file,
    pipeline_id,
    scenario,
    baseyear,
    pyear_start,
    pyear_end,
    pyear_step,
    location_file,
    model_dir,
    variant,
    seed,
    no_cap,
    chunksize,
    fprint_glacier_dir,
    fprint_map_file,
    output_gslr_file,
    output_lslr_file,
    output_glacier_dir,
):
    """Glaciers: the 19 RGI regions."""
    mm, years = run(
        "GLA",
        climate_data_file,
        pipeline_id,
        scenario,
        baseyear,
        pyear_start,
        pyear_end,
        pyear_step,
        model_dir,
        variant,
        seed,
        no_cap,
    )
    rgi = project.S.ICE["GLA"]["regions"]
    mkdirs(output_gslr_file, output_lslr_file)
    io.write_global(
        output_gslr_file,
        mm["GLA"],
        years,
        baseyear,
        scenario,
        pipeline_id,
        "Global SLR contribution from glaciers, three-layer CVAE",
        "GLA.ALL",
    )
    if output_glacier_dir:
        os.makedirs(output_glacier_dir, exist_ok=True)
        for r in rgi:
            io.write_global(
                os.path.join(output_glacier_dir, f"{r.lower()}_globalsl.nc"),
                mm[r],
                years,
                baseyear,
                scenario,
                pipeline_id,
                f"Global SLR contribution from {r}, three-layer CVAE",
                f"GLA.{r}",
            )
    if output_lslr_file:
        fpmap = io.glacier_fingerprint_map(fprint_map_file)
        ids, lats, lons, loc = localize(
            location_file, [(mm[r], os.path.join(fprint_glacier_dir, f"fprint_{fpmap[int(r[3:])]}.nc")) for r in rgi]
        )
        io.write(
            output_lslr_file,
            loc,
            years,
            ids,
            lats,
            lons,
            baseyear,
            scenario,
            "FACTS: cvae2-landice",
            "Local SLR contribution from glaciers, three-layer CVAE",
            "GLA.ALL",
        )
