"""Write registry/cvae2-{ais,gis,glaciers}/*_module.yaml for facts-module-registry (FEB 0.7.0 schema).

uv run python tools/make_registry.py
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "pyproject.toml").read_text().split('version = "')[1].split('"')[0]
IMAGE = f"ghcr.io/john-connor-117/cvae2-landice:{VERSION}"

HEADER = """# CVAE2 {title} MODULE CONFIGURATION
# This YAML file describes the arguments and configuration needed to run the module.
# It is used to generate ModuleSchema objects in the facts-experiment-builder (FEB) package.
# Based on https://github.com/John-Connor-117/cvae2-landice/blob/main/src/cvae2_landice/cli.py ({cmd} command).
# Three-layer CVAE land-ice emulator (Barkaoui et al.), trained on PROTECT and calibrated with IMBIE (ice sheets)
# and GlaMBIE (glaciers). Reads fair2-climate's climate.nc: surface temperature and the two deep-ocean layers.
# Years 2015-2100; baseyear >= 2015.

# Input data archive:
# https://zenodo.org/records/25364234/files/cvae2_landice_project_data.tgz

"""
TITLE = {"ais": "AIS (Antarctic Ice Sheet)", "gis": "GIS (Greenland Ice Sheet)", "glaciers": "GLACIERS"}


def top_level():
    meta = [
        ("pipeline-id", "str", "pipeline-id", "Unique identifier for this instance of the module"),
        ("scenario", "str", "scenario", "SSP scenario; a group in fair2-climate's climate.nc"),
        ("baseyear", "int", "baseyear", "Base year to which projections are referenced (>= 2015)"),
        ("pyear-start", "int", "pyear_start", "First projection year (>= 2015)"),
        ("pyear-end", "int", "pyear_end", "Last projection year (<= 2100)"),
        ("pyear-step", "int", "pyear_step", "Step between projection years"),
    ]
    out = [
        {"name": n, "type": t, "source": f"metadata.{s}", "optional": n != "scenario", "help": h} for n, t, s, h in meta
    ]
    out[1]["transform"] = "scenario_name"
    out.append(
        {
            "name": "location-file",
            "type": "str",
            "source": "metadata.location-file",
            "optional": True,
            "help": "File containing name, id, lat, and lon of points for localization",
            "transform": "filename",
            "mount": {"volume": "shared_input", "container_path": "/mnt/shared_in"},
        }
    )
    return out


def options():
    return [
        {
            "name": "variant",
            "type": "str",
            "source": "module_inputs.options.variant",
            "optional": True,
            "default_value": "",
            "allowed_values": ["", "3layer_cal", "t1only_cal"],
            "help": "Empty = the authors' defaults: AIS and GIS 3layer_cal (T1+T2+T3), GLA t1only_cal (GSAT only)",
        },
        {
            "name": "seed",
            "type": "int",
            "source": "module_inputs.options.seed",
            "optional": False,
            "default_value": 1234,
            "help": "Random seed; use the same value for cvae2-ais, cvae2-gis and cvae2-glaciers",
        },
        {
            "name": "chunksize",
            "type": "int",
            "source": "module_inputs.options.chunksize",
            "optional": True,
            "default_value": 50,
            "help": "Accepted for FACTS compatibility; unused",
        },
    ]


def inputs():
    return [
        {
            "name": "model-dir",
            "type": "dir",
            "source": "module_inputs.inputs.model_dir",
            "help": "Directory of converted models: <ICE>/cvae3_<region>_2100_<variant>.{safetensors,json}",
            "default_value": "models",
            "mount": {"volume": "module_specific_input", "container_path": "/mnt/module_specific_in"},
        },
        {
            "name": "climate-data-file",
            "type": "file",
            "source": "module_inputs.inputs.climate_data_file",
            "help": "fair2-climate climate.nc (surface temperature and two deep-ocean layers)",
            "climate_step_output": "output-climate-file",
            "mount": {"volume": "output", "container_path": "/mnt/out", "transform": "filename"},
            "external_volume": True,
        },
    ]


def out_file(name, filename, kind, total, help_):
    return {
        "name": name,
        "type": "file",
        "source": f"module_inputs.outputs.{name.replace('-', '_')}",
        "filename": filename,
        "help": help_,
        "output_type": kind,
        "pass_to_total": total,
        "optional": not total or kind == "local",
        "mount": {"volume": "output", "container_path": "/mnt/out", "transform": "filename"},
    }


def fp(name, help_, **kw):
    return {
        "name": name,
        "type": "str",
        "source": f"module_inputs.fingerprint_params.{name.replace('-', '_')}",
        "help": help_,
        **kw,
        "mount": {"volume": "shared_input", "container_path": "/mnt/shared_in"},
    }


COMMANDS = {
    "ais": {
        "fingerprints": [
            fp("fprint-wais-file", "WAIS fingerprint (also used for the Peninsula)", filename="FPRINT/fprint_wais.nc"),
            fp("fprint-eais-file", "EAIS fingerprint", filename="FPRINT/fprint_eais.nc"),
        ],
        "files": [
            out_file("output-gslr-file", "output-gslr-ais.nc", "global", True, "AIS total (WAIS+EAIS+PEN)"),
            out_file("output-lslr-file", "output-lslr-ais.nc", "local", True, "AIS total, local"),
            out_file("output-gslr-wais-file", "output-gslr-wais.nc", "global", False, "WAIS (part of AIS)"),
            out_file("output-gslr-eais-file", "output-gslr-eais.nc", "global", False, "EAIS (part of AIS)"),
            out_file("output-gslr-pen-file", "output-gslr-pen.nc", "global", False, "Peninsula (part of AIS)"),
        ],
        "other": [],
    },
    "gis": {
        "fingerprints": [fp("fprint-gis-file", "Greenland fingerprint", filename="FPRINT/fprint_gis.nc")],
        "files": [
            out_file("output-gslr-file", "output-gslr-gis.nc", "global", True, "Greenland (whole ice sheet)"),
            out_file("output-lslr-file", "output-lslr-gis.nc", "local", True, "Greenland, local"),
        ],
        "other": [
            {
                "name": "output-basin-dir",
                "type": "str",
                "source": "module_inputs.outputs.output_basin_dir",
                "optional": True,
                "help": "Directory for the 6 Greenland basin files (parts of GIS; never totalled)",
                "mount": {"volume": "output", "container_path": "/mnt/out"},
            }
        ],
    },
    "glaciers": {
        "fingerprints": [
            fp("fprint-glacier-dir", "Directory of glacier fingerprints", default_value="FPRINT"),
            fp("fprint-map-file", "RGI region to fingerprint map", filename="fingerprint_region_map.csv"),
        ],
        "files": [
            out_file("output-gslr-file", "output-gslr-glaciers.nc", "global", True, "Glaciers (19 RGI regions)"),
            out_file("output-lslr-file", "output-lslr-glaciers.nc", "local", True, "Glaciers, local"),
        ],
        "other": [
            {
                "name": "output-glacier-dir",
                "type": "str",
                "source": "module_inputs.outputs.output_glacier_dir",
                "optional": True,
                "help": "Directory for the 19 per-region files (parts of GLA; never totalled)",
                "mount": {"volume": "output", "container_path": "/mnt/out"},
            }
        ],
    },
}

VOLUMES = {
    "module_specific_input": {
        "host_path": "module_inputs.input_paths.module_specific_input_dir",
        "help": "Module-specific input directory (converted CVAE models)",
        "container_path": "/mnt/module_specific_in",
    },
    "shared_input": {
        "host_path": "module_inputs.input_paths.shared_input_dir",
        "help": "Shared input directory (fingerprints, location file)",
        "container_path": "/mnt/shared_in",
    },
    "output": {
        "host_path": "module_inputs.output_paths.output_dir",
        "help": "Output directory",
        "container_path": "/mnt/out",
    },
}


def entry(cmd):
    c = COMMANDS[cmd]
    outputs = {"files": c["files"]}
    if c["other"]:
        outputs["other"] = c["other"]
    return {
        "module_name": f"cvae2-{cmd}",
        "container_image": IMAGE,
        "uses_climate_file": True,
        "climate_file_required": True,
        "command": cmd,
        "input_dir_name": "cvae2",  # a prefix of every module name, as feb check-data requires
        "arguments": {
            "top_level": top_level(),
            "options": options(),
            "fingerprint_params": c["fingerprints"],
            "inputs": inputs(),
            "outputs": outputs,
        },
        "volumes": VOLUMES,
    }


class Quoted(str):
    pass


class Dumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


Dumper.add_representer(Quoted, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style='"'))


def quote_values(x):
    if isinstance(x, dict):
        return {k: quote_values(v) for k, v in x.items()}
    if isinstance(x, list):
        return [quote_values(v) for v in x]
    return Quoted(x) if isinstance(x, str) else x


def dump(cmd):
    text = yaml.dump(quote_values(entry(cmd)), Dumper=Dumper, sort_keys=False, width=120)
    text = text.replace("\narguments:", "\n\n# Argument specifications\narguments:")
    text = text.replace("\nvolumes:", "\n\n# Volume specifications\nvolumes:")
    return HEADER.format(cmd=cmd, title=TITLE[cmd]) + text


def main():
    for cmd in COMMANDS:
        d = ROOT / "registry" / f"cvae2-{cmd}"
        d.mkdir(parents=True, exist_ok=True)
        text = dump(cmd)
        (d / f"cvae2_{cmd}_module.yaml").write_text(text)
        print(d / f"cvae2_{cmd}_module.yaml")


if __name__ == "__main__":
    main()
