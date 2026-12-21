# cvae2-landice

A FACTS2 module that projects the land-ice contribution to sea level: the Antarctic Ice Sheet (WAIS, EAIS,
Peninsula), the Greenland Ice Sheet (plus 6 basins) and glaciers in 19 RGI regions. It runs Salma Barkaoui et al.'s
three-layer CVAE emulators. These are trained on PROTECT (the emulandice2 tables) and calibrated with IMBIE and
GlaMBIE.

They are driven by `fair2-climate`'s `climate.nc`:
- T1 is surface temperature;
- T2 and T3 are FaIR's two deep-ocean layers;
- all are °C relative to 1850–1900 with 19-year smoothing.

Outputs cover 2015–2100.

The module follows FACTS2's module rules: the `fact-sealevel/module-template` layout, a multi-arch image
(`linux/amd64`, `linux/arm64`) running as uid 9876, registry entries for facts-experiment-builder (FEB) v0.7.0, outputs
that `facts-total` 0.2.1 accepts, and input data with no pickles. The emulator code itself is unchanged.

## Status

| Step | State |
|---|---|
| Module, image and registry entries | Done |
| Validated against the authors' 78 reference projections | Passed, to 1.8e-4 mm (native and Docker, both architectures) |
| End to end in FACTS2 (`fair2-climate` → `cvae2-*` → `facts-total`), 8 SSPs | Passed; reruns are byte-identical and totals equal the sum of modules |
| Model files on Zenodo | Published: [10.5281/zenodo.25364234](https://doi.org/10.5281/zenodo.25364234) |
| Release v0.1.0, image `ghcr.io/john-connor-117/cvae2-landice:0.1.0` | Released; image public |
| facts-module-registry and docs pull requests | In review: [facts-module-registry#22](https://github.com/fact-sealevel/facts-module-registry/pull/22), [fact-sealevel.github.io#14](https://github.com/fact-sealevel/fact-sealevel.github.io/pull/14) |

## How it runs in FACTS2

```
fair2-climate  ──climate.nc──▶  cvae2-ais       ─┐
(T1, T2, T3)                    cvae2-gis        ├──▶  facts-total
                                cvae2-glaciers  ─┘
```

All three registry entries use one image, `cvae2-landice`, with a different command each (`ais`, `gis`, `glaciers`).
FEB wires them to `fair2-climate`'s output (`uses_climate_file: true`) and mounts the model files as module-specific
input data; they are never baked into the image.

## Commands

| Command | Registry entry | Writes |
|---|---|---|
| `cvae2-landice ais` | `cvae2-ais` | AIS total, global and local (`pass_to_total`); WAIS, EAIS and PEN global (not totalled) |
| `cvae2-landice gis` | `cvae2-gis` | GIS total, global and local (`pass_to_total`); 6 basins with `--output-basin-dir` (not totalled) |
| `cvae2-landice glaciers` | `cvae2-glaciers` | GLA total, global and local (`pass_to_total`); 19 regions with `--output-glacier-dir` (not totalled) |

Every command takes `--climate-data-file` (fair2's `climate.nc`), `--scenario`, `--baseyear` (≥ 2015),
`--pyear-start/end/step` (within 2015–2100), `--location-file`, `--model-dir`, `--seed` (default 1234), and
`--variant`. Leave `--variant` empty for the authors' defaults: AIS and GIS use `3layer_cal`, GLA uses `t1only_cal`.
`--no-cap` turns off the glacier volume cap. A climate file without two deep-ocean layers is refused.

## Fidelity to the authors' code

- `src/cvae2_landice/vendor/` holds the authors' `cvae_3layer.py` and `run_projections.py` byte for byte, with their
  SHA-256 in `CHECKSUMS`.
- `project.run()` replays their `run()`: the same seeding, region order, loader arguments, `read_fair()`, `predict()`
  and glacier cap. So every command gets their random draws, and each command keeps only its own ice source.

## Input data (no pickles)

The 58 trained models are on Zenodo ([10.5281/zenodo.25364234](https://doi.org/10.5281/zenodo.25364234), 78 MB). From
a FACTS workspace root:

```bash
mkdir -p data/module_specific_input_data/cvae2
curl -L https://zenodo.org/records/25364234/files/cvae2_landice_project_data.tgz -o data/module_specific_input_data/cvae2/cvae2_landice_project_data.tgz
tar -xzf data/module_specific_input_data/cvae2/cvae2_landice_project_data.tgz -C data/module_specific_input_data/cvae2
```

The three registry entries share this directory (`input_dir_name: cvae2`).

FACTS2's input-data guidelines rule out pickles, so the authors' `.pt` checkpoints are converted once, losslessly:

```bash
just convert <cvae_landice_models/models> <data>/module_specific_input_data/cvae2/models
just archive <data>/module_specific_input_data/cvae2     # -> cvae2_landice_project_data.tgz
```

Each model becomes a `<name>.safetensors` file (every array) and a `<name>.json` file (constructor arguments and
metadata). `model_io.load_model()` rebuilds the authors' `ThreeLayerCVAE` from them. Pinned versions: torch 2.9.1
(CPU wheels) and safetensors 0.8.0.

## Tests

```bash
CVAE2_SALMA_BUNDLE=<unpacked cvae_landice_models> uv run pytest
```

- `test_fidelity.py`: reproduces all 78 of the authors' reference projections to within 1e-3 mm, and checks that the
  converted files give byte-identical results to the `.pt` originals.
- `test_facts2_compliance.py`: no unpickling; portable input data; the archive layout; the facts-total output
  contract; FaIR v1 input refused; registry wiring; the module-template file set.

## Run in FACTS

The entries are `cvae2-ais`, `cvae2-gis` and `cvae2-glaciers` in `facts-module-registry`. Until they are merged, copy
`registry/cvae2-*` into your workspace's `facts-module-registry/`. Then:

```bash
feb setup-experiment --climate-step fair2-climate --sealevel-step cvae2-ais,cvae2-gis,cvae2-glaciers --baseyear 2015 ...
```

`tools/run_experiments.sh` scripts that for any list of SSPs. Run `fair2-climate` in its Docker image, not natively
on macOS: natively, one FaIR member (198) differs by up to 0.26 °C.


## Repository layout

| Path | What it is |
|---|---|
| `src/cvae2_landice/vendor/` | The authors' code, byte for byte, with `CHECKSUMS` |
| `src/cvae2_landice/` | `cli.py` (the commands), `project.py` (replays the authors' run), `model_io.py` (loads safetensors + JSON), `facts_io.py` (FACTS input and output) |
| `registry/` | The three `facts-module-registry` entries |
| `tests/` | Fidelity and FACTS2 compliance tests |
| `tools/` | Checkpoint conversion, registry generation, experiment runner, end-to-end check |
