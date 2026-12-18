# CVAE land-ice models: run SSP projections from FaIR

Trained three-layer CVAE emulators for Antarctica, Greenland and glaciers (2015-2100),
plus the code to call them on FaIR temperatures from the FACTS2 `fair2-climate` module.

## Contents

| Path | What it is |
|---|---|
| `run_projections.py` | Loads the models, reads FaIR files, writes FACTS-format sea-level projections. |
| `cvae_3layer.py` | The network definition (needed to load the checkpoints). |
| `models/AIS/` | `cvae3_{WAIS,EAIS,PEN}_2100_{3layer,t1only}_cal.pt` |
| `models/GIS/` | `cvae3_GIS_ALL_...` (whole ice sheet) and the 6 basins `GIS_{no,ne,se,sw,cw,nw}` |
| `models/GLA/` | `cvae3_RGI01 ... RGI19_2100_{3layer,t1only}_cal.pt` |
| `projections/` | Reference outputs from `--all-ssps facts2_fair_inputs` (seed 1234), to compare with your own runs. |
| `facts2_fair_inputs/` | FaIR outputs for SSP1-2.6, 2-4.5, 5-8.5 (1,001 members), to test the scripts. |
| `requirements.txt` | torch, numpy, xarray, netCDF4 |

Model names: `3layer` = T1+T2+T3, `t1only` = GSAT only; `_cal` = trained on runs calibrated with
IMBIE (ice sheets) or GlaMBIE (glaciers). All models were trained on PROTECT (emulandice2 tables).

**Default variants:** Antarctica and Greenland `3layer_cal`; glaciers `t1only_cal` (the deep-ocean
layers do not help for glaciers).

## Run

    pip install -r requirements.txt

    # all ice sources, one SSP
    python run_projections.py --climate facts2_fair_inputs/ssp585/climate.nc --scenario ssp585

    # all ice sources, every SSP in a folder (<ssp>/climate.nc)
    python run_projections.py --all-ssps facts2_fair_inputs

    # one ice source, or other regions / variant
    python run_projections.py --ice AIS --climate ... --scenario ssp585
    python run_projections.py --ice GIS --regions ALL,no,ne,se,sw,cw,nw --climate ... --scenario ssp585
    python run_projections.py --ice GLA --variant 3layer_cal --climate ... --scenario ssp585

    # FACTS2 gsat.nc + ocean_temp.nc instead of climate.nc
    python run_projections.py --gsat gsat.nc --oceantemp ocean_temp.nc --scenario ssp245

New SSPs: run `fair2-climate` in FACTS2 for that SSP and point `--climate` (or `--gsat`/`--oceantemp`) at its output.

## Inputs and outputs

- **Input:** FaIR surface temperature (T1) and deep-ocean layers 1 and 2 (T2, T3), degC relative to
  1850-1900, FACTS2 19-year smoothing, years 2015-2100. Without deep-ocean temperatures (or with a
  FaIR v1 file, one deep layer only) the models run on T1 only.
- **Output:** `projections/<ssp>_<region>_globalsl.nc`, variable `sea_level_change`
  (samples, years, locations), **mm relative to 2015**, one trajectory per FaIR sample.
  Totals are summed sample by sample: `AIS` (WAIS + EAIS + PEN), `GLA` (19 regions),
  `LANDICE` (AIS + GIS + GLA, with `--ice all`).
- Glacier regions are capped at their maximum contribution (Farinotti et al. 2019, as emulandice2);
  `--no-cap` switches this off.

## Use from Python

```python
from run_projections import load_model, read_fair, predict
m, ck = load_model('models/AIS/cvae3_WAIS_2100_3layer_cal.pt')
T, mask = read_fair(ck['years'], climate='facts2_fair_inputs/ssp585/climate.nc', scenario='ssp585')
x = predict(m, T, mask)[0]          # (samples, 86 years), cm relative to 2015
```

## Expected results (2100, cm relative to 2015, median [5-95%])

| | SSP1-2.6 | SSP2-4.5 | SSP5-8.5 |
|---|---|---|---|
| Antarctica | 9.7 [0.6, 18.0] | 10.3 [0.9, 18.9] | 10.2 [0.1, 20.5] |
| Greenland | 3.8 [2.0, 7.2] | 4.6 [2.7, 8.6] | 9.3 [5.1, 17.8] |
| Glaciers | 8.8 [6.5, 11.8] | 11.3 [8.1, 16.2] | 16.2 [11.7, 21.2] |
| Total land ice | 22.7 [12.9, 32.1] | 27.1 [16.0, 36.9] | 36.5 [23.9, 50.6] |

Runs are random draws: results change slightly with `--seed`.

## Caveats

- Horizon 2100 only. The 2300 models are experimental and not included.
- Greenland: on climate models not seen in training, the 90% range covers only 66-74% of runs
  (the uncertainty is too narrow).
- Antarctica shows little difference between scenarios by 2100; this comes from the PROTECT ensemble.
