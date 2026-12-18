"""Salma's projection run, reproduced call for call, with nothing written to disk.

vendor/run_projections.py run() seeds torch and numpy once, then loads and runs every region in a
fixed order (AIS: WAIS, EAIS, PEN; GIS: ALL; GLA: RGI01-RGI19). Each region's draws therefore depend
on everything that ran before it. A FACTS command for one ice source replays that whole sequence,
so its numbers are the ones her script gives, then keeps only its own regions.

Her ICE table, glacier caps, read_fair() and predict() are imported from the vendored file and used
as they are. Only load_model differs: by default it reads the converted safetensors + JSON pair
(model_io.load_model); `pickle=True` uses her own torch.load() loader, for the equivalence test.
"""

import os

import numpy as np
import torch

from . import model_io
from .vendor import run_projections as S

ORDER = list(S.ICE)  # ['AIS', 'GIS', 'GLA'], her --ice all order


def model_path(model_dir: str, ice: str, region: str, variant: str, pickle: bool = False) -> str:
    ext = "pt" if pickle else "safetensors"
    return os.path.join(model_dir, ice, f"cvae3_{S.ICE[ice]['tag'](region)}_2100_{variant}.{ext}")


def run(
    climate: str,
    scenario: str,
    model_dir: str,
    seed: int = 1234,
    variant: str = "",
    cap: bool = True,
    pickle: bool = False,
    ice: str = "all",
    regions: list[str] | None = None,
) -> tuple[dict, np.ndarray, dict]:
    """Each region's projection, cm relative to 2015, shape (samples, years), plus years and inputs used.

    Mirrors run_projections.run(): `ice` and `regions` are her --ice and --regions (regions apply to
    a single ice source only, as in her script), `variant` her --variant (empty = per-ice-source
    default), `cap=False` her --no-cap, `seed` her --seed.
    """
    load = S.load_model if pickle else model_io.load_model
    torch.manual_seed(seed)
    np.random.seed(seed)
    out, inputs, years = {}, {}, None
    for ice_ in ORDER if ice == "all" else [ice]:
        cfg = S.ICE[ice_]
        v = variant or cfg["variant"]
        for r in regions if regions and ice != "all" else cfg["regions"]:
            m, ck = load(model_path(model_dir, ice_, r, v, pickle))
            years = ck["years"]
            T, mask = S.read_fair(years, climate, scenario, None, None, t1_only=v.startswith("t1only"))
            x = S.predict(m, T, mask)[0]
            if ice_ == "GLA" and cap:
                x = np.minimum(x, S.GLACIER_CAP_MM[r] / 10.0)
            name = cfg["tag"](r)
            out[name] = x
            inputs[name] = ("T1+T2+T3" if mask[0, 1] > 0 else "T1 only", v)
    return out, np.asarray(years), inputs


def totals(regions: dict) -> dict:
    """Her totals, summed sample by sample in her order: AIS (WAIS+EAIS+PEN), GLA (RGI01..19), LANDICE.

    Same additions in the same order as run_projections.run(), so the float32 sums are identical.
    """

    def add(names):
        t = None
        for n in names:
            t = regions[n] if t is None else t + regions[n]
        return t

    ais = add(S.ICE["AIS"]["regions"])
    gla = add(S.ICE["GLA"]["regions"])
    return {"AIS": ais, "GIS_ALL": regions["GIS_ALL"], "GLA": gla, "LANDICE": ais + regions["GIS_ALL"] + gla}
