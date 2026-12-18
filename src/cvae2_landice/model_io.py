"""Load a converted checkpoint (safetensors + JSON) into Salma's unchanged ThreeLayerCVAE.

Mirrors vendor/run_projections.py load_model() line for line, but reads portable files instead of a
pickle: same constructor arguments, same load_state_dict, same eval(), and the same `ck` dict back,
so her read_fair() and predict() run unchanged on the result.
"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from .vendor import cvae_3layer as C

FORMAT = "cvae2-landice/checkpoint-v1"


def read_checkpoint(path: str | Path) -> dict:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    arrays = load_file(str(path.with_suffix(".safetensors")))
    ck = {k: (dict(v) if isinstance(v, dict) else v) for k, v in meta["scalars"].items()}
    for key in meta["array_keys"]:
        top, _, sub = key.partition(".")
        if sub:
            ck.setdefault(top, {})[sub] = arrays[f"meta.{key}"]
        else:
            ck[top] = arrays[f"meta.{key}"]
    ck["model_state_dict"] = {k: torch.from_numpy(np.array(arrays[f"state.{k}"])) for k in meta["state_keys"]}
    return ck


def load_model(path: str | Path):
    ck = read_checkpoint(path)
    m = C.ThreeLayerCVAE(
        ck["region_name"],
        temp_dim=ck["temp_dim"],
        slr_dim=ck["slr_dim"],
        latent_dim=ck["latent_dim"],
        hidden_dim=ck["hidden_dim"],
        n_layers=ck["n_layers"],
        cond_dim=ck["cond_dim"],
        deep_features=ck["deep_features"],
        keep_raw_t1=ck["keep_raw_t1"],
        param_dim=ck["param_dim"],
        conditional_prior=ck["conditional_prior"],
        physics_in_cm=ck["physics_in_cm"],
    )
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck
