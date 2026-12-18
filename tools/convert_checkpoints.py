"""Convert Salma Barkaoui's .pt checkpoints (pickles) to FACTS2-portable safetensors + JSON pairs.

This is the only code in the repository that opens a pickle. Every array in a checkpoint goes into
<name>.safetensors (the model state dict under "state.", the rest under "meta."); every scalar,
string and nested dict goes into <name>.json. Each pair is reloaded and checked bit for bit against
its checkpoint before the next one is written.

    uv run --group convert tools/convert_checkpoints.py <cvae_landice_models/models> <out models dir>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

FORMAT = "cvae2-landice/checkpoint-v1"


def split(ck: dict) -> tuple[dict, dict]:
    arrays, meta = {}, {"format": FORMAT, "array_keys": [], "scalars": {}}
    for k, v in ck["model_state_dict"].items():
        arrays[f"state.{k}"] = v.detach().cpu().numpy()
    for k, v in ck.items():
        if k == "model_state_dict":
            continue
        if isinstance(v, np.ndarray):
            arrays[f"meta.{k}"] = v
            meta["array_keys"].append(k)
        elif isinstance(v, dict):
            sub = {}
            for kk, vv in v.items():
                if isinstance(vv, np.ndarray):
                    arrays[f"meta.{k}.{kk}"] = vv
                    meta["array_keys"].append(f"{k}.{kk}")
                else:
                    sub[kk] = vv
            meta["scalars"][k] = sub
        else:
            meta["scalars"][k] = v
    meta["state_keys"] = list(ck["model_state_dict"].keys())
    return arrays, meta


def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def convert(src: Path, dst_dir: Path) -> dict:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    arrays, meta = split(ck)
    meta["source_file"] = src.name
    meta["source_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    dst_dir.mkdir(parents=True, exist_ok=True)
    st, js = dst_dir / f"{src.stem}.safetensors", dst_dir / f"{src.stem}.json"
    save_file({k: np.ascontiguousarray(v) for k, v in arrays.items()}, str(st))
    js.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")

    back = load_file(str(st))
    assert set(back) == set(arrays), src
    assert all(same(back[k], arrays[k]) for k in arrays), src
    assert json.loads(js.read_text())["scalars"] == json.loads(json.dumps(meta["scalars"])), src
    for k, v in ck["model_state_dict"].items():
        assert same(back[f"state.{k}"], v.numpy()), (src, k)
    return {"file": src.name, "arrays": len(arrays), "sha256_safetensors": hashlib.sha256(st.read_bytes()).hexdigest()}


def main(src_root: str, dst_root: str) -> None:
    src_root, dst_root = Path(src_root), Path(dst_root)
    pts = sorted(src_root.glob("*/*.pt"))
    if not pts:
        sys.exit(f"no checkpoints under {src_root}/<ICE>/*.pt")
    for p in pts:
        r = convert(p, dst_root / p.parent.name)
        print(f"{p.parent.name}/{r['file']}: {r['arrays']} arrays, round trip exact")
    print(f"{len(pts)} checkpoints converted to {dst_root}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
