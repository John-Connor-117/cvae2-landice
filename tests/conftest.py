import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Salma's unpacked bundle (facts2_fair_inputs/, projections/, models/*.pt) and the converted models
SALMA = Path(os.environ.get("CVAE2_SALMA_BUNDLE", "/tmp/cvae_new/cvae_landice_models"))
MODELS = Path(
    os.environ.get("CVAE2_MODEL_DIR", Path.home() / "facts-workspace/data/module_specific_input_data/cvae2/models")
)
SCENARIOS = ["ssp126", "ssp245", "ssp585"]


def need(path: Path):
    if not path.exists():
        pytest.skip(f"{path} not present (set CVAE2_SALMA_BUNDLE / CVAE2_MODEL_DIR)")
    return path


@pytest.fixture(scope="session")
def salma():
    return need(SALMA)


@pytest.fixture(scope="session")
def models():
    return need(MODELS)
