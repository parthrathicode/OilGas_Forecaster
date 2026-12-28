"""Shared set-up. Tests use the stored real data and never touch the network."""
import json
import os
import sys
from pathlib import Path

import pytest

os.environ["GC_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def reports():
    return {n: json.loads((ROOT / "artifacts" / f"{n}.json").read_text(encoding="utf-8")) for n in ("short_term", "long_term", "nlp")}


@pytest.fixture(scope="session")
def dataset():
    from forecasting.protocol import load_dataset
    return load_dataset()
