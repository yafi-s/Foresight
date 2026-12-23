import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import synthetic  # noqa: E402
from forecasters import Data  # noqa: E402
from protocol import PROTOCOL  # noqa: E402

# Same rules as the real protocol, sized to run in seconds.
SMALL = replace(PROTOCOL, start="2015-01-01", end="2018-12-31", test_years=(2017, 2018), window=10,
                val_days=60, lstm_units=4, lstm_epochs=2, lstm_seeds=(0, 1), bootstrap_resamples=200)


@pytest.fixture(scope="session")
def small():
    return SMALL


@pytest.fixture(scope="session")
def small_panel():
    return synthetic.panel("ar", start=SMALL.start, end=SMALL.end, symbols=3)


@pytest.fixture(scope="session")
def small_data(small_panel):
    return Data(small_panel, SMALL)
