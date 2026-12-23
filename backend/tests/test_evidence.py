"""The committed results must match the code, the raw sums and the README."""
import json
from pathlib import Path

import pytest
from evaluate import EVALUATION, MODELS, pooled_metrics, read_daily, report
from protocol import PROTOCOL

RUNS = ("market", "synthetic-ar", "synthetic-null")


@pytest.mark.parametrize("run", RUNS)
def test_results_follow_from_the_daily_sums(run):
    recorded = json.loads((EVALUATION / run / "results.json").read_text())
    assert recorded["protocol_sha256"] == PROTOCOL.digest()
    recomputed = pooled_metrics(read_daily(EVALUATION / run))
    for name in MODELS:
        for h, metrics in recomputed[name].items():
            assert metrics["mase"] == pytest.approx(recorded["pooled"][name][h]["mase"])
            assert metrics["skill"] == pytest.approx(recorded["pooled"][name][h]["skill"])


def test_readme_table_is_the_generated_one():
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    first_horizon = report(EVALUATION / "market").split("\n\nHorizon 2")[0]
    for line in first_horizon.splitlines():
        if line.startswith("| "):
            assert line in readme
