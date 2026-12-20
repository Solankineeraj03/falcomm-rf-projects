"""Check that the published final evidence can be reproduced without RF solvers."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/rf/results"


def run_module(module, *args):
    subprocess.run(
        [sys.executable, "-m", f"benchmarks.rf.{module}", *map(str, args)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_final_benchmark_replays(tmp_path):
    with zipfile.ZipFile(RESULTS / "em_solve_evidence.zip") as evidence:
        evidence.extractall(tmp_path)
    run_module("final_benchmark", "--replay", "--output-dir", tmp_path)
    run_module(
        "em_cost_and_retargeting",
        "--coarse-cache",
        tmp_path / "coarse",
        "--output",
        tmp_path / "em_cost_and_retargeting.json",
    )
    run_module(
        "em_verified_replay",
        "--coarse-cache",
        tmp_path / "coarse",
        "--fine-cache",
        tmp_path / "fine",
        "--output",
        tmp_path / "em_verified_replay.json",
    )

    pa = json.loads((tmp_path / "replay_benchmark.json").read_text())
    expected_pa = json.loads((RESULTS / "final_benchmark.json").read_text())
    for model in ("ensemble", "interpolation"):
        actual = pa["test_accuracy"][model]
        expected = expected_pa["test_accuracy"][model]
        for key in ("gain_mae_db", "pae_mae_pp", "r2_gain", "r2_pae"):
            assert actual[key] == pytest.approx(expected[key], abs=1e-5)
    for method in ("surrogate", "interpolation", "direct"):
        actual = pa["search_summary"][method]
        expected = expected_pa["online"][method]
        for key in ("simulator_points", "verified_cases", "missed_reference_feasible_cases"):
            assert actual[key] == expected[key]
        assert actual["max_pae_gap_pp"] == pytest.approx(expected["max_pae_gap_pp"], abs=1e-5)
    with (
        np.load(tmp_path / "final_predictions.npz") as actual,
        np.load(RESULTS / "final_predictions.npz") as expected,
    ):
        for key in expected.files:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-5, rtol=1e-5)
    for name in ("em_cost_and_retargeting.json", "em_verified_replay.json"):
        actual = json.loads((tmp_path / name).read_text())
        expected = json.loads((RESULTS / name).read_text())
        if name.startswith("em_cost"):
            actual = actual["coarse_retargeting"]["holdout_model_metrics_all_targets"]
            expected = expected["coarse_retargeting"]["holdout_model_metrics_all_targets"]
            for method in expected:
                for key in ("mae_db", "classification_accuracy", "false_pass"):
                    assert actual[method][key] == pytest.approx(expected[method][key], abs=1e-5)
        else:
            for method in expected["methods"]:
                for key in ("fine_confirmed", "total_calls", "mean_fine_gap_db_successes"):
                    assert actual["methods"][method][key] == pytest.approx(
                        expected["methods"][method][key], abs=1e-5
                    )
