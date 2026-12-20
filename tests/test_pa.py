import asyncio
import json
import os
import sys
from pathlib import Path
from string import Template

import h5py
import httpx
import numpy as np
import pytest

from pa_load_pull.ads_extract import real_scalar
from pa_load_pull.api import create_app
from pa_load_pull.benchmark import benchmark
from pa_load_pull.dataset import evaluate, generate, load
from pa_load_pull.ngspice_pa import BIAS_V, NgspicePA, reduce_waveform, tuner_reactance
from pa_load_pull.search import recommendation, verify
from pa_load_pull.simulators import BehavioralPA, KeysightADS, render_netlist
from pa_load_pull.surrogate import Surrogate, train
from pa_load_pull.sweep import Sweep, dbm_to_w, impedance, w_to_dbm

ROOT = Path(__file__).resolve().parents[1] / "pa_load_pull" / "results"


def test_default_sweep_holds_out_complete_angular_load_regions():
    spec = Sweep()
    points, sectors, splits = spec.points()
    assert points.shape == (18_000, 5)
    assert len(set(map(tuple, points[:, 3:]))) == 60
    assert set(sectors[splits == 0]).isdisjoint(sectors[splits == 3])
    assert set(sectors[splits == 3]) == {3, 9}
    assert np.bincount(splits).tolist() == [12000, 1500, 1500, 3000]


@pytest.mark.parametrize(
    "override",
    [
        {"phase_count": 6},
        {"load_radii": (0.2, 1.01)},
        {"frequency_ghz": (2.4, 2.4)},
        {"validation_sectors": (3,)},
        {"load_radii": (0.3, 0.2)},
        {"supply_v": (-1, 3)},
    ],
)
def test_invalid_sweeps(override):
    with pytest.raises(ValueError):
        Sweep(**override)


@pytest.mark.parametrize("dbm", [-30, -10, 0, 3, 10, 27, 40])
def test_dbm_and_watt_conversion(dbm):
    assert w_to_dbm(dbm_to_w(dbm)) == pytest.approx(dbm)


def test_generic_pa_outputs_follow_power_balance():
    x, _, _ = Sweep().points()
    x = x[::61]
    targets, dc, errors = evaluate(BehavioralPA(), x)
    assert not any(errors)
    gain, pae, pout = targets.T
    np.testing.assert_allclose(gain, pout - x[:, 1])
    np.testing.assert_allclose(pae, 100 * (dbm_to_w(pout) - dbm_to_w(x[:, 1])) / dc)
    assert np.all(dc > 0)
    assert np.all(pae <= 100)
    assert gain[x[:, 1] == x[:, 1].min()].mean() > gain[x[:, 1] == x[:, 1].max()].mean()


@pytest.fixture
def small_sweep():
    return Sweep(
        frequency_ghz=(2.2, 2.6),
        input_power_dbm=(1, 10),
        supply_v=(3, 5),
        load_radii=(0.23, 0.6),
        phase_count=6,
        validation_sectors=(1,),
        calibration_sectors=(3,),
        test_sectors=(5,),
    )


def test_hdf5_retries_failed_rows_and_preserves_provenance(tmp_path, small_sweep):
    class Intermittent(BehavioralPA):
        failed_once = False
        rows = 0

        def run(self, points):
            pout, pdc, errors = super().run(points)
            self.rows += len(points)
            if not self.failed_once:
                self.failed_once = True
                errors[0] = "No convergence"
                pout[0] = np.nan
            return pout, pdc, errors

    path, cache = tmp_path / "data.h5", tmp_path / "runs"
    backend = Intermittent()
    first = generate(path, small_sweep, backend, cache, chunk_size=11)
    assert first["converged_rows"] == first["rows"] - 1
    with h5py.File(path, "r") as h5:
        assert not h5["converged"][0]
        assert h5["error"].asstr()[0] == "No convergence"
        assert np.isnan(h5["targets"][0]).all()
    second = generate(path, small_sweep, backend, cache, chunk_size=11)
    assert second["converged_rows"] == first["rows"] == len(load(path)[0])
    assert backend.rows == first["rows"] + 1
    with h5py.File(path, "r") as h5:
        assert h5["point_id"][0] == 0
        assert len(h5["run_id"][0]) == 64
        gamma = h5["inputs"][0, 3] + 1j * h5["inputs"][0, 4]
        assert h5["load_impedance_ohm"][0] == pytest.approx(impedance(gamma))


def test_reject_changed_load_region_assignments(tmp_path, small_sweep):
    path = tmp_path / "data.h5"
    generate(path, small_sweep, BehavioralPA(), tmp_path / "cache")
    with h5py.File(path, "r+") as h5:
        index = np.flatnonzero(h5["split"][:] == 3)[0]
        h5["split"][index] = 0
    with pytest.raises(ValueError, match="disjoint"):
        load(path)


def test_train_reload_and_verify(tmp_path, small_sweep):
    path = tmp_path / "data.h5"
    artifact = tmp_path / "model.pt"
    generate(path, small_sweep, BehavioralPA(), tmp_path / "cache")
    report = train(path, artifact, tmp_path / "metrics.json", epochs=3, members=2)
    model = Surrogate.read(artifact)
    x, _, _, _ = load(path)
    means, spread, intervals = model.predict(x[:5])
    assert means.shape == spread.shape == intervals.shape == (5, 3)
    assert set(report["test_mae"]) == {"gain_db", "pae_pct", "output_power_dbm"}
    np.testing.assert_allclose(means[:, 2], means[:, 0] + x[:5, 1])
    options = recommendation(model, 2.4, 7, 4, count=3)
    assert len(options) == 3
    for result in verify(model, BehavioralPA(), options):
        assert result["converged"]
        assert 0 <= result["simulation"]["pae_pct"] <= 100
    assert recommendation(model, 2.4, 7, 4, min_output_power_dbm=300) == []


def test_bundled_metrics_and_verified_recommendations():
    metrics = json.loads((ROOT / "behavioral_metrics.json").read_text())
    verified = json.loads((ROOT / "behavioral_verification.json").read_text())
    assert metrics["converged_rows"] == 18_000
    assert metrics["test_mae"]["gain_db"] < 0.6
    assert metrics["test_mae"]["pae_pct"] < 2.1
    assert metrics["dataset_id"] == verified["dataset_id"]
    assert len(verified["candidates"]) == 8
    assert all(candidate["converged"] for candidate in verified["candidates"])


def test_benchmark_verifies_constraints_and_accounts_for_simulator_cost():
    model = Surrogate.read(ROOT / "behavioral_surrogate.pt")
    report = benchmark(
        model,
        ROOT / "behavioral_load_pull.h5",
        lambda _: BehavioralPA(),
        [(2.45, 10.0, 4.25), (2.45, -14.0, 4.25)],
        off_grid_power=3,
        pool_power=8,
        budget=1,
        min_output_power_dbm=17.0,
        min_gain_db=None,
    )
    summary = report["search_summary"]
    assert report["off_grid_accuracy"]["converged_points"] == 8
    assert summary["direct"]["simulator_points"] == 2 * 257
    assert summary["direct"]["backend_calls"] == 2
    assert summary["direct"]["verified_cases"] == 1
    assert summary["surrogate"]["simulator_points"] == 1
    for method in ("surrogate", "interpolation"):
        result = report["cases"][0][method]
        assert result["selected"]["simulation"]["output_power_dbm"] >= 17
        assert result["pae_gap_pp"] >= -1e-9
        assert report["cases"][1][method]["selected"] is None


def test_benchmark_leaves_gaps_unknown_when_reference_solves_fail():
    class NoConvergence(BehavioralPA):
        def run(self, points):
            failed = np.full(len(points), np.nan)
            return failed, failed, ["No convergence"] * len(points)

    report = benchmark(
        Surrogate.read(ROOT / "behavioral_surrogate.pt"),
        ROOT / "behavioral_load_pull.h5",
        lambda _: NoConvergence(),
        [(2.45, 10.0, 4.25)],
        off_grid_power=2,
        pool_power=4,
        budget=1,
        min_output_power_dbm=17.0,
        min_gain_db=None,
    )
    assert report["off_grid_accuracy"]["converged_points"] == 0
    assert report["off_grid_accuracy"]["surrogate"]["interval_coverage"] is None
    assert report["cases"][0]["surrogate"]["pae_gap_pp"] is None
    assert report["search_summary"]["direct"]["failed_points"] == 17
    assert report["search_summary"]["direct"]["verified_cases"] == 0
    json.dumps(report, allow_nan=False)


def test_ngspice_reduction_uses_fundamental_load_current_and_both_dc_supplies():
    point = np.array([2.45, -25, 1.1, 0, 0])
    cycles = np.linspace(40, 57, 17 * 192 + 1)
    phase = 2 * np.pi * cycles
    waveform = np.column_stack(
        (
            cycles / 2.45e9,
            0.005 * np.cos(phase) + 0.002 * np.sin(2 * phase),
            np.full_like(cycles, -0.003),
            np.full_like(cycles, -0.001),
            np.ones_like(cycles),
        )
    )
    rf, dc = reduce_waveform(waveform, point)
    assert rf == pytest.approx(50 * 0.005**2 / 2)
    assert dc == pytest.approx(1.1 * 0.003 + BIAS_V * 0.001)
    waveform[-1, 4] = 2.3
    with pytest.raises(ValueError, match="exceeded the model card limit"):
        reduce_waveform(waveform, point)


def test_ngspice_tuner_synthesizes_requested_reactance():
    omega = 2 * np.pi * 2.45e9
    assert tuner_reactance(0, omega) == "Vreact reactive 0 0"
    for reactance, name in [(15, "Lreact"), (-15, "Creact")]:
        element, _, _, value = tuner_reactance(reactance, omega).split()
        assert element == name
        actual = omega * float(value) if reactance > 0 else -1 / (omega * float(value))
        assert actual == pytest.approx(reactance)


def test_ihp_ngspice_transient_solves():
    models = os.environ.get("FALCOMM_PA_IHP_MODELS")
    if not models:
        pytest.skip("Set FALCOMM_PA_IHP_MODELS to the pinned IHP model directory")
    simulator = NgspicePA(os.environ.get("FALCOMM_PA_NGSPICE", "ngspice"), Path(models))
    points = np.array(
        [
            [2.45, -32, 1.0, -0.2999999999999999, 0.5196152422706632],
            [2.45, -28, 1.1, 0.15000000000000002, 0.25980762113533157],
            [2.45, -22, 1.2, 0, -0.6],
            [2.15, -20, 1.1, 2.7554552980815448e-17, 0.45],
        ]
    )
    targets, dc, errors = evaluate(simulator, points)
    assert not any(errors), errors
    assert (dc > 0).all()
    np.testing.assert_allclose(targets[:, 2] - points[:, 1], targets[:, 0])
    assert ((targets[:, 1] > 0) & (targets[:, 1] <= 100)).all()


def test_fastapi_serves_single_batch_validation_and_search():
    app = create_app(ROOT / "behavioral_surrogate.pt")

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://falcomm.test"
            ) as client:
                coords = {"frequency_ghz": 2.45, "input_power_dbm": 10, "supply_v": 4}
                point = {**coords, "gamma_real": 0.25, "gamma_imag": -0.12}
                entry = await client.post("/v1/predict", json=point)
                assert entry.status_code == 200
                payload = entry.json()
                assert payload["model_backend"] == "behavioral-class-ab"
                assert payload["predicted"]["output_power_dbm"] == pytest.approx(
                    payload["predicted"]["gain_db"] + coords["input_power_dbm"]
                )
                results = await client.post("/v1/predict-batch", json=[point, point])
                assert results.status_code == 200
                assert results.json()[0]["predicted"]["gain_db"] == pytest.approx(
                    payload["predicted"]["gain_db"],
                    abs=1e-5,
                )
                assert (
                    await client.post("/v1/predict", json={**point, "gamma_real": 1})
                ).status_code == 422
                assert (
                    await client.post("/v1/predict", json={**point, "gain": 20})
                ).status_code == 422
                search = await client.post(
                    "/v1/recommend",
                    json={**coords, "count": 4, "min_output_power_dbm": 17},
                )
                assert search.status_code == 200
                assert len(search.json()["candidates"]) == 4
                assert (await client.get("/v1/model")).json()["dataset_id"] == payload["dataset_id"]
                assert (await client.get("/docs")).status_code == 200

    asyncio.run(run())


def test_ads_deck_units_and_power_conversion():
    gamma = 0.3 - 0.4j
    point = np.array([2.45, 10, 4, gamma.real, gamma.imag])
    record = render_netlist(
        Template("${frequency_hz} ${input_power_w} ${supply_v} ${load_r_ohm} ${load_x_ohm}"),
        point,
        Path("test.ds"),
    )
    np.testing.assert_allclose(
        [float(raw) for raw in record.split()],
        [2.45e9, 0.01, 4, impedance(gamma).real, impedance(gamma).imag],
    )


@pytest.mark.parametrize("invalid", [complex(1, 0.001), np.inf, np.nan, complex(2, np.inf)])
def test_ads_rejects_invalid_scalar(invalid):
    with pytest.raises(ValueError, match="finite and real"):
        real_scalar(invalid, "Power")


def test_ads_transport_extraction_flags_and_cache(tmp_path, monkeypatch):
    fake_module = tmp_path / "keysight" / "ads"
    fake_module.mkdir(parents=True)
    (fake_module / "dataset.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "from types import SimpleNamespace\nfrom contextlib import contextmanager\n"
        "class Frame(dict):\n    def __len__(self): return 1\n"
        "@contextmanager\ndef open(path):\n"
        "    columns = Frame({k: SimpleNamespace(iloc=[v]) for k, v in json.loads(Path(path).read_text()).items()})\n"
        "    yield {'HB.MeasEqn': SimpleNamespace(to_dataframe=lambda: columns)}\n",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    executable = tmp_path / "sim"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\nfrom pathlib import Path\n"
        "dataset, freq, drive, supply, resistance, reactance = Path(sys.argv[1]).read_text().splitlines()\n"
        "if float(drive) < 0: print('HB did not converge')\n"
        "Path(dataset).write_text(json.dumps({'pout_dbm': 17.5, 'pdc_w': 0.2}))\n",
    )
    executable.chmod(0o755)
    template = tmp_path / "pa.net.template"
    template.write_text(
        "${dataset_path}\n${frequency_hz}\n${input_power_dbm}\n"
        "${supply_v}\n${load_r_ohm}\n${load_x_ohm}\n"
    )
    config = tmp_path / "ads.json"
    config.write_text(
        json.dumps(
            {
                "executable": "./sim",
                "dataset_python": sys.executable,
                "netlist_template": template.name,
                "ads_version": "fake",
                "device_model": "fixture",
                "varblock": "HB.MeasEqn",
                "pout_dbm_column": "pout_dbm",
                "pdc_w_column": "pdc_w",
            }
        )
    )
    adapter = KeysightADS(config, tmp_path / "cache", workers=2)
    samples = np.array([[2.45, 10, 4, 0.1, 0.2], [2.45, -10, 4, -0.1, 0.2]])
    results, _, errors = evaluate(adapter, samples)
    assert results[0, 2] == 17.5
    assert np.isnan(results[1]).all()
    assert "did not converge" in errors[1]
    executable.unlink()
    p_out, p_dc, error = adapter.run_point(samples[0])
    assert (p_out, p_dc, error) == (17.5, 0.2, "")
