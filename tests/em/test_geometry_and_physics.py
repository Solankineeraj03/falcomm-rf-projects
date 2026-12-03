import json
import os
from pathlib import Path

import h5py
import klayout.db as db
import numpy as np
import pytest

from em_matching.geometry import FEED_MM, PROBE_SHIFT_MM, Geometry, export_gds
from em_matching.matching import Target, loaded_reflection, prior, worst_return_loss
from em_matching.simulation import DEFAULT_FREQUENCY_HZ, FINAL_MESH_MM, OpenEMS
from em_matching.touchstone import Network, read_touchstone, validate


@pytest.mark.parametrize("length", [5, 8, 9, 12, 15, 21, 32, 45])
@pytest.mark.parametrize("width", [0.5, 0.8, 1.76, 2.15, 2.65, 3.15, 4.15, 8])
def test_transmission_line_prior_obeys_network_properties(length, width):
    s = prior(Geometry(length, width), DEFAULT_FREQUENCY_HZ)
    quality = validate(
        Network(DEFAULT_FREQUENCY_HZ, s),
        DEFAULT_FREQUENCY_HZ,
        reciprocity_tolerance=1e-12,
        passivity_tolerance=1e-12,
    )
    np.testing.assert_allclose(s[:, 0, 0], s[:, 1, 1], rtol=0, atol=1e-12)
    assert quality["max_singular_value"] < 1
    assert np.all(np.abs(loaded_reflection(s, Target())) < 1)


@pytest.mark.parametrize("length", [5, 9, 15, 21, 45])
@pytest.mark.parametrize("width", [0.5, 1.76, 3.15, 8])
def test_klayout_geometry_roundtrip(tmp_path, length, width):
    path = tmp_path / "layout.gds"
    geometry = Geometry(length, width)
    export_gds(geometry, path)
    layout = db.Layout()
    layout.read(str(path))
    top = layout.top_cell()
    boxes = [shape.dbox for shape in top.shapes(layout.layer(1, 0)).each()]
    middle = next(box for box in boxes if abs(box.left) < 1e-6)
    assert len(boxes) == 3
    assert middle.width() == pytest.approx(length * 1_000)
    assert middle.height() == pytest.approx(width * 1_000)
    for layer in (2, 10):
        outline = top.bbox_per_layer(layout.layer(layer, 0)).to_dtype(layout.dbu)
        assert outline.width() == pytest.approx((length + 2 * FEED_MM) * 1_000)
    ports = {shape.text.string: shape.dtext.x for shape in top.shapes(layout.layer(20, 0)).each()}
    assert ports == {
        "P1": (PROBE_SHIFT_MM - FEED_MM) * 1_000,
        "P2": (length + FEED_MM - PROBE_SHIFT_MM) * 1_000,
    }


@pytest.mark.parametrize(
    ("length", "width"), [(4.99, 2), (45.1, 2), (21, 0.49), (21, 8.01), (np.nan, 2), (9, np.inf)]
)
def test_invalid_geometry(length, width):
    with pytest.raises(ValueError, match="dimensions|length"):
        Geometry(length, width)


def test_ideal_thru_reflects_terminating_load():
    s = np.array([[[0, 1], [1, 0]]])
    target = Target(load_r_ohm=25, load_x_ohm=-12)
    z = 25 - 12j
    assert loaded_reflection(s, target)[0] == pytest.approx((z - 50) / (z + 50))


def test_match_uses_the_whole_band_and_interpolates_edges():
    sample_freq = np.array([1.8, 2.0, 2.2]) * 1e9
    values = np.zeros((3, 2, 2), dtype=complex)
    values[:, 0, 0] = [0.6, 0.1, 0.3]
    network = Network(sample_freq, values)
    in_band = Target(1.9, 2.1, 8, 50)
    assert worst_return_loss(network, in_band) == pytest.approx(-20 * np.log10(0.35))
    with pytest.raises(ValueError, match="outside"):
        worst_return_loss(network, Target(1.7, 2.1))


def test_shipped_openems_evidence_agrees_with_hdf5_gds_and_report():
    root = Path(__file__).resolve().parents[2] / "em_matching" / "results"
    benchmark = json.loads((root / "benchmark.json").read_text())
    recommended = read_touchstone(root / "recommended.s2p")
    report = benchmark["surrogate"]["selected"]
    assert report["phase"] == "verification"
    assert worst_return_loss(recommended, Target(**benchmark["target"])) == pytest.approx(
        report["worst_return_loss_db"]
    )
    assert validate(recommended, DEFAULT_FREQUENCY_HZ)["max_singular_value"] < 1.02
    with h5py.File(root / "sparameters.h5", "r") as data:
        idx = data["run_id"][:].tolist().index(report["run_id"].encode())
        np.testing.assert_array_equal(data["s"][idx], recommended.s)
        assert data["mesh_mm"][idx] == FINAL_MESH_MM
    layout = db.Layout()
    layout.read(str(root / "recommended.gds"))
    width_um = report["geometry"]["width_mm"] * 1_000
    assert layout.top_cell().dbbox().height() >= width_um


@pytest.mark.fullwave
def test_openems_two_port_and_cache(tmp_path):
    if os.environ.get("FALCOMM_RUN_OPENEMS_TEST") != "1":
        pytest.skip("Set FALCOMM_RUN_OPENEMS_TEST=1 after building the openEMS image")
    cache = tmp_path / "cache"
    solver = OpenEMS(cache, threads=2)
    geometry = Geometry(9, 3.15)
    first = solver.run(geometry, FINAL_MESH_MM)
    quality = validate(first.network, DEFAULT_FREQUENCY_HZ)
    assert quality["max_reciprocity_error"] < 0.02
    assert worst_return_loss(first.network, Target()) >= 18
    assert len(first.metadata["iteration_counts"]) == 2
    second = solver.run(geometry, FINAL_MESH_MM)
    assert first.path == second.path
    np.testing.assert_array_equal(first.network.s, second.network.s)
