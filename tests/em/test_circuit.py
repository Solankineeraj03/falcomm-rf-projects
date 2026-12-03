import os
import shutil

import numpy as np
import pytest

from em_matching.circuit import (
    _read_wrdata,
    analytical_circuit,
    render_ngspice_netlist,
    simulate_ngspice,
)
from em_matching.geometry import (
    C0,
    FEED_MM,
    FEED_WIDTH_MM,
    PROBE_SHIFT_MM,
    Z0_OHM,
    Geometry,
    microstrip,
)
from em_matching.touchstone import read_touchstone, validate

FREQUENCIES = np.linspace(1.8e9, 3.2e9, 71)


def test_netlist_uses_matching_reference_planes_and_grid():
    geometry = Geometry(9, 3.15)
    netlist = render_ngspice_netlist(geometry, FREQUENCIES)
    assert "* Reference planes x=-4 mm and x=13 mm" in netlist
    assert "Vport1 p1 0 dc 0 ac 1 portnum 1 z0 50" in netlist
    assert "Vport2 p2 0 dc 0 ac 1 portnum 2 z0 50" in netlist
    assert "sp lin 71 1800000000 3200000000" in netlist
    assert "wrdata network.dat s_1_1 s_2_1 s_1_2 s_2_2" in netlist
    line = next(row for row in netlist.splitlines() if row.startswith("T2 "))
    impedance, epsilon = microstrip(geometry.width_mm)
    assert float(line.split("z0=")[1].split()[0]) == pytest.approx(impedance)
    assert float(line.split("td=")[1]) == pytest.approx(9e-3 * epsilon**0.5 / C0)


@pytest.mark.parametrize("grid", [[], [1e9, 1e9], [0, 1e9], [1e9, np.nan]])
def test_invalid_grid_is_rejected(grid):
    with pytest.raises(ValueError, match="positive increasing"):
        render_ngspice_netlist(Geometry(9, 3.15), grid)


def test_nonuniform_grid_is_rejected_in_ngspice_netlist():
    with pytest.raises(ValueError, match="uniform frequency grid"):
        render_ngspice_netlist(Geometry(9, 3.15), [1.8e9, 2e9, 3.2e9])


def test_equal_width_cascade_agrees_with_single_uniform_line():
    geometry = Geometry(9, FEED_WIDTH_MM)
    network = analytical_circuit(geometry, FREQUENCIES)
    width_impedance, epsilon = microstrip(FEED_WIDTH_MM)
    length = geometry.length_mm + 2 * (FEED_MM - PROBE_SHIFT_MM)
    angle = 2 * np.pi * FREQUENCIES * length * 1e-3 * epsilon**0.5 / C0
    ratio = width_impedance / Z0_OHM
    denominator = 2 * np.cos(angle) + 1j * np.sin(angle) * (ratio + 1 / ratio)
    np.testing.assert_allclose(network.s[:, 1, 0], 2 / denominator, atol=1e-12)
    np.testing.assert_allclose(
        network.s[:, 0, 0],
        1j * np.sin(angle) * (ratio - 1 / ratio) / denominator,
        atol=1e-12,
    )
    quality = validate(network, FREQUENCIES, reciprocity_tolerance=1e-12, passivity_tolerance=1e-12)
    assert quality["max_singular_value"] == pytest.approx(1.0)


def test_wrdata_uses_correct_port_order(tmp_path):
    table = tmp_path / "network.dat"
    frequency = np.array([1e9, 2e9])
    row = [0.1, 0.05, 0.2, 0.03, 0.2000003, 0.03, 0.2, 0.05]
    np.savetxt(table, np.column_stack([frequency, [row, row]]))
    result = _read_wrdata(table, frequency)
    np.testing.assert_array_equal(result.s[:, 0, 1], [0.2000003 + 0.03j] * 2)
    np.testing.assert_array_equal(result.s[:, 1, 0], [0.2 + 0.03j] * 2)
    with pytest.raises(ValueError, match="Unexpected frequency grid"):
        _read_wrdata(table, 2 * frequency)


def test_real_ngspice_matches_the_lossless_analytical_cascade(tmp_path):
    image = os.environ.get("FALCOMM_NGSPICE_DOCKER_IMAGE")
    if not image and not shutil.which("ngspice"):
        pytest.skip("Install ngspice or set FALCOMM_NGSPICE_DOCKER_IMAGE")
    result = simulate_ngspice(Geometry(9, 3.15), FREQUENCIES, tmp_path, docker_image=image)
    assert result.max_analytic_error < 1e-6
    written = read_touchstone(result.touchstone_path)
    np.testing.assert_allclose(written.s, result.network.s, atol=1e-12)
    assert result.netlist_path.is_file()
    assert result.log_path.is_file()
