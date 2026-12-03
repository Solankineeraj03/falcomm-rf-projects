from pathlib import Path

import numpy as np
import pytest

from em_matching.touchstone import Network, read_touchstone, validate, write_touchstone


@pytest.mark.parametrize(("unit", "scale"), [("Hz", 1), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)])
@pytest.mark.parametrize("representation", ["RI", "MA", "DB"])
@pytest.mark.parametrize("format_", ["v1", "v2-column-major", "v2-row-major"])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("impedance", [50, 75])
def test_complex_format_matrix(
    tmp_path: Path,
    unit: str,
    scale: float,
    representation: str,
    format_: str,
    wrapped: bool,
    impedance: int,
):
    frequencies = np.array([1.90e9, 2.02e9])
    # Nonreciprocal and nonsymmetric so a port-order mistake cannot pass.
    first = np.array([[0.13 + 0.1j, -0.25 - 0.42j], [-0.7 + 0.37j, -0.14j]])
    matrices = np.stack([first, first * (0.98 + 0.05j)])
    v2 = format_.startswith("v2")
    ordered_v2 = format_ == "v2-row-major"
    path = tmp_path / "two_port.s2p"
    text = []
    if v2:
        text.append("[Version] 2.0")
    text.append(f"# {unit} S {representation} R {impedance} ! option comment")
    if v2:
        text.extend(
            [
                "[Number of Ports] 2",
                f"[Two-Port Data Order] {'12_21' if ordered_v2 else '21_12'}",
                "[Number of Frequencies] 2",
                f"[Reference] {impedance} {impedance + 5}",
                "[Matrix Format] Full",
                "[Network Data]",
            ]
        )
    for frequency, matrix in zip(frequencies, matrices, strict=True):
        pairs = []
        for value in (matrix if ordered_v2 else matrix.T).flat:
            if representation == "RI":
                a, b = value.real, value.imag
            else:
                magnitude = abs(value)
                a = magnitude if representation == "MA" else 20 * np.log10(magnitude)
                b = np.angle(value, deg=True)
            pairs.extend([f"{a:.15g}", f"{b:.15g}"])
        fields = [f"{frequency / scale:.15g}", *pairs]
        line = " ".join(fields)
        if wrapped:
            line = " ".join(fields[:5]) + " ! continuation\n    " + " ".join(fields[5:])
        text.append(line)
    if v2:
        text.append("[End]")
    path.write_text("\n".join(text) + "\n", encoding="utf-8-sig")
    parsed = read_touchstone(path)
    np.testing.assert_allclose(parsed.frequency_hz, frequencies, atol=0.001, rtol=0)
    np.testing.assert_allclose(parsed.s, matrices, atol=1e-12, rtol=0)
    assert parsed.z0_ohm == (impedance, impedance + 5 if v2 else impedance)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("# GHz S RI\n2 1 0", "complete"),
        ("# GHz S RI R\n", "option"),
        ("# GHz S RI Z 50\n", "option"),
        ("# GHz Y RI R 50\n", "Expected S-parameters"),
        ("# Hz S XX R 50\n", "Expected S-parameters"),
        ("# ps S RI R 50\n", "Expected S-parameters"),
        ("# GHz S MA R 50\n2 -1 0 0 0 0 0 0 0\n", "nonnegative"),
        ("[Version] 3.0\n", "Unsupported Touchstone"),
        ("[Version] 2.0\n[Number of Ports] 3\n", "two-port"),
        ("[Version] 2.0\n[Two-Port Data Order] 21_21\n", "data order"),
        ("[Version] 2.0\n[Reference] 50\n", "reference impedances"),
        ("[Version] 2.0\n[Matrix Format] Upper\n", "unsupported"),
        ("[Version] 2.0\n0 0 0 0 0 0 0 0 0\n", "Network Data"),
        ("[Version] 2.0\n[End]\n[Reference] 50 50\n", "after"),
        ("[Version] 2.0\n[Number of Ports] 2\n[End]\n", "frequency count"),
        (
            "[Version] 2.0\n[Number of Ports] 2\n[Number of Frequencies] 2\n"
            "[Network Data]\n2 0 0 0 0 0 0 0 0\n[End]\n",
            "declared count",
        ),
        ("[Version 2.0\n", "malformed"),
    ],
)
def test_malformed_touchstone(tmp_path, content, message):
    path = tmp_path / "input.s2p"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_touchstone(path)


def test_defaults_and_fortran_exponent(tmp_path):
    path = tmp_path / "input.s2p"
    path.write_text("1d0 0.1 0 0.8 0 0.7 0 0.1 0\n2 0 0 0.7 0 0.7 0 0 0\n")
    parsed = read_touchstone(path)
    np.testing.assert_array_equal(parsed.frequency_hz, [1e9, 2e9])
    assert parsed.s[0, 1, 0] == pytest.approx(0.8)
    assert parsed.z0_ohm == (50, 50)


def test_roundtrip_preserves_port_order(tmp_path):
    path = tmp_path / "input.s2p"
    matrix = np.array([[0.12j, 0.6 + 0.25j], [-0.4j, 0.06]])
    network = Network(np.array([1e9, 2e9]), np.stack([matrix, matrix * 0.8]))
    write_touchstone(path, network)
    np.testing.assert_allclose(read_touchstone(path).s, network.s, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("frequencies", "message"),
    [
        ([1.9e9, 1.9e9], "increasing"),
        ([2e9, 1.9e9], "increasing"),
        ([0, 1.9e9], "positive"),
        ([1.9e9, np.nan], "finite"),
        ([1.9e9, 1.92e9], "Unexpected frequency grid"),
    ],
)
def test_reject_invalid_frequency_grid(frequencies, message):
    s = np.zeros((2, 2, 2))
    with pytest.raises(ValueError, match=message):
        validate(Network(np.array(frequencies), s), np.array([1.9e9, 2e9]))


@pytest.mark.parametrize("reference", [(50, 45), (75, 75), (50, -1), (np.inf, 50), (np.nan, 50)])
def test_reference_impedance(reference):
    with pytest.raises(ValueError, match="reference impedance"):
        validate(Network(np.array([1e9, 2e9]), np.zeros((2, 2, 2)), reference))


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[0.1, 0.9], [0.8, 0.1]], "Reciprocity"),
        ([[0.6, 0.6], [0.6, 0.6]], "Passivity"),
        ([[0.1, 1.1j], [1.1j, 0.1]], "Passivity"),
        ([[np.nan, 0.8], [0.8, 0.1]], "Invalid complex"),
        ([[0.1, np.inf], [0.8, 0.1]], "Invalid complex"),
    ],
)
def test_detect_bad_networks(matrix, message):
    with pytest.raises(ValueError, match=message):
        validate(Network(np.array([1e9, 2e9]), np.stack([matrix, matrix])))
