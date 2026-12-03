"""Read, write, and validate reciprocal two-port Touchstone data."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FREQUENCY_SCALE = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


@dataclass(frozen=True)
class Network:
    frequency_hz: np.ndarray
    s: np.ndarray
    z0_ohm: tuple[float, float] = (50.0, 50.0)


def read_touchstone(path: Path) -> Network:
    unit, parameter, representation, z0 = "ghz", "s", "ma", (50.0, 50.0)
    order = "21_12"
    version = "1.0"
    tokens: list[str] = []
    declared_count = None
    declared_ports = None
    reference = None
    in_network = True
    saw_end = False
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.partition("!")[0].strip().lower()
        if not line:
            continue
        if saw_end:
            raise ValueError(f"{path}:{line_no} data after [End]")
        if line.startswith("#"):
            fields = line[1:].split()
            if len(fields) > 5 or len(fields) == 4 or (len(fields) == 5 and fields[3] != "r"):
                raise ValueError(f"{path}:{line_no} invalid Touchstone option line")
            defaults = ["ghz", "s", "ma", "r", "50"]
            defaults[: len(fields)] = fields
            unit, parameter, representation, _, impedance = defaults
            z0 = (float(impedance),) * 2
        elif line.startswith("["):
            key, separator, value = line[1:].partition("]")
            if not separator:
                raise ValueError(f"{path}:{line_no} malformed Touchstone keyword")
            value = value.strip()
            match key:
                case "version":
                    version = value
                    if version not in {"1.0", "2.0"}:
                        raise ValueError(f"Unsupported Touchstone version {version}")
                    in_network = version == "1.0"
                case "number of ports":
                    declared_ports = int(value)
                    if declared_ports != 2:
                        raise ValueError("Expected a two-port Touchstone file")
                case "number of frequencies":
                    declared_count = int(value)
                case "two-port data order":
                    if value not in {"21_12", "12_21"}:
                        raise ValueError(f"Invalid two-port data order {value}")
                    order = value
                case "reference":
                    reference = tuple(float(part) for part in value.split())
                    if len(reference) != 2:
                        raise ValueError(
                            "Expected two reference impedances on the [Reference] line"
                        )
                case "matrix format" if value == "full":
                    pass
                case "network data":
                    in_network = True
                case "end":
                    saw_end = True
                case _:
                    raise ValueError(f"{path}:{line_no} unsupported Touchstone keyword [{key}]")
        elif in_network:
            tokens.extend(line.split())
        else:
            raise ValueError(f"{path}:{line_no} expected [Network Data]")

    if version == "2.0" and (declared_ports != 2 or declared_count is None or not saw_end):
        raise ValueError("Touchstone 2.0 requires a two-port count, frequency count and [End]")
    if unit not in FREQUENCY_SCALE or parameter != "s" or representation not in {"ri", "ma", "db"}:
        raise ValueError(
            "Expected S-parameters in RI, MA, or DB format and a supported frequency unit"
        )
    if not tokens or len(tokens) % 9 != 0:
        raise ValueError("Expected complete two-port S-parameter records")

    rows = np.array([float(token.replace("d", "e")) for token in tokens]).reshape(-1, 9)
    if declared_count is not None and len(rows) != declared_count:
        raise ValueError("Touchstone frequency count does not match the declared count")
    a, b = rows[:, 1::2], rows[:, 2::2]
    if representation == "ri":
        values = a + 1j * b
    else:
        if representation == "ma" and np.any(a < 0):
            raise ValueError("Touchstone magnitudes must be nonnegative")
        magnitude = a if representation == "ma" else np.power(10.0, a / 20)
        values = magnitude * np.exp(1j * np.deg2rad(b))
    matrices = values.reshape(-1, 2, 2)
    if order == "21_12":
        matrices = matrices.transpose(0, 2, 1)
    return Network(rows[:, 0] * FREQUENCY_SCALE[unit], matrices, reference or z0)


def write_touchstone(path: Path, network: Network) -> None:
    if network.z0_ohm[0] != network.z0_ohm[1]:
        raise ValueError("Touchstone 1.0 output requires a common reference impedance")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"! Frequency, then S11 S21 S12 S22\n# Hz S RI R {network.z0_ohm[0]:g}\n")
        for frequency, matrix in zip(network.frequency_hz, network.s, strict=True):
            values = [f"{frequency:.12g}"]
            for value in matrix.T.flat:
                values.extend((f"{value.real:.12g}", f"{value.imag:.12g}"))
            stream.write(" ".join(values) + "\n")


def validate(
    network: Network,
    frequency_hz: np.ndarray | None = None,
    z0_ohm: tuple[float, float] = (50.0, 50.0),
    reciprocity_tolerance: float = 0.025,
    passivity_tolerance: float = 0.02,
) -> dict[str, float]:
    f, s = network.frequency_hz, network.s
    tolerances = np.array([reciprocity_tolerance, passivity_tolerance])
    if not np.isfinite(tolerances).all() or (tolerances < 0).any():
        raise ValueError("Validation tolerances must be finite and nonnegative")
    if (
        f.ndim != 1
        or len(f) < 2
        or not np.all(np.isfinite(f))
        or f[0] <= 0
        or np.any(np.diff(f) <= 0)
    ):
        raise ValueError("Frequencies must be positive, finite and strictly increasing")
    if frequency_hz is not None and (
        f.shape != frequency_hz.shape or not np.allclose(f, frequency_hz, atol=0.1, rtol=0)
    ):
        raise ValueError("Unexpected frequency grid")
    reference = np.asarray(network.z0_ohm)
    if (
        reference.shape != (2,)
        or np.any(reference <= 0)
        or not np.allclose(reference, z0_ohm, atol=1e-6, rtol=0)
    ):
        raise ValueError("Unexpected reference impedance")
    if s.shape != (len(f), 2, 2) or not np.all(np.isfinite(s)):
        raise ValueError("Invalid complex S-parameter matrix")
    reciprocity = float(np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])))
    sigma = float(np.linalg.svd(s, compute_uv=False).max())
    if reciprocity > reciprocity_tolerance:
        raise ValueError(f"Reciprocity error {reciprocity:.6g} exceeds {reciprocity_tolerance:g}")
    if sigma > 1 + passivity_tolerance:
        raise ValueError(f"Passivity check failed: largest singular value {sigma:.6g}")
    return {"max_reciprocity_error": reciprocity, "max_singular_value": sigma}
