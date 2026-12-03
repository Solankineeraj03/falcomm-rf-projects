"""Lossless microstrip circuit baseline solved independently by ngspice."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import C0, FEED_MM, FEED_WIDTH_MM, PROBE_SHIFT_MM, Z0_OHM, Geometry, microstrip
from .touchstone import Network, validate, write_touchstone

_CIRCUIT_TOLERANCE = 2e-6


@dataclass(frozen=True)
class CircuitResult:
    network: Network
    max_analytic_error: float
    netlist_path: Path
    touchstone_path: Path
    log_path: Path


def _frequency_grid(frequency_hz: np.ndarray) -> np.ndarray:
    frequency = np.asarray(frequency_hz, dtype=float)
    if (
        frequency.ndim != 1
        or frequency.size < 2
        or not np.isfinite(frequency).all()
        or frequency[0] <= 0
        or np.any(np.diff(frequency) <= 0)
    ):
        raise ValueError("Use at least two positive increasing frequencies")
    return frequency


def _sections(geometry: Geometry) -> tuple[tuple[float, float], ...]:
    """Return characteristic impedance in ohms and delay in seconds for each section."""
    launch_mm = FEED_MM - PROBE_SHIFT_MM
    widths = (FEED_WIDTH_MM, geometry.width_mm, FEED_WIDTH_MM)
    lengths = (launch_mm, geometry.length_mm, launch_mm)
    sections = []
    for width_mm, length_mm in zip(widths, lengths, strict=True):
        impedance, effective_permittivity = microstrip(width_mm)
        delay = length_mm * 1e-3 * effective_permittivity**0.5 / C0
        sections.append((impedance, delay))
    return tuple(sections)


def render_ngspice_netlist(geometry: Geometry, frequency_hz: np.ndarray) -> str:
    """Render an editable .cir file using ngspice RF ports and lossless T lines."""
    frequency = _frequency_grid(frequency_hz)
    uniform = np.linspace(frequency[0], frequency[-1], frequency.size)
    if not np.allclose(frequency, uniform, rtol=0, atol=0.1):
        raise ValueError("ngspice SP LIN requires a uniform frequency grid")
    lines = [
        "Stepped microstrip transformer (lossless quasi-static ngspice baseline)",
        f"* Section length {geometry.length_mm:g} mm, width {geometry.width_mm:g} mm",
        f"* Reference planes x={PROBE_SHIFT_MM - FEED_MM:g} mm and "
        f"x={geometry.length_mm + FEED_MM - PROBE_SHIFT_MM:g} mm",
        f"Vport1 p1 0 dc 0 ac 1 portnum 1 z0 {Z0_OHM:g}",
        f"Vport2 p2 0 dc 0 ac 1 portnum 2 z0 {Z0_OHM:g}",
    ]
    nodes = ("p1", "left_step", "right_step", "p2")
    for index, (impedance, delay) in enumerate(_sections(geometry), start=1):
        lines.append(
            f"T{index} {nodes[index - 1]} 0 {nodes[index]} 0 z0={impedance:.16g} td={delay:.16g}"
        )
    return "\n".join(
        [
            *lines,
            ".control",
            "set wr_singlescale",
            "set numdgt=15",
            f"sp lin {frequency.size} {frequency[0]:.16g} {frequency[-1]:.16g}",
            "wrdata network.dat s_1_1 s_2_1 s_1_2 s_2_2",
            "quit",
            ".endc",
            ".end",
            "",
        ]
    )


def analytical_circuit(geometry: Geometry, frequency_hz: np.ndarray) -> Network:
    """Calculate the lossless cascade used to independently check ngspice."""
    frequency = _frequency_grid(frequency_hz)
    abcd = np.broadcast_to(np.eye(2, dtype=complex), (frequency.size, 2, 2))
    for impedance, delay in _sections(geometry):
        phase = 2 * np.pi * frequency * delay
        diagonal = np.cos(phase)
        off_diagonal = 1j * np.sin(phase)
        line = np.stack(
            [diagonal, impedance * off_diagonal, off_diagonal / impedance, diagonal], axis=-1
        ).reshape(-1, 2, 2)
        abcd = abcd @ line
    a, b, c, d = abcd.reshape(-1, 4).T
    denominator = a + b / Z0_OHM + c * Z0_OHM + d
    s = np.stack(
        [
            (a + b / Z0_OHM - c * Z0_OHM - d) / denominator,
            2 * (a * d - b * c) / denominator,
            2 / denominator,
            (-a + b / Z0_OHM - c * Z0_OHM + d) / denominator,
        ],
        axis=-1,
    ).reshape(-1, 2, 2)
    return Network(frequency, s, (Z0_OHM, Z0_OHM))


def _read_wrdata(path: Path, frequency_hz: np.ndarray) -> Network:
    table = np.loadtxt(path, ndmin=2)
    if table.shape != (frequency_hz.size, 9):
        raise ValueError(
            f"Expected {frequency_hz.size} rows of frequency and four complex S-parameters"
        )
    values = table[:, 1::2] + 1j * table[:, 2::2]
    s = values.reshape(-1, 2, 2).transpose(0, 2, 1)
    network = Network(table[:, 0], s, (Z0_OHM, Z0_OHM))
    validate(
        network,
        frequency_hz,
        reciprocity_tolerance=_CIRCUIT_TOLERANCE,
        passivity_tolerance=_CIRCUIT_TOLERANCE,
    )
    return network


def simulate_ngspice(
    geometry: Geometry,
    frequency_hz: np.ndarray,
    output_dir: Path,
    *,
    executable: str = "ngspice",
    docker_image: str | None = None,
) -> CircuitResult:
    """Run the batch solver and save the validated netlist, Touchstone, and log."""
    frequency = _frequency_grid(frequency_hz)
    netlist = render_ngspice_netlist(geometry, frequency)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ("ngspice.cir", "ngspice.s2p", "ngspice.log")
    with TemporaryDirectory(prefix="ngspice-", dir=output_dir) as temporary:
        directory = Path(temporary)
        netlist_path, touchstone_path, log_path = (directory / name for name in names)
        netlist_path.write_text(netlist, encoding="utf-8")
        command = [str(Path(executable).resolve()) if "/" in executable else executable]
        if docker_image:
            command = [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--mount",
                f"type=bind,src={directory},dst=/work",
                "--workdir",
                "/work",
                "--entrypoint",
                "ngspice",
                docker_image,
            ]
        try:
            process = subprocess.run(
                [*command, "-n", "-b", netlist_path.name],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Could not run ngspice: {error}") from error
        log = process.stdout + process.stderr
        table = directory / "network.dat"
        if process.returncode or not table.is_file():
            raise RuntimeError(
                f"ngspice did not produce S-parameters (exit {process.returncode}).\n{log}"
            )

        network = _read_wrdata(table, frequency)
        reference = analytical_circuit(geometry, frequency)
        error = float(np.max(np.abs(network.s - reference.s)))
        if error > _CIRCUIT_TOLERANCE:
            raise ValueError(f"ngspice and lossless ABCD cascade differ by {error:.6g}")
        write_touchstone(touchstone_path, network)
        log_path.write_text(log, encoding="utf-8")
        for name in names:
            (directory / name).replace(output_dir / name)
    return CircuitResult(network, error, *(output_dir / name for name in names))
