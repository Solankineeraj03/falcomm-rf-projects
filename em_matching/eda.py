"""Compare open-source circuit and field solvers for one verified GDS fixture."""

import csv
import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .circuit import simulate_ngspice
from .layout import read_fixture_gds
from .matching import Target, loaded_reflection, return_loss, worst_return_loss
from .simulation import OpenEMS


def compare_layout(
    gds: Path,
    solver: OpenEMS,
    mesh_mm: float,
    target: Target,
    output: Path,
    *,
    ngspice: str = "ngspice",
    ngspice_image: str | None = None,
) -> dict:
    gds_sha = hashlib.sha256(gds.read_bytes()).hexdigest()
    geometry = read_fixture_gds(gds)
    if hashlib.sha256(gds.read_bytes()).hexdigest() != gds_sha:
        raise ValueError("The GDS changed during fixture validation")
    target.band(solver.frequencies)
    fullwave = solver.run(geometry, mesh_mm)
    circuit = simulate_ngspice(
        geometry, solver.frequencies, output, executable=ngspice, docker_image=ngspice_image
    )
    shutil.copyfile(fullwave.path, output / "openems.s2p")
    case_gds = output / "fixture.gds"
    if case_gds.resolve() != gds.resolve():
        shutil.copyfile(gds, case_gds)
    if hashlib.sha256(case_gds.read_bytes()).hexdigest() != gds_sha:
        raise ValueError("The GDS changed after fixture validation")

    frequency = solver.frequencies
    losses = [
        return_loss(loaded_reflection(network.s, target, network.z0_ohm[1]))
        for network in (circuit.network, fullwave.network)
    ]
    with (output / "return_loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frequency_hz", "ngspice_return_loss_db", "openems_return_loss_db"))
        writer.writerows(zip(frequency, *losses, strict=True))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    for label, series in zip(
        ("ngspice lossless circuit", "openEMS full wave"), losses, strict=True
    ):
        axes.plot(frequency / 1e9, series, label=label)
    axes.axvspan(target.low_ghz, target.high_ghz, alpha=0.12, color="#64748b")
    axes.hlines(
        target.return_loss_db, target.low_ghz, target.high_ghz, linestyles="dashed", color="#4b5563"
    )
    axes.set(
        xlabel="Frequency (GHz)",
        ylabel="Loaded input return loss (dB)",
        title=f"Microstrip transformer into {target.load_r_ohm:g}{target.load_x_ohm:+g}j Ω",
    )
    axes.legend(frameon=False)
    axes.grid(alpha=0.2)
    figure.savefig(output / "return_loss.png", dpi=160)
    plt.close(figure)

    report = {
        "fixture_gds_sha256": gds_sha,
        "geometry_mm": asdict(geometry),
        "reference_planes_mm": geometry.reference_planes_mm,
        "reference_ohm": list(fullwave.network.z0_ohm),
        "target": asdict(target),
        "ngspice": {
            "model": "lossless transmission lines",
            "docker_image": ngspice_image,
            "max_complex_s_error_vs_abcd": circuit.max_analytic_error,
            "worst_return_loss_db": worst_return_loss(circuit.network, target),
        },
        "openems": {
            **fullwave.metadata,
            "worst_return_loss_db": worst_return_loss(fullwave.network, target),
        },
        "max_complex_s_difference_between_models": float(
            np.max(np.abs(circuit.network.s - fullwave.network.s))
        ),
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
