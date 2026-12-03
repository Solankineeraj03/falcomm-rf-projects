"""Isolated openEMS worker. It needs only NumPy, CSXCAD and openEMS."""

import argparse
import json
import os
from math import ceil, pi
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import (
    BOARD_HALF_WIDTH_MM,
    EPSILON_0,
    EPSILON_R,
    FEED_WIDTH_MM,
    HEIGHT_MM,
    LOSS_TANGENT,
    PROBE_SHIFT_MM,
    Z0_OHM,
    Geometry,
)
from .touchstone import Network, write_touchstone


def segmented_lines(anchors: list[float], max_step: float) -> np.ndarray:
    pieces = [
        np.linspace(left, right, max(1, ceil((right - left) / max_step)), endpoint=False)
        for left, right in zip(anchors[:-1], anchors[1:], strict=True)
    ]
    return np.concatenate([*pieces, anchors[-1:]])


def simulate(
    geometry: Geometry,
    frequencies: np.ndarray,
    mesh_mm: float,
    threads: int,
) -> Network:
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS

    # The Bookworm solver bindings predate removal of NumPy's scalar aliases.
    for name, value in [("float", float), ("int", int)]:
        if name not in vars(np):
            setattr(np, name, value)

    result = np.empty((len(frequencies), 2, 2), dtype=np.complex128)
    with TemporaryDirectory(prefix="falcomm-openems-") as temp_dir:
        for source in range(2):
            structure = ContinuousStructure()
            solver = openEMS(NrTS=50_000, EndCriteria=1e-5)
            center = (frequencies[-1] + frequencies[0]) / 2
            bandwidth = max((frequencies[-1] - frequencies[0]) * 0.7, 1e9)
            solver.SetGaussExcite(center, bandwidth)
            solver.SetBoundaryCond(["PML_8", "PML_8", "MUR", "MUR", "PEC", "MUR"])
            solver.SetCSX(structure)
            grid = structure.GetGrid()
            grid.SetDeltaUnit(1e-3)

            left, bottom, right, top = geometry.board
            length = geometry.length_mm
            grid.SetLines(
                "x",
                segmented_lines(
                    [left, left + PROBE_SHIFT_MM, 0, length, right - PROBE_SHIFT_MM, right],
                    mesh_mm,
                ),
            )
            edges = sorted({FEED_WIDTH_MM / 2, geometry.width_mm / 2})
            if len(edges) == 2 and edges[1] - edges[0] < 0.12 * mesh_mm / 0.45:
                edges = [FEED_WIDTH_MM / 2]
            near_y = segmented_lines([0, *edges, edges[-1] + 1.2], mesh_mm / 2)
            outer_y = segmented_lines([near_y[-1], BOARD_HALF_WIDTH_MM], mesh_mm)
            positive_y = np.concatenate([near_y[:-1], outer_y])
            grid.SetLines("y", np.concatenate([-positive_y[:0:-1], positive_y]))
            grid.SetLines(
                "z",
                np.concatenate(
                    [
                        np.linspace(0, HEIGHT_MM, ceil(1.6 / mesh_mm) + 1)[:-1],
                        segmented_lines([HEIGHT_MM, HEIGHT_MM + 0.6, 6.0], mesh_mm),
                    ]
                ),
            )

            # CSXCAD's kappa is conductivity in S/m; match the loss tangent at 2.45 GHz.
            loss = 2 * pi * 2.45e9 * EPSILON_0 * EPSILON_R * LOSS_TANGENT
            dielectric = structure.AddMaterial("substrate", epsilon=EPSILON_R, kappa=loss)
            dielectric.AddBox([left, bottom, 0], [right, top, HEIGHT_MM])
            metal = structure.AddMetal("copper_pec")
            x1, y1, x2, y2 = geometry.copper[1]
            metal.AddBox([x1, y1, HEIGHT_MM], [x2, y2, HEIGHT_MM], priority=10)
            ports = []
            for port_index, (outer, inner) in enumerate([(left, 0), (right, length)]):
                half_width = FEED_WIDTH_MM / 2
                ports.append(
                    solver.AddMSLPort(
                        port_index + 1,
                        metal,
                        [outer, -half_width, HEIGHT_MM],
                        [inner, half_width, 0],
                        "x",
                        "z",
                        excite=-1 if source == port_index else 0,
                        FeedShift=6.0,
                        MeasPlaneShift=PROBE_SHIFT_MM,
                        priority=10,
                    )
                )

            sim_path = str(Path(temp_dir, f"port_{source + 1}").resolve())
            original_dir = Path.cwd()
            try:
                status = solver.Run(sim_path, verbose=0, numThreads=threads)
            finally:
                os.chdir(original_dir)
            if status not in (None, 0):
                raise RuntimeError(f"openEMS setup for port {source + 1} returned {status}")
            for port in ports:
                # The legacy MSL port implements frequency-domain probes only.
                port.CalcPort(
                    sim_path, frequencies, ref_impedance=np.full(len(frequencies), Z0_OHM)
                )
            incident = ports[source].uf_inc
            if np.any(np.abs(incident) < np.max(np.abs(incident)) * 1e-3):
                raise RuntimeError(f"Port {source + 1} has insufficient excitation in the band")
            for observation, port in enumerate(ports):
                result[:, observation, source] = port.uf_ref / incident
    return Network(frequencies, result, (Z0_OHM, Z0_OHM))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    network = simulate(
        Geometry(**request["geometry"]),
        np.asarray(request["frequency_hz"], dtype=float),
        request["mesh_mm"],
        request["threads"],
    )
    write_touchstone(args.output, network)


if __name__ == "__main__":
    main()
