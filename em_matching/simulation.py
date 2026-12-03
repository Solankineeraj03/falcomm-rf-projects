"""Execute full-wave solves and cache only validated Touchstone networks."""

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import Geometry
from .touchstone import Network, read_touchstone, validate

DEFAULT_IMAGE = "falcomm-openems:bookworm"
DEFAULT_FREQUENCY_HZ = np.linspace(1.8e9, 3.2e9, 71)
SCREEN_MESH_MM = 0.64
FINAL_MESH_MM = 0.42


class SimulationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Solve:
    network: Network
    path: Path
    metadata: dict


class OpenEMS:
    def __init__(
        self,
        cache: Path,
        frequencies: np.ndarray = DEFAULT_FREQUENCY_HZ,
        image: str = DEFAULT_IMAGE,
        native_python: str | None = None,
        threads: int = 2,
        timeout: float = 300,
    ):
        self.cache = cache.resolve()
        self.frequencies = np.asarray(frequencies, dtype=float)
        self.threads = threads
        self.timeout = timeout
        if (
            self.frequencies.ndim != 1
            or len(self.frequencies) < 2
            or not (
                np.isfinite(self.frequencies).all()
                and self.frequencies[0] > 0
                and (np.diff(self.frequencies) > 0).all()
            )
        ):
            raise ValueError("Use a positive strictly increasing full-wave frequency grid")
        if not 1 <= threads <= 32 or not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("Use 1–32 solver threads and a finite positive timeout")
        self.image = None
        self.python = None
        if native_python:
            self.python = sys.executable if native_python == "current" else native_python
            version = subprocess.run(
                [
                    self.python,
                    "-c",
                    "import openEMS; print(getattr(openEMS, '__version__', 'unknown'))",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout.strip()
            identifiers = ("solve_openems.py", "geometry.py", "touchstone.py")
            digest = hashlib.sha256(
                b"".join(Path(__file__).with_name(name).read_bytes() for name in identifiers)
            ).hexdigest()
            self.backend = {"solver": "openEMS", "native_version": version, "source_sha256": digest}
        else:
            checked = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            if checked.returncode:
                raise RuntimeError(f"Build the openEMS image first: {checked.stderr.strip()}")
            self.image = checked.stdout.strip()
            self.backend = {"solver": "openEMS", "image": image, "image_id": self.image}

    def run(self, geometry: Geometry, mesh_mm: float = SCREEN_MESH_MM) -> Solve:
        if not np.isfinite(mesh_mm) or not 0.2 <= mesh_mm <= 0.8:
            raise ValueError("Use a mesh parameter between 0.2 and 0.8 mm")
        config = {
            "geometry": asdict(geometry),
            "frequency_hz": self.frequencies.tolist(),
            "mesh_mm": mesh_mm,
            "threads": self.threads,
        }
        manifest = {"request": config, "backend": self.backend}
        run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        directory = self.cache / run_id
        result = directory / "network.s2p"
        tolerance = 0.045 if mesh_mm > FINAL_MESH_MM else 0.025

        if not result.is_file():
            self.cache.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.cache, prefix="openems-") as temporary:
                path = Path(temporary)
                (path / "request.json").write_text(json.dumps(config) + "\n", encoding="utf-8")
                log_path = path / "solver.log"
                if self.image:
                    cmd = [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        "none",
                        "--user",
                        f"{os.getuid()}:{os.getgid()}",
                        "--mount",
                        f"type=bind,src={path},dst=/run/falcomm",
                        self.image,
                        "/run/falcomm/request.json",
                        "/run/falcomm/network.s2p",
                    ]
                else:
                    cmd = [
                        self.python,
                        "-m",
                        "em_matching.solve_openems",
                        str(path / "request.json"),
                        str(path / "network.s2p"),
                    ]
                try:
                    with log_path.open("w", encoding="utf-8") as log_file:
                        status = subprocess.run(
                            cmd,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            timeout=self.timeout,
                            check=False,
                        )
                    log = log_path.read_text(encoding="utf-8", errors="replace")
                    if status.returncode or not (path / "network.s2p").is_file():
                        raise ValueError(
                            f"openEMS did not produce Touchstone data (exit {status.returncode})"
                        )
                    if re.search(r"before the end.criteria|setup failed", log, re.IGNORECASE):
                        raise ValueError("openEMS failed to reach the requested energy decay")
                    network = read_touchstone(path / "network.s2p")
                    quality = validate(network, self.frequencies, passivity_tolerance=tolerance)
                    metadata = {
                        **manifest,
                        **quality,
                        "run_id": run_id,
                        "excited_ports": 2,
                        "passivity_tolerance": tolerance,
                        "iteration_counts": [
                            int(n) for n in re.findall(r"Time for (\d+) iterations", log)
                        ],
                    }
                    (path / "manifest.json").write_text(
                        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                    )
                    try:
                        path.rename(directory)
                    except OSError:
                        if not result.is_file():
                            raise
                except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                    failure = self.cache / f"failed-{run_id}.log"
                    failure.write_text(
                        f"{error}\n" + log_path.read_text(encoding="utf-8", errors="replace"),
                        encoding="utf-8",
                    )
                    raise SimulationError(
                        f"{geometry} at {mesh_mm:g} mm: {error}. Log: {failure}"
                    ) from error

        metadata = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        network = read_touchstone(result)
        validate(network, self.frequencies, passivity_tolerance=tolerance)
        return Solve(network, result, metadata)
