"""Transient load-pull of a single-stage PA built with an IHP SiGe HBT model."""

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import numpy as np

from .sweep import Z0_OHM, dbm_to_w, impedance, w_to_dbm

DECK = Path(__file__).with_name("ihp_pa.cir.template")
PDK_REVISION = "e73adb4045731ddec21634146d536380057f6a26"
PDK_FILES = {
    "cornerHBT.lib": "b907e1b9681d4ca389e511525dda0babe4193e9893d1ba07fad5751e6a08eddd",
    "sg13g2_hbt_mod.lib": "370f15b1a125a58cc44964cc7291f7d018e7b74c6731bd332a00fab53f94503d",
    "sg13g2_hbt_stat.lib": "badafaca780a89ab2a7a2ebb4b3e04d0f482e0f52f6c6677f29c419fd99fccc2",
}
BIAS_V = 0.80
VCE_LIMIT_V = 2.2  # vce_max in the pinned npn13G2v model card.
CYCLES = 8
SAMPLES_PER_CYCLE = 192
TIMESTEP_DIVISORS = (1, 2, 4)


def tuner_reactance(reactance: float, omega: float) -> str:
    if abs(reactance) < 1e-12:
        return "Vreact reactive 0 0"
    if reactance > 0:
        return f"Lreact reactive 0 {reactance / omega:.16g}"
    return f"Creact reactive 0 {-1 / (omega * reactance):.16g}"


def load_deck(template: Template, point: np.ndarray, waveform: str, divisor: int = 1) -> str:
    frequency_ghz, input_dbm, supply_v, re_gamma, im_gamma = point
    frequency = frequency_ghz * 1e9
    load = impedance(complex(re_gamma, im_gamma))
    return template.substitute(
        frequency_hz=f"{frequency:.16g}",
        source_peak_v=f"{np.sqrt(8 * Z0_OHM * dbm_to_w(input_dbm)):.16g}",
        supply_v=f"{supply_v:.16g}",
        bias_v=f"{BIAS_V:.16g}",
        load_r_ohm=f"{load.real:.16g}",
        reactance=tuner_reactance(load.imag, 2 * np.pi * frequency),
        step=f"{1 / (divisor * SAMPLES_PER_CYCLE * frequency):.16g}",
        start=f"{40 / frequency:.16g}",
        stop=f"{(41 + 2 * CYCLES) / frequency:.16g}",
        waveform=waveform,
    )


def reduce_waveform(data: np.ndarray, point: np.ndarray) -> tuple[float, float]:
    """Return fundamental load power and total DC bias/supply power in watts."""
    frequency = point[0] * 1e9
    period = 1 / frequency
    stop = (41 + 2 * CYCLES) * period
    if (
        data.ndim != 2
        or data.shape[1] != 5
        or len(data) < 2
        or not np.isfinite(data).all()
        or np.any(np.diff(data[:, 0]) <= 0)
        or data[0, 0] > 41 * period
        or data[-1, 0] < stop - period * 1e-5
    ):
        raise ValueError("Transient output did not cover both measurement windows")
    if data[:, 4].max() > VCE_LIMIT_V:
        raise ValueError("Collector-emitter voltage exceeded the model card limit")

    phase = np.arange(CYCLES * SAMPLES_PER_CYCLE) / SAMPLES_PER_CYCLE
    projection = 2 * np.exp(-2j * np.pi * phase)
    resistance = impedance(complex(point[3], point[4])).real
    powers = []
    for start_cycle in (41, 41 + CYCLES):
        times = (start_cycle + phase) * period
        load, supply, bias = [np.interp(times, data[:, 0], data[:, j]) for j in (1, 2, 3)]
        rf = resistance * abs(np.mean(projection * load)) ** 2 / 2
        dc = -(point[2] * supply.mean() + BIAS_V * bias.mean())
        powers.append((rf, dc))
    before, after = powers
    if not np.allclose(before, after, atol=1e-9, rtol=0.02):
        raise ValueError("RF or DC power changed by more than 2% between steady-state windows")
    if min(after) <= 0:
        raise ValueError("The extracted RF and DC powers must be positive")
    return float(after[0]), float(after[1])


class NgspicePA:
    def __init__(self, executable: str, model_directory: Path, workers: int = 1):
        if not 1 <= workers <= 32:
            raise ValueError("Use 1 to 32 ngspice workers")
        command = shutil.which(executable)
        if not command:
            raise RuntimeError(f"Required ngspice executable is unavailable: {executable}")
        self.command = Path(command).resolve()
        self.workers = workers
        self.models = {name: (model_directory / name).read_bytes() for name in PDK_FILES}
        if any(sha256(data).hexdigest() != PDK_FILES[name] for name, data in self.models.items()):
            raise ValueError(f"IHP model files must match the pinned revision {PDK_REVISION}")
        deck_bytes = DECK.read_bytes()
        self.template = Template(deck_bytes.decode())
        version = subprocess.run(
            [self.command, "--version"], capture_output=True, text=True, check=True, timeout=10
        )
        version_name = re.search(r"ngspice-[\w.]+", version.stdout + version.stderr)
        if not version_name:
            raise RuntimeError("Could not read the ngspice version")
        self.provenance = {
            "backend": "ngspice-transient",
            "version": version_name.group(),
            "device_model": "IHP SG13G2 npn13G2v VBIC, 4 fingers, typical, 27 C, isothermal",
            "pdk_revision": PDK_REVISION,
            "model_sha256": PDK_FILES,
            "netlist_sha256": sha256(deck_bytes).hexdigest(),
            "reference_plane": "50-ohm available input power and tuner-side fundamental load power",
            "measurement": {
                "window_cycles": CYCLES,
                "samples_per_cycle": SAMPLES_PER_CYCLE,
                "timestep_divisors": list(TIMESTEP_DIVISORS),
            },
        }

    def run_point(self, directory: Path, index: int, point: np.ndarray) -> tuple[float, float, str]:
        deck, waveform = directory / f"{index}.cir", directory / f"{index}.dat"
        try:
            if not np.isfinite(point).all() or min(point[0], point[2]) <= 0:
                raise ValueError("Frequency and supply must be positive with all inputs finite")
            if np.hypot(point[3], point[4]) >= 1:
                raise ValueError("The load must be passive")
            for divisor in TIMESTEP_DIVISORS:
                waveform.unlink(missing_ok=True)
                deck.write_text(
                    load_deck(self.template, point, waveform.name, divisor), encoding="ascii"
                )
                process = subprocess.run(
                    [self.command, "-n", "-b", deck.name],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=30,
                )
                if not process.returncode and waveform.is_file():
                    data = np.loadtxt(waveform, ndmin=2)
                    rf_w, dc_w = reduce_waveform(data, point)
                    return float(w_to_dbm(rf_w)), dc_w, ""
                diagnostic = "\n".join(process.stderr.strip().splitlines()[-9:])
                if "timestep too small" not in process.stderr.lower():
                    break
            raise ValueError(
                diagnostic or f"ngspice did not produce a waveform ({process.returncode})"
            )
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            return float("nan"), float("nan"), str(error)
        finally:
            deck.unlink(missing_ok=True)
            waveform.unlink(missing_ok=True)

    def run(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if not len(points):
            return np.empty(0), np.empty(0), []
        with TemporaryDirectory(prefix="pa-ngspice-") as directory:
            root = Path(directory)
            for name, data in self.models.items():
                (root / name).write_bytes(data)
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                results = list(
                    pool.map(lambda pair: self.run_point(root, *pair), enumerate(points))
                )
        output, dc, errors = zip(*results, strict=True)
        return np.asarray(output), np.asarray(dc), list(errors)
