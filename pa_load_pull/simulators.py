"""Reduced-order PA simulation and an isolated Keysight ADS adapter."""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from string import Template

import numpy as np

from .sweep import INPUTS, dbm_to_w, fingerprint, impedance, w_to_dbm

CENTER_FREQUENCY_GHZ = 2.3


def atomic_json(path: Path, value: object) -> None:
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temp_path = Path(out.name)
        try:
            json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
            out.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


class BehavioralPA:
    """Class-AB current waveform, output network and finite drain swing."""

    provenance = {
        "backend": "behavioral-class-ab",
        "version": 1,
        "device_model": "generic-single-stage",
        "reference_plane": "50-ohm input and device output load",
        "waveform_samples_per_cycle": 128,
    }

    def run(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        frequency, drive, supply, re, im = np.asarray(points).T
        pin = dbm_to_w(drive)
        omega = 2 * np.pi * frequency * 1e9
        phase = np.cos(2 * np.pi * np.arange(128) / 128)
        response = 1 / np.sqrt(1 + ((frequency - CENTER_FREQUENCY_GHZ) / 0.98) ** 2)
        voltage = np.sqrt(100 * pin) * response

        gm = 0.106 * (1 + 0.08 * (supply - 4))
        bias_a = 0.013 + 0.003 * (supply - 4)
        smooth_a = 0.006
        gate_current = bias_a[:, None] + (gm * voltage)[:, None] * phase
        rectified = smooth_a * np.logaddexp(0, gate_current / smooth_a)
        current_limit = 0.25 + 0.023 * (supply - 4)
        waveform = current_limit[:, None] * np.tanh(rectified / current_limit[:, None])
        i_dc = waveform.mean(axis=1)
        i_rf = 2 * np.mean(waveform * phase, axis=1)

        load_y = 1 / impedance(re + 1j * im)
        cap_f = 0.83e-12
        inductance_h = 1 / ((2 * np.pi * CENTER_FREQUENCY_GHZ * 1e9) ** 2 * cap_f)
        drain_y = load_y + 1 / 265 + 1j * (omega * cap_f - 1 / (omega * inductance_h))
        swing = np.abs(i_rf / drain_y)
        swing_limit = supply - 0.38
        delivered_v = swing / (1 + (swing / swing_limit) ** 4) ** 0.25
        output_w = 0.5 * delivered_v**2 * load_y.real
        dc_w = supply * (i_dc + 0.008)
        return w_to_dbm(output_w), dc_w, [""] * len(points)


def render_netlist(template: Template, row: np.ndarray, dataset_path: Path) -> str:
    point = dict(zip(INPUTS, map(float, row), strict=True))
    load = impedance(complex(point["gamma_real"], point["gamma_imag"]))
    numeric = {
        **point,
        "frequency_hz": point["frequency_ghz"] * 1e9,
        "input_power_w": dbm_to_w(point["input_power_dbm"]),
        "load_r_ohm": load.real,
        "load_x_ohm": load.imag,
    }
    format_values = {key: f"{value:.16g}" for key, value in numeric.items()}
    return template.substitute(**format_values, dataset_path=dataset_path.as_posix())


class KeysightADS:
    """Run a parameterized ADS harmonic-balance deck at each operating point."""

    def __init__(self, config_path: Path, cache: Path, workers: int = 1):
        config_path = config_path.resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.cache = cache.resolve()
        self.workers = workers
        if not 1 <= workers <= 32:
            raise ValueError("Use 1 to 32 ADS workers")
        self.timeout = float(config.get("timeout_seconds", 180))
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("ADS timeout must be finite and positive")
        self.executable = self.find_command(config.get("executable", "hpeesofsim"), config_path)
        self.python = self.find_command(config.get("dataset_python", sys.executable), config_path)
        template_path = config_path.parent / config["netlist_template"]
        template_text = template_path.read_text(encoding="utf-8")
        self.template = Template(template_text)
        identifiers = set(self.template.get_identifiers())
        required = [
            {"dataset_path"},
            {"frequency_hz", "frequency_ghz"},
            {"input_power_dbm", "input_power_w"},
            {"supply_v"},
            {"load_r_ohm", "gamma_real"},
            {"load_x_ohm", "gamma_imag"},
        ]
        if not self.template.is_valid() or any(not identifiers & group for group in required):
            raise ValueError(
                "ADS deck must use all five sweep inputs and the dataset_path template field"
            )
        self.extraction = [config[key] for key in ("varblock", "pout_dbm_column", "pdc_w_column")]
        self.helper = Path(__file__).with_name("ads_extract.py").resolve()
        probe = subprocess.run(
            [self.python, "-c", "from keysight.ads import dataset"],
            timeout=30,
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode:
            raise RuntimeError(
                f"The ADS dataset reader could not import keysight.ads.dataset: {probe.stderr.strip()}"
            )
        self.provenance = {
            "backend": "keysight-ads-harmonic-balance",
            "version": config["ads_version"],
            "device_model": config["device_model"],
            "netlist_sha256": sha256(template_text.encode()).hexdigest(),
            "extraction": self.extraction,
        }

    @staticmethod
    def find_command(command: str, config_path: Path) -> str:
        if "/" in command or "\\" in command:
            command = str((config_path.parent / command).absolute())
        executable = shutil.which(command)
        if not executable:
            raise RuntimeError(f"Required ADS command is unavailable: {command}")
        return executable

    def run_point(self, point: np.ndarray) -> tuple[float, float, str]:
        from tempfile import TemporaryDirectory

        root = self.cache / fingerprint(self.provenance)[:16]
        point_id = fingerprint(point.tolist())[:24]
        record = root / f"{point_id}.json"
        if record.is_file():
            result = json.loads(record.read_text(encoding="utf-8"))
            return float(result["output_power_dbm"]), float(result["dc_power_w"]), ""

        root.mkdir(parents=True, exist_ok=True)
        notes = []
        try:
            with TemporaryDirectory(prefix=f"{point_id}-", dir=root) as temp_directory:
                work = Path(temp_directory)
                netlist = work / "input.net"
                dataset = work / "output.ds"
                netlist.write_text(render_netlist(self.template, point, dataset), encoding="utf-8")
                with (work / "ads.log").open("w", encoding="utf-8") as log:
                    simulation = subprocess.run(
                        [self.executable, str(netlist)],
                        cwd=work,
                        timeout=self.timeout,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                notes = (
                    (work / "ads.log").read_text(encoding="utf-8", errors="replace").splitlines()
                )
                if (
                    simulation.returncode
                    or not dataset.is_file()
                    or any(
                        word in line.lower()
                        for line in notes
                        for word in ("failed to converge", "did not converge")
                    )
                ):
                    raise RuntimeError(
                        f"ADS run failed or did not converge (exit {simulation.returncode})"
                    )
                extracted = subprocess.run(
                    [self.python, str(self.helper), str(dataset), *self.extraction],
                    cwd=work,
                    timeout=30,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if extracted.returncode:
                    raise RuntimeError(extracted.stderr.strip())
                lines = extracted.stdout.splitlines()
                if not lines:
                    raise ValueError("The ADS dataset reader returned an empty result")
                result = json.loads(lines[-1])
                pout, pdc = float(result["output_power_dbm"]), float(result["dc_power_w"])
                if not np.isfinite([pout, pdc]).all() or pdc <= 0:
                    raise ValueError("ADS returned invalid RF or DC power")
                atomic_json(record, result)
                return pout, pdc, ""
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            return np.nan, np.nan, f"{error}\n" + "\n".join(notes[-15:])

    def run(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            rows = list(executor.map(self.run_point, points))
        pout, pdc, messages = zip(*rows, strict=True)
        return np.array(pout), np.array(pdc), list(messages)
