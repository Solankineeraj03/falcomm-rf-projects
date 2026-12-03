"""PyTorch ensemble with held-out load regions and empirical error intervals."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .dataset import load
from .simulators import atomic_json
from .sweep import SPLITS, TARGETS, impedance


def features(points: np.ndarray) -> np.ndarray:
    gamma = points[:, 3] + 1j * points[:, 4]
    normalized_z = impedance(gamma) / 50.0
    normalized_y = 1 / normalized_z
    return np.column_stack(
        (
            points,
            np.abs(gamma) ** 2,
            np.log(normalized_z.real),
            np.log(normalized_y.real),
            normalized_y.imag,
        )
    )


def network(feature_count: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(feature_count, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, 2),
    )


def with_output_power(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.column_stack((values, values[:, 0] + points[:, 1]))


class Surrogate:
    def __init__(self, checkpoint: dict):
        if checkpoint["schema_version"] != 1:
            raise ValueError("Unknown surrogate artifact schema")
        self.metadata = checkpoint["metadata"]
        self._x_mean = np.asarray(checkpoint["x_mean"])
        self._x_scale = np.asarray(checkpoint["x_scale"])
        self._y_mean = np.asarray(checkpoint["y_mean"])
        self._y_scale = np.asarray(checkpoint["y_scale"])
        self._interval_scale = np.asarray(checkpoint["interval_scale"])
        self._uncertainty_floor = np.asarray(checkpoint["uncertainty_floor"])
        self._models = []
        for state in checkpoint["states"]:
            model = network(len(self._x_mean), checkpoint["width"])
            model.load_state_dict(state)
            self._models.append(model.eval())

    @classmethod
    def read(cls, path: Path) -> "Surrogate":
        return cls(torch.load(path, weights_only=True, map_location="cpu"))

    @torch.inference_mode()
    def predict(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = np.atleast_2d(points)
        x = torch.tensor((features(points) - self._x_mean) / self._x_scale, dtype=torch.float32)
        predictions = np.stack([model(x).numpy() for model in self._models])
        predictions = predictions * self._y_scale + self._y_mean
        means = predictions.mean(axis=0)
        spread = predictions.std(axis=0)
        interval = np.maximum(spread, self._uncertainty_floor) * self._interval_scale
        return with_output_power(means, points), spread[:, [0, 1, 0]], interval[:, [0, 1, 0]]


def train(
    dataset: Path,
    model_path: Path,
    report_path: Path,
    epochs: int = 190,
    members: int = 4,
    seed: int = 23,
    threads: int = 1,
) -> dict:
    if epochs < 1 or not 2 <= members <= 12 or not 1 <= threads <= 32:
        raise ValueError("Use positive epochs, 2–12 ensemble members and 1–32 CPU threads")
    torch.set_num_threads(threads)
    x, y, split, meta = load(dataset)
    masks = [split == index for index in range(len(SPLITS))]
    if not all(mask.any() for mask in masks):
        raise ValueError("Every load region partition needs converged data")
    train_set, val_set, calibration_set, test_set = masks
    x_features = features(x)
    x_mean = x_features[train_set].mean(axis=0)
    x_scale = np.maximum(x_features[train_set].std(axis=0), 1e-6)
    y_mean = y[train_set, :2].mean(axis=0)
    y_scale = np.maximum(y[train_set, :2].std(axis=0), 1e-6)
    xt = torch.tensor((x_features - x_mean) / x_scale, dtype=torch.float32)
    yt = torch.tensor((y[:, :2] - y_mean) / y_scale, dtype=torch.float32)
    x_train, y_train = xt[train_set], yt[train_set]
    x_val, y_val = xt[val_set], yt[val_set]
    states, best_epochs = [], []
    width = 64
    for member in range(members):
        member_seed = seed + member
        torch.manual_seed(member_seed)
        generator = torch.Generator().manual_seed(member_seed)
        model = network(x_train.shape[1], width)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-4)
        best = float("inf")
        for epoch in range(epochs):
            model.train()
            for idx in torch.randperm(len(x_train), generator=generator).split(384):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(model(x_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()
            model.eval()
            with torch.inference_mode():
                val_loss = nn.functional.l1_loss(model(x_val), y_val).item()
            if val_loss < best:
                best, best_epoch = val_loss, epoch + 1
                best_state = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
        states.append(best_state)
        best_epochs.append(best_epoch)
        print(f"Ensemble member {member + 1}/{members} selected epoch {best_epoch}", flush=True)

    checkpoint = {
        "schema_version": 1,
        "states": states,
        "width": width,
        "x_mean": x_mean.tolist(),
        "x_scale": x_scale.tolist(),
        "y_mean": y_mean.tolist(),
        "y_scale": y_scale.tolist(),
        "interval_scale": [1.0, 1.0],
        "uncertainty_floor": [0.02, 0.08],
        "metadata": {
            **meta,
            "training": {
                "seed": seed,
                "epoch_limit": epochs,
                "best_epochs": best_epochs,
                "members": members,
                "torch_version": str(torch.__version__),
                "interval_nominal_coverage": 0.90,
            },
        },
    }
    mean_cal, spread_cal, _ = Surrogate(checkpoint).predict(x[calibration_set])
    ratios = np.abs(y[calibration_set, :2] - mean_cal[:, :2]) / np.maximum(
        spread_cal[:, :2], checkpoint["uncertainty_floor"]
    )
    rank = min(1.0, np.ceil((len(ratios) + 1) * 0.90) / len(ratios))
    checkpoint["interval_scale"] = np.quantile(ratios, rank, axis=0, method="higher").tolist()

    test_x, test_y = x[test_set], y[test_set]
    test_pred, _, interval = Surrogate(checkpoint).predict(test_x)
    absolute_error = np.abs(test_pred - test_y)
    limits = np.array([meta["domain"][name] for name in meta["inputs"][:3]])
    scale = np.r_[limits[:, 1] - limits[:, 0], [meta["domain"]["gamma_max"]] * 2]
    indices = cKDTree(x[train_set] / scale).query(test_x / scale)[1]
    nearest = with_output_power(y[train_set][indices, :2], test_x)
    metrics = {
        **checkpoint["metadata"],
        "test_mae": dict(zip(TARGETS, absolute_error.mean(axis=0).tolist(), strict=True)),
        "test_rmse": dict(
            zip(TARGETS, ((absolute_error**2).mean(axis=0) ** 0.5).tolist(), strict=True)
        ),
        "test_interval_coverage": dict(
            zip(TARGETS, (absolute_error <= interval).mean(axis=0).tolist(), strict=True)
        ),
        "nearest_neighbor_test_mae": dict(
            zip(TARGETS, np.abs(nearest - test_y).mean(axis=0).tolist(), strict=True)
        ),
        "resume_targets": {"gain_db_mae": 0.6, "pae_percentage_point_mae": 2.1},
        "numerical_thresholds_met": bool(
            absolute_error[:, 0].mean() <= 0.6 and absolute_error[:, 1].mean() <= 2.1
        ),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(model_path)
    finally:
        temp_path.unlink(missing_ok=True)
    atomic_json(report_path, metrics)
    return metrics
