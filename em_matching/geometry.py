"""Shared microstrip geometry in millimeters for the solver and GDS export."""

from dataclasses import dataclass
from math import isfinite, log
from pathlib import Path

C0 = 299_792_458.0
EPSILON_0 = 8.8541878128e-12
EPSILON_R = 3.66
HEIGHT_MM = 0.8
LOSS_TANGENT = 0.0037
FEED_MM = 14.0
PROBE_SHIFT_MM = 10.0
BOARD_HALF_WIDTH_MM = 9.0
Z0_OHM = 50.0
COPPER_LAYER = (1, 0)
GROUND_LAYER = (2, 0)
OUTLINE_LAYER = (10, 0)
PORT_LAYER = (20, 0)


def microstrip(width_mm: float) -> tuple[float, float]:
    """Quasi-static impedance and effective permittivity for a thin strip."""
    ratio = width_mm / HEIGHT_MM
    epsilon = (EPSILON_R + 1) / 2 + (EPSILON_R - 1) / 2 * (
        (1 + 12 / ratio) ** -0.5 + 0.04 * max(1 - ratio, 0) ** 2
    )
    if ratio < 1:
        impedance = 60 / epsilon**0.5 * log(8 / ratio + ratio / 4)
    else:
        impedance = (
            120 * 3.141592653589793 / (epsilon**0.5 * (ratio + 1.393 + 0.667 * log(ratio + 1.444)))
        )
    return impedance, epsilon


FEED_WIDTH_MM = 1.76


@dataclass(frozen=True, order=True)
class Geometry:
    length_mm: float
    width_mm: float

    def __post_init__(self):
        if not all(isfinite(value) for value in (self.length_mm, self.width_mm)):
            raise ValueError("Geometry dimensions must be finite")
        if not 5 <= self.length_mm <= 45 or not 0.5 <= self.width_mm <= 8:
            raise ValueError("Use a length of 5–45 mm and a width of 0.5–8 mm")

    @property
    def copper(self) -> tuple[tuple[float, float, float, float], ...]:
        feed = FEED_WIDTH_MM / 2
        strip = self.width_mm / 2
        return (
            (-FEED_MM, -feed, 0, feed),
            (0, -strip, self.length_mm, strip),
            (self.length_mm, -feed, self.length_mm + FEED_MM, feed),
        )

    @property
    def board(self) -> tuple[float, float, float, float]:
        return (
            -FEED_MM,
            -BOARD_HALF_WIDTH_MM,
            self.length_mm + FEED_MM,
            BOARD_HALF_WIDTH_MM,
        )

    @property
    def reference_planes_mm(self) -> dict[str, float]:
        left = -FEED_MM + PROBE_SHIFT_MM
        return {"P1": left, "P2": self.length_mm - left}


def export_gds(geometry: Geometry, path: Path) -> None:
    import klayout.db as db

    layout = db.Layout()
    layout.dbu = 0.001  # µm per database unit
    cell = layout.create_cell("MICROSTRIP_TRANSFORMER")
    top = layout.layer(*COPPER_LAYER)
    ground = layout.layer(*GROUND_LAYER)
    outline = layout.layer(*OUTLINE_LAYER)
    ports = layout.layer(*PORT_LAYER)

    for rectangle in geometry.copper:
        cell.shapes(top).insert(db.DBox(*(value * 1_000 for value in rectangle)))
    board = db.DBox(*(value * 1_000 for value in geometry.board))
    cell.shapes(ground).insert(board)
    cell.shapes(outline).insert(board)
    for label, x_mm in geometry.reference_planes_mm.items():
        cell.shapes(ports).insert(db.DText(label, x_mm * 1_000, 0))

    path.parent.mkdir(parents=True, exist_ok=True)
    layout.write(str(path))
