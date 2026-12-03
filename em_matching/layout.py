"""GDSFactory export and KLayout verification of the microstrip fixture."""

from math import isfinite
from pathlib import Path

import klayout.db as db

from .geometry import (
    COPPER_LAYER,
    FEED_MM,
    FEED_WIDTH_MM,
    GROUND_LAYER,
    OUTLINE_LAYER,
    PORT_LAYER,
    Geometry,
)


def export_gdsfactory(geometry: Geometry, path: Path) -> None:
    try:
        import gdsfactory as gf
    except ImportError as error:
        raise RuntimeError(
            "Run with Python 3.12+ and GDSFactory 9.51.0 for the GDSFactory exporter"
        ) from error

    gf.gpdk.PDK.activate()
    component = gf.Component()
    for layer, rectangles in (
        (COPPER_LAYER, geometry.copper),
        (GROUND_LAYER, (geometry.board,)),
        (OUTLINE_LAYER, (geometry.board,)),
    ):
        for rectangle in rectangles:
            x1, y1, x2, y2 = (coordinate * 1000 for coordinate in rectangle)
            component.add_polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], layer=layer)
    for name, x_mm in geometry.reference_planes_mm.items():
        position = (1000 * x_mm, 0)
        component.add_port(
            name=name,
            center=position,
            width=1000 * FEED_WIDTH_MM,
            orientation=180 if name == "P1" else 0,
            port_type="electrical_rf",
            layer=COPPER_LAYER,
        )
        component.add_label(name, position=position, layer=PORT_LAYER)
    path.parent.mkdir(parents=True, exist_ok=True)
    component.write_gds(path)


def read_fixture_gds(path: Path) -> Geometry:
    """Recover geometry from a layout that matches the solver fixture exactly at GDS precision."""
    layout = db.Layout()
    layout.read(str(path))
    top_cells = layout.top_cells()
    if len(top_cells) != 1 or not isfinite(layout.dbu) or not 0 < layout.dbu <= 0.001:
        raise ValueError("Expected one top cell and a database unit no larger than 1 nm")
    cell = top_cells[0]
    required = {COPPER_LAYER, GROUND_LAYER, OUTLINE_LAYER, PORT_LAYER}
    layers = {}
    for index in layout.layer_indices():
        if not cell.begin_shapes_rec(index).at_end():
            layer = layout.get_info(index)
            layers[(layer.layer, layer.datatype)] = index
    if layers.keys() != required:
        raise ValueError(f"Unexpected fixture layers. Expected {sorted(required)}")

    copper, ground, outline = (
        db.Region(cell.begin_shapes_rec(layers[layer]))
        for layer in (COPPER_LAYER, GROUND_LAYER, OUTLINE_LAYER)
    )
    bounds = outline.bbox()
    if bounds.empty():
        raise ValueError("Missing board outline")
    center = bounds.center().x
    cross_section = copper & db.Region(db.Box(center, bounds.bottom, center + 1, bounds.top))
    mm_per_dbu = layout.dbu / 1000
    geometry = Geometry(
        length_mm=round(bounds.width() * mm_per_dbu - 2 * FEED_MM, 9),
        width_mm=round(cross_section.bbox().height() * mm_per_dbu, 9),
    )

    for layer, actual, rectangles in (
        (COPPER_LAYER, copper, geometry.copper),
        (GROUND_LAYER, ground, (geometry.board,)),
        (OUTLINE_LAYER, outline, (geometry.board,)),
    ):
        expected = db.Region(
            [db.DBox(*(value * 1000 for value in box)).to_itype(layout.dbu) for box in rectangles]
        )
        if not (actual ^ expected).is_empty():
            raise ValueError(f"Layer {layer} differs from the supported microstrip fixture")

    expected_marks = sorted(
        (name, db.DPoint(x_mm * 1000, 0).to_itype(layout.dbu).x, 0)
        for name, x_mm in geometry.reference_planes_mm.items()
    )
    marks = []
    for item in cell.begin_shapes_rec(layers[PORT_LAYER]).each():
        shape = item.shape()
        if not shape.is_text():
            raise ValueError("Expected two text markers on the port layer")
        label = shape.text.transformed(item.trans())
        marks.append((label.string, label.x, label.y))
    if sorted(marks) != expected_marks:
        raise ValueError("Port labels do not match the two solver reference planes")
    return geometry
