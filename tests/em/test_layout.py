from pathlib import Path

import klayout.db as db
import pytest

from em_matching.geometry import COPPER_LAYER, PORT_LAYER, Geometry, export_gds
from em_matching.layout import export_gdsfactory, read_fixture_gds


@pytest.mark.parametrize("width_mm", [0.85, 1.76, 3.15])
def test_recovers_geometry_for_narrow_equal_and_wide_sections(tmp_path, width_mm):
    geometry = Geometry(9.23, width_mm)
    path = tmp_path / "fixture.gds"
    export_gds(geometry, path)
    assert read_fixture_gds(path) == geometry


@pytest.mark.parametrize("layer", [COPPER_LAYER, PORT_LAYER])
def test_rejects_unmodeled_layout_edits(tmp_path, layer):
    path = tmp_path / "fixture.gds"
    export_gds(Geometry(9, 3.15), path)
    layout = db.Layout()
    layout.read(str(path))
    shapes = layout.top_cell().shapes(layout.layer(*layer))
    if layer == COPPER_LAYER:
        shapes.insert(db.DBox(1000, 0, 2000, 2000))
    else:
        shapes.clear()
        shapes.insert(db.DText("P1", -3900, 0))
        shapes.insert(db.DText("P2", 13000, 0))
    layout.write(str(path))
    with pytest.raises(ValueError, match=r"Layer|Port labels"):
        read_fixture_gds(path)


def test_bundled_layout_matches_fullwave_fixture():
    assert read_fixture_gds(Path("em_matching/results/recommended.gds")) == Geometry(9, 3.15)


def test_gdsfactory_port_metadata_and_klayout_handoff(tmp_path):
    gf = pytest.importorskip("gdsfactory")
    geometry = Geometry(9, 3.15)
    path = tmp_path / "fixture.gds"
    export_gdsfactory(geometry, path)
    assert read_fixture_gds(path) == geometry
    recovered = gf.import_gds(path)
    for name, x_mm in geometry.reference_planes_mm.items():
        port = recovered.ports[name]
        assert tuple(port.center) == (1000 * x_mm, 0)
        assert port.port_type == "electrical_rf"
        assert port.orientation == (180 if name == "P1" else 0)
        assert port.width == pytest.approx(1760)
