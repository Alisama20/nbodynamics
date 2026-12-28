import numpy as np
import pytest

from verletnbody import crystal

# Ions in a cube, and number and distance of the closest neighbours, for a cube of side one.
CELLS = {
    "simple cubic": (1, 6, 1.0),
    "bcc": (2, 8, np.sqrt(3) / 2),
    "fcc": (4, 12, np.sqrt(2) / 2),
    "diamond": (8, 4, np.sqrt(3) / 4),
    "rock salt": (8, 6, 1 / 2),
    "cesium chloride": (2, 8, np.sqrt(3) / 2),
    "zinc blende": (8, 4, np.sqrt(3) / 4),
    "fluorite": (12, 8, np.sqrt(3) / 4),
}


@pytest.mark.parametrize("name", CELLS)
def test_closest_neighbours(name):
    number, neighbours, distance = CELLS[name]
    solid = crystal(name, (3, 4, 3), 2.0)
    assert solid.positions.shape == (36 * number, 3)
    np.testing.assert_array_equal(solid.box, [6, 8, 6])
    apart = solid.positions[1:] - solid.positions[0]
    apart -= solid.box * np.round(apart / solid.box)
    r = np.linalg.norm(apart, axis=1)
    near = r < 1.001 * r.min()
    assert r.min() == pytest.approx(2 * distance)
    assert near.sum() == neighbours
    if solid.kinds.any():
        assert np.all(solid.kinds[1:][near] == 1)
        assert solid.kinds[0] == 0


def test_wrong_crystal():
    with pytest.raises(ValueError, match="must be one of simple cubic"):
        crystal("salt", 2, 1.0)
    with pytest.raises(ValueError, match="cells must be positive"):
        crystal("fcc", 0, 1.0)
