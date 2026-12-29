"""Positions of the particles of a crystal."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from nbodynamics.forces import Array, Indices

__all__ = ["Crystal", "crystal"]

_FACES = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
_EIGHTHS = np.stack(np.meshgrid(*[[0.25, 0.75]] * 3), axis=-1).reshape(-1, 3)
# Positions of each kind of particle in a cube of side one.
_CELLS = {
    "simple cubic": [np.zeros((1, 3))],
    "bcc": [np.array([[0, 0, 0], [0.5, 0.5, 0.5]])],
    "fcc": [_FACES],
    "diamond": [np.concatenate([_FACES, _FACES + 0.25])],
    "rock salt": [_FACES, _FACES + 0.5],
    "cesium chloride": [np.zeros((1, 3)), np.full((1, 3), 0.5)],
    "zinc blende": [_FACES, _FACES + 0.25],
    "fluorite": [_FACES, _EIGHTHS],
}


class Crystal(NamedTuple):
    """Particles of a crystal: their positions, the kind of each one, and the periodic box."""

    positions: Array
    kinds: Indices
    box: Array


def crystal(name: str, cells: ArrayLike, spacing: float) -> Crystal:
    """Make a cubic crystal.

    Parameters
    ----------
    name
        ``"simple cubic"``, ``"bcc"``, ``"fcc"`` or ``"diamond"``, with one kind of particle,
        or ``"rock salt"``, ``"cesium chloride"``, ``"zinc blende"`` or ``"fluorite"``, with
        two kinds.
    cells
        Number of cubes along each axis: one number, or three.
    spacing
        Side of each cube.

    Returns
    -------
    Crystal
        The positions, the kind of each particle (0 or 1), and the lengths of the box.

    Examples
    --------
    >>> gold = crystal("fcc", cells=5, spacing=4.08)
    >>> gold.positions.shape
    (500, 3)
    """
    if name not in _CELLS:
        raise ValueError(f"the crystal must be one of {', '.join(_CELLS)}, got {name!r}")
    shape = np.array(np.broadcast_to(cells, 3), dtype=np.intp)
    if not np.all(shape > 0):
        raise ValueError(f"cells must be positive, got {cells!r}")
    corners = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    cell = np.concatenate(_CELLS[name])
    kinds = np.concatenate([np.full(len(part), k) for k, part in enumerate(_CELLS[name])])
    positions = spacing * (corners.reshape(-1, 1, 3) + cell % 1).reshape(-1, 3)
    return Crystal(positions, np.tile(kinds, int(shape.prod())), spacing * shape.astype(np.float64))
