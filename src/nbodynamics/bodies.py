"""Molecules that move as a whole when the box changes."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from nbodynamics.forces import Array, Indices

__all__ = ["Bodies"]


class Bodies:
    """Particles that are joined, directly or through others.

    Parameters
    ----------
    links
        Pairs of particles that are joined, with one row per pair.
    positions, masses, box
        As in :class:`nbodynamics.Simulation`.
    """

    def __init__(self, links: Indices, positions: Array, masses: Array, box: Array) -> None:
        count = len(positions)
        graph = coo_array((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(count, count))
        self.number, self._body = connected_components(graph, directed=False)
        self._share = masses / np.bincount(self._body, masses)[self._body]
        # The particles of a molecule can be on several sides of the box. From the first one, find
        # in which image of the box each one is.
        self._images = np.zeros_like(positions)
        known = np.zeros(count, dtype=bool)
        known[np.unique(self._body, return_index=True)[1]] = True
        links = np.concatenate([links, links[:, ::-1]])
        across = np.rint((positions[links[:, 0]] - positions[links[:, 1]]) / box)
        while not known.all():
            new = known[links[:, 0]] & ~known[links[:, 1]]
            i, j = links[new].T
            self._images[j] = self._images[i] - across[new]
            known[j] = True

    def scale(self, positions: Array, box: Array, factor: float) -> Array:
        """Move the centre of mass of each molecule, as when the lengths of the box grow."""
        corner = self._images * box
        whole = positions - corner
        centre = np.stack(
            [np.bincount(self._body, self._share * column)[self._body] for column in whole.T],
            axis=1,
        )
        return np.asarray(positions + (factor - 1) * (centre + corner))
