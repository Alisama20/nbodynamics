"""Distances that do not change."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from nbodynamics.forces import Array

__all__ = ["Rigid"]

TOLERANCE = 1e-12  # relative error of the squares of the distances


class Rigid:
    """Pairs of particles whose distance does not change.

    The pairs that share a particle are solved together, with a small system of equations for
    each molecule. The molecules with the same number of pairs go in the same operation.

    Parameters
    ----------
    pairs
        Both particles of each distance, with one row per distance.
    positions, masses, box
        As in :class:`nbodynamics.Simulation`. The distances are the ones of the positions.
    """

    def __init__(
        self, pairs: ArrayLike, positions: Array, masses: Array, box: Array | None
    ) -> None:
        rows = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
        if np.any(rows[:, 0] == rows[:, 1]):
            raise ValueError("a rigid distance needs two different particles")
        rows = np.unique(np.sort(rows, axis=1), axis=0)
        count = len(positions)
        links = coo_array((np.ones(len(rows)), (rows[:, 0], rows[:, 1])), shape=(count, count))
        molecule = connected_components(links, directed=False)[1][rows[:, 0]]
        rows = rows[np.argsort(molecule, kind="stable")]
        sizes = np.unique(molecule, return_counts=True)[1]
        size = np.repeat(sizes, sizes)
        rows = rows[np.argsort(size, kind="stable")]
        self.pairs = rows
        self._first, self._second = rows.T
        self._count, self._inverse = count, 1 / masses
        # Pairs of each block of molecules, and how much the force of one pair moves another.
        self._blocks: list[tuple[slice, Array]] = []
        start = 0
        for each, molecules in zip(*np.unique(sizes, return_counts=True), strict=True):
            block = slice(start, start + int(each * molecules))
            i, j = (side[block].reshape(-1, each) for side in (self._first, self._second))
            couple = np.zeros((len(i), each, each))
            for one, sign in ((i, 1), (j, -1)):
                for other, opposite in ((i, 1), (j, -1)):
                    same = one[:, :, None] == other[:, None]
                    couple += sign * opposite * same * self._inverse[one][:, :, None]
            self._blocks.append((block, couple))
            start = block.stop
        # The two particles can be on both sides of the box, but they always move together.
        self._images = np.zeros((len(rows), positions.shape[1]))
        if box is not None:
            apart = positions[self._first] - positions[self._second]
            self._images = np.rint(apart / box)
        self.fit(box)
        separation = self._separation(positions)
        self.squares = np.einsum("pk,pk->p", separation, separation)
        if not np.all(self.squares > 0):
            raise ValueError("two particles with a rigid distance are at the same point")
        for block, couple in self._blocks:
            if np.any(np.linalg.cond(self._matrix(separation, separation, block, couple)) > 1e8):
                raise ValueError(
                    "there are more rigid distances than a molecule needs. Three atoms in a "
                    "line, or four in a plane, cannot have all of them"
                )

    def __len__(self) -> int:
        return len(self._first)

    def fit(self, box: Array | None) -> None:
        """Take the lengths of a box that has changed."""
        self._shift = 0.0 if box is None else box * self._images

    def _separation(self, positions: Array) -> Array:
        return np.asarray(positions[self._first] - positions[self._second] - self._shift)

    def _matrix(self, now: Array, before: Array, block: slice, couple: Array) -> Array:
        shape = (*couple.shape[:2], -1)
        one, other = now[block].reshape(shape), before[block].reshape(shape)
        return np.asarray(couple * (one @ other.transpose(0, 2, 1)))

    def _solve(self, now: Array, before: Array, values: Array) -> Array:
        """Force of each pair, along its old direction, that changes some products."""
        result = np.empty_like(values)
        for block, couple in self._blocks:
            matrix = self._matrix(now, before, block, couple)
            result[block] = np.linalg.solve(
                matrix, values[block].reshape(*couple.shape[:2], 1)
            ).ravel()
        return result

    def _add(self, vectors: Array, pushes: Array, separation: Array) -> None:
        """Change the vectors of the particles with the force of each pair."""
        for axis, column in enumerate(separation.T):
            push = pushes * column
            change = np.bincount(self._first, push, self._count)
            change -= np.bincount(self._second, push, self._count)
            vectors[:, axis] += self._inverse * change

    def move(self, before: Array, after: Array) -> None:
        """Correct the positions after a step, with forces along the pairs before it."""
        old = self._separation(before)
        for _ in range(50):
            new = self._separation(after)
            error = self.squares - np.einsum("pk,pk->p", new, new)
            if np.max(np.abs(error / self.squares), initial=0) < TOLERANCE:
                return
            self._add(after, self._solve(new, old, error / 2), old)
        raise FloatingPointError("the rigid distances are not possible: use a shorter step")

    def project(self, positions: Array, velocities: Array) -> None:
        """Take out the part of the velocities that changes the distances."""
        apart = self._separation(positions)
        closing = velocities[self._first] - velocities[self._second]
        speed = np.einsum("pk,pk->p", apart, closing)
        self._add(velocities, self._solve(apart, apart, -speed), apart)

    def hold(self, positions: Array, velocities: Array, pulls: Array, step: float) -> float:
        """Add to the accelerations the ones that keep the distances, and return their virial.

        The square of each velocity is the mean of the ones in the middle of the step before and
        of the next one. With it, a molecule that only turns makes no pressure.
        """
        apart = self._separation(positions)
        turning = velocities[self._first] - velocities[self._second]
        change = np.einsum("pk,pk->p", apart, pulls[self._first] - pulls[self._second])
        change += np.einsum("pk,pk->p", turning, turning)
        free, push, relative = pulls.copy(), change, np.zeros_like(apart)
        for _ in range(5):
            middle = step**2 / 4 * np.einsum("pk,pk->p", relative, relative)
            push = self._solve(apart, apart, -change - middle)
            pulls[:] = free
            self._add(pulls, push, apart)
            relative = pulls[self._first] - pulls[self._second]
        return float(push @ self.squares)
