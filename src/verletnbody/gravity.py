"""Gravity between bodies."""

from __future__ import annotations

import numpy as np

from verletnbody.forces import Array, Indices, Pairwise, Result
from verletnbody.tree import add_gravity

__all__ = ["Gravity"]

FEW = 3000  # with less bodies, it is faster to add all the pairs
SAMPLE = 200  # bodies to measure the error of the groups
CHECK = 200  # times that the forces are computed between two measurements
WIDEST = 0.9  # largest size of two groups over the distance between them


class Gravity(Pairwise):
    r"""Newtonian gravity, :math:`V = -G m_i m_j / \sqrt{r^2 + b^2}`.

    Parameters
    ----------
    constant
        Constant :math:`G` in the units of the simulation. :data:`verletnbody.GRAVITY` is
        the one for astronomical units, days and solar masses.
    softening
        Length :math:`b`. It avoids the very strong forces between two particles that pass
        close to each other, when they stand for many bodies.
    light
        Speed of light, to include the main effect of general relativity on an orbit: the
        advance of its closest point. It adds
        :math:`-3 G^2 m_i m_j (m_i + m_j) / (c r)^2` to the energy (Nobili and Roxburgh,
        1986). The orbit turns as it should, but the time to go around it has an error of
        the same size as the effect. :data:`verletnbody.LIGHT` is the value in astronomical
        units per day.
    tolerance
        Error of the forces over their typical value, for many bodies. The bodies that are
        far away are then taken in groups, with a tree of cells (Dehnen, 2002), and the time
        grows almost as the number of bodies. By default all the pairs are added, which is
        exact. With less than 3000 bodies it is also faster, and the tolerance is not used.
        The size of the groups comes from the error of the force on 200 of the bodies, which
        is measured from time to time.
    """

    def __init__(
        self,
        constant: float = 1.0,
        softening: float = 0.0,
        light: float = np.inf,
        tolerance: float | None = None,
    ) -> None:
        super().__init__()
        if tolerance is not None:
            if not 1e-6 <= tolerance <= 1e-2:
                raise ValueError(f"the tolerance must be from 1e-6 to 1e-2, got {tolerance}")
            if np.isfinite(light):
                raise ValueError("the effect of relativity needs the sum over all the pairs")
        self.constant = float(constant)
        self.softening = float(softening)
        self.light = float(light)
        self.tolerance = tolerance
        self._order, self._opening = 4, 0.5
        self._count = self._uses = 0

    def profile(
        self, squares: Array, first: Indices, second: Indices, masses: Array
    ) -> tuple[Array, Array]:
        """Energy, and force over distance, of some pairs."""
        squares = squares + self.softening**2
        one, other = masses[first], masses[second]
        energy = -self.constant * one * other / np.sqrt(squares)
        strength = energy / squares
        if np.isfinite(self.light):
            scale = 3 * (self.constant / self.light) ** 2
            extra = -scale * one * other * (one + other) / squares
            energy += extra
            strength += 2 * extra / squares
        return energy, strength

    def add_all(self, positions: Array, masses: Array) -> Result:
        """Add all the pairs, or the groups of a tree if there are many bodies."""
        count, ndim = positions.shape
        if self.tolerance is None or count < FEW or ndim > 3:
            return super().add_all(positions, masses)
        if self._uses % CHECK == 0 or count != self._count:
            self._uses, self._count = 0, count
            self._open(positions, masses, self.tolerance)
        self._uses += 1
        return self._add_groups(positions, masses)

    def _add_groups(self, positions: Array, masses: Array) -> Result:
        forces, energy, virial = add_gravity(
            positions, masses, self.softening, self._order, self._opening
        )
        return Result(self.constant * forces, self.constant * energy, self.constant * virial)

    def _open(self, positions: Array, masses: Array, tolerance: float) -> None:
        """Choose the size of the groups, from the error of the force on some bodies."""
        self._order = 4 + int(tolerance < 7e-4) + int(tolerance < 7e-5)
        some = np.linspace(0, len(positions) - 1, SAMPLE).astype(np.intp)
        exact = self.add_rows(positions, masses, some).forces / masses[some, None]
        for _ in range(5):
            groups = self._add_groups(positions, masses).forces[some] / masses[some, None]
            error = float(np.linalg.norm(groups - exact) / np.linalg.norm(exact)) / tolerance
            if 0.25 < error < 0.75 or (error < 0.75 and self._opening == WIDEST):
                break
            change = (0.5 / max(error, 1e-3)) ** (1 / self._order)
            self._opening = min(WIDEST, self._opening * change)
