"""Forces that keep the shape of a molecule."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from verletnbody.forces import Array, Force, Indices, Result

__all__ = ["Angles", "Bonds", "Torsions"]


class Bonded(Force):
    """Force on some groups of particles, each one with the same number of them.

    Parameters
    ----------
    particles
        Particles of each group, with one row per group.
    size
        Number of particles of a group.
    """

    def __init__(self, particles: ArrayLike, size: int) -> None:
        rows = np.asarray(particles, dtype=np.intp).reshape(-1, size)
        if np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0):
            raise ValueError("a particle cannot be twice in the same row")
        self.particles = rows

    def edges(self, positions: Array, box: Array | None) -> list[Array]:
        """Vectors from each particle of a group to the next one."""
        points = positions[self.particles]
        edges = np.diff(points, axis=1)
        if box is not None:
            edges -= box * np.rint(edges / box)
        return list(edges.transpose(1, 0, 2))

    def collect(self, energy: Array, edges: list[Array], slopes: list[Array], count: int) -> Result:
        """Add the forces, from the slope of the energy with each edge."""
        forces = np.zeros((count, edges[0].shape[1]))
        virial = 0.0
        for k, (edge, slope) in enumerate(zip(edges, slopes, strict=True)):
            virial -= float(np.einsum("gk,gk->", edge, slope))
            for axis, column in enumerate(slope.T):
                forces[:, axis] += np.bincount(self.particles[:, k], column, count)
                forces[:, axis] -= np.bincount(self.particles[:, k + 1], column, count)
        return Result(forces, float(np.sum(energy)), virial)


class Bonds(Bonded):
    r"""Springs between pairs of particles, :math:`V = \frac{k}{2} (r - r_0)^2`.

    Parameters
    ----------
    pairs
        Both particles of each bond, with one row per bond.
    stiffness
        Constant :math:`k`: one number, or one per bond.
    length
        Length :math:`r_0` at rest: one number, or one per bond.

    Examples
    --------
    >>> import numpy as np
    >>> bond = Bonds([[0, 1]], stiffness=100.0, length=1.0)
    >>> print(round(bond.evaluate(np.array([[0.0], [1.2]]), np.ones(2), None).energy, 9))
    2.0
    """

    def __init__(self, pairs: ArrayLike, stiffness: ArrayLike, length: ArrayLike) -> None:
        super().__init__(pairs, 2)
        self.stiffness = np.asarray(stiffness, dtype=np.float64)
        self.length = np.asarray(length, dtype=np.float64)

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial."""
        (edge,) = edges = self.edges(positions, box)
        distance = np.sqrt(np.einsum("gk,gk->g", edge, edge))
        stretch = distance - self.length
        slope = (self.stiffness * stretch / distance)[:, None] * edge
        return self.collect(self.stiffness * stretch**2 / 2, edges, [slope], len(positions))


class Angles(Bonded):
    r"""Springs for the angle of three particles, :math:`V = \frac{k}{2} (\theta - \theta_0)^2`.

    Parameters
    ----------
    trios
        The three particles of each angle, with the one of the corner in the middle.
    stiffness
        Constant :math:`k`, in units of energy: one number, or one per angle.
    angle
        Angle :math:`\theta_0` at rest, in radians: one number, or one per angle.
    """

    def __init__(self, trios: ArrayLike, stiffness: ArrayLike, angle: ArrayLike) -> None:
        super().__init__(trios, 3)
        self.stiffness = np.asarray(stiffness, dtype=np.float64)
        self.angle = np.asarray(angle, dtype=np.float64)

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial."""
        first, second = edges = self.edges(positions, box)
        one, other = (np.sqrt(np.einsum("gk,gk->g", edge, edge)) for edge in edges)
        u, v = -first / one[:, None], second / other[:, None]
        cosine = np.clip(np.einsum("gk,gk->g", u, v), -1, 1)
        turn = np.arccos(cosine) - self.angle
        # Three particles in a line have no slope to one side.
        sine = np.maximum(np.sqrt(1 - cosine**2), 1e-8)
        pull = -self.stiffness * turn / sine
        slopes = [
            -(pull / one)[:, None] * (v - cosine[:, None] * u),
            (pull / other)[:, None] * (u - cosine[:, None] * v),
        ]
        return self.collect(self.stiffness * turn**2 / 2, edges, slopes, len(positions))


class Torsions(Bonded):
    r"""Force for the torsion of four particles, :math:`V = \sum_n c_n \cos^n \varphi`.

    The angle :math:`\varphi` is the one between the plane of the first three particles and
    the one of the last three. It is zero if the first and the last ones are on the same side.
    The force also keeps four atoms in a plane, such as the ones of a nitrate ion: the terms
    ``[k, -k]`` are :math:`k (1 - \cos \varphi) \approx k \varphi^2 / 2`.

    Parameters
    ----------
    quartets
        The four particles of each torsion, in order.
    terms
        Constants :math:`c_0, c_1, \dots`, the same for all or with one row per torsion.

    Examples
    --------
    The energy to turn a molecule of butane, in kJ/mol (Ryckaert and Bellemans, 1975). It is
    zero when it is straight, at 180 degrees:

    >>> import numpy as np
    >>> butane = Torsions([[0, 1, 2, 3]], [9.28, -12.16, -13.12, 3.06, 26.24, 31.5])
    >>> flat = np.array([[1.0, 1, 0], [0, 0, 0], [0, 0, 2], [-1, -1, 2]])
    >>> print(round(butane.evaluate(flat, np.ones(4), None).energy, 9))
    0.0
    """

    def __init__(self, quartets: ArrayLike, terms: ArrayLike) -> None:
        super().__init__(quartets, 4)
        self.terms = np.atleast_2d(np.asarray(terms, dtype=np.float64))
        if len(self.terms) not in (1, len(self.particles)):
            raise ValueError(
                f"there are {len(self.particles)} torsions, and {len(self.terms)} rows of terms"
            )

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial."""
        if positions.shape[1] != 3:
            raise ValueError("a torsion needs three dimensions")
        a, b, c = edges = self.edges(positions, box)
        one, other = np.cross(a, b), np.cross(b, c)
        first = np.maximum(np.sqrt(np.einsum("gk,gk->g", one, one)), 1e-300)[:, None]
        second = np.maximum(np.sqrt(np.einsum("gk,gk->g", other, other)), 1e-300)[:, None]
        one, other = one / first, other / second
        cosine = np.einsum("gk,gk->g", one, other)[:, None]
        energy = np.zeros(len(a))
        slope = np.zeros(len(a))
        for term in self.terms.T[::-1]:
            slope = slope * cosine[:, 0] + energy
            energy = energy * cosine[:, 0] + term
        # Slope of the energy with the normal of each plane, and then with each edge.
        p = slope[:, None] * (other - cosine * one) / first
        q = slope[:, None] * (one - cosine * other) / second
        slopes = [np.cross(b, p), np.cross(p, a) + np.cross(c, q), np.cross(q, b)]
        return self.collect(energy, edges, slopes, len(positions))


def shift(particles: Indices, size: int, count: int, start: int = 0) -> Indices:
    """Repeat the rows for several copies of a molecule, one after the other."""
    copies = start + size * np.arange(count)[:, None, None]
    return np.asarray((particles + copies).reshape(-1, particles.shape[1]))
