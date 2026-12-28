"""Forces between particles and forces from outside."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

__all__ = ["External", "Gravity", "LennardJones", "Pair"]

Array = NDArray[np.float64]
Indices = NDArray[np.intp]


class Result(NamedTuple):
    """Force on each particle, potential energy and virial of some positions."""

    forces: Array
    energy: float
    virial: float


class Force(ABC):
    """Something that pushes the particles."""

    @abstractmethod
    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial.

        Parameters
        ----------
        positions
            Positions, with one row per particle.
        masses
            Mass of each particle.
        box
            Length of the periodic box along each axis, or None if it is open.
        """


class Neighbours:
    """Pairs of particles that are close to each other.

    The list includes a margin. It is valid until a particle has moved by half of it.
    """

    def __init__(self) -> None:
        self._pairs: tuple[Indices, Indices] | None = None
        self._reference: Array | None = None
        self._box: Array | None = None
        self._reach = 0.0

    def find(self, positions: Array, box: Array | None, reach: float) -> tuple[Indices, Indices]:
        """Pairs that can be closer than a distance."""
        margin = 0.1 * reach
        known = self._reference
        if (
            self._pairs is not None
            and known is not None
            and known.shape == positions.shape
            and reach == self._reach
        ):
            same = box is self._box or np.array_equal(box, self._box)  # type: ignore[arg-type]
            moved = np.einsum("pk,pk->p", positions - known, positions - known).max(initial=0)
            if same and moved < (margin / 2) ** 2:
                return self._pairs
        far = reach + margin
        if box is None:
            tree = cKDTree(positions)
        else:
            far = min(far, float(box.min()) / 2)
            wrapped = positions % box
            tree = cKDTree(np.where(wrapped < box, wrapped, 0), boxsize=box)
        pairs = tree.query_pairs(far, output_type="ndarray")
        pairs = pairs[np.argsort(pairs[:, 0], kind="stable")]  # in order, memory is faster
        self._pairs = pairs[:, 0].copy(), pairs[:, 1].copy()
        # If the margin did not fit in the box, the list is valid only for these positions.
        self._reference = positions.copy() if far >= reach + margin else None
        self._box, self._reach = box, reach
        return self._pairs


class Pairwise(Force):
    """Force along the line between two particles, which depends on their distance."""

    def __init__(self, cutoff: float = np.inf) -> None:
        if not cutoff > 0:
            raise ValueError(f"the cutoff must be positive, got {cutoff}")
        self.cutoff = float(cutoff)
        self._neighbours = Neighbours()

    @abstractmethod
    def profile(
        self, squares: Array, first: Indices, second: Indices, masses: Array
    ) -> tuple[Array, Array]:
        """Energy, and force over distance, of some pairs.

        The arguments are the squares of the distances, the indices of both particles, and the
        masses of all of them.
        """

    def prepare(self, positions: Array, box: Array | None) -> float:
        """Get ready for some positions, and return the distance from which there is no force."""
        return self.cutoff

    def beyond(self, positions: Array, masses: Array, box: Array | None) -> Result | None:
        """Part of the force that is not a sum over the near pairs, if there is one."""
        return None

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces, the potential energy and the virial."""
        return add_forces([self], self._neighbours, positions, masses, box)

    def _add_all(self, positions: Array, masses: Array) -> Result:
        """Add all the pairs, by blocks of rows that fit in the cache."""
        count, ndim = positions.shape
        everyone = np.arange(count)
        forces = np.empty_like(positions)
        energy = virial = 0.0
        rows = max(1, 2**14 // count)
        for start in range(0, count, rows):
            block = everyone[start : start + rows]
            separation = [positions[block, k, None] - positions[:, k] for k in range(ndim)]
            squares = np.sum([column * column for column in separation], axis=0)
            itself = block - start, block
            squares[itself] = 1.0
            values, strength = self.profile(squares, block[:, None], everyone, masses)
            values[itself] = strength[itself] = 0.0
            for k, column in enumerate(separation):
                forces[block, k] = np.einsum("ij,ij->i", strength, column)
            energy += float(np.sum(values)) / 2
            virial += float(np.sum(strength * squares)) / 2
        return Result(forces, energy, virial)


def add_forces(
    forces: Sequence[Force],
    neighbours: Neighbours,
    positions: Array,
    masses: Array,
    box: Array | None,
) -> Result:
    """Add several forces. The ones with a cutoff share the distances between the particles."""
    near: list[tuple[Pairwise, float]] = []
    parts: list[Result | None] = []
    for force in forces:
        if not isinstance(force, Pairwise):
            parts.append(force.evaluate(positions, masses, box))
            continue
        reach = force.prepare(positions, box)
        if box is not None and reach > box.min() / 2:
            raise ValueError(
                f"the cutoff {reach:g} is more than half of the box, {box.min() / 2:g}"
            )
        parts.append(force.beyond(positions, masses, box))
        if np.isfinite(reach):
            near.append((force, reach))
        else:
            parts.append(force._add_all(positions, masses))
    if near:
        parts.append(_add_near(near, neighbours, positions, masses, box))
    total, energy, virial = np.zeros_like(positions), 0.0, 0.0
    for part in parts:
        if part is not None:
            total += part.forces
            energy += part.energy
            virial += part.virial
    return Result(total, energy, virial)


def _add_near(
    forces: list[tuple[Pairwise, float]],
    neighbours: Neighbours,
    positions: Array,
    masses: Array,
    box: Array | None,
) -> Result:
    longest = max(reach for _, reach in forces)
    i, j = neighbours.find(positions, box, longest)
    count, ndim = positions.shape
    # One coordinate at a time is faster than arrays with several columns.
    separation = [positions[:, k].take(i) - positions[:, k].take(j) for k in range(ndim)]
    if box is not None:
        for column, length in zip(separation, box, strict=True):
            column -= length * np.rint(column / length)
    squares = np.sum([column * column for column in separation], axis=0)
    near = np.flatnonzero(squares < longest**2)
    i, j, squares = i.take(near), j.take(near), squares.take(near)
    energy, strength = 0.0, np.zeros(len(squares))
    for force, reach in forces:
        if reach == longest:
            values, push = force.profile(squares, i, j, masses)
            strength += push
        else:
            part = np.flatnonzero(squares < reach**2)
            values, push = force.profile(squares.take(part), i.take(part), j.take(part), masses)
            strength[part] += push
        energy += float(np.sum(values))
    total = np.empty_like(positions)
    for k, column in enumerate(separation):
        push = strength * column.take(near)
        total[:, k] = np.bincount(i, push, count) - np.bincount(j, push, count)
    return Result(total, energy, float(strength @ squares))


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
    """

    def __init__(
        self, constant: float = 1.0, softening: float = 0.0, light: float = np.inf
    ) -> None:
        super().__init__()
        self.constant = float(constant)
        self.softening = float(softening)
        self.light = float(light)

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


class Shifted(Pairwise):
    """Potential that is moved so that it is zero at the cutoff, for one or several kinds.

    Parameters
    ----------
    kinds
        Kind of each particle: 0, 1... None if all of them are the same.
    number
        Number of kinds.
    cutoff
        Distance from which there is no force.
    smooth
        If true, the force is also zero at the cutoff.
    """

    def __init__(self, kinds: Indices | None, number: int, cutoff: float, smooth: bool) -> None:
        super().__init__(cutoff)
        self.smooth = smooth
        self._kinds = kinds
        self._number = number
        self._level = self._slope = np.zeros(number**2)
        if np.isfinite(self.cutoff):
            every = np.arange(number**2)
            energy, strength = self.bare(np.full(number**2, self.cutoff**2), every)
            self._level = energy
            if smooth:
                self._slope = strength * self.cutoff

    @abstractmethod
    def bare(self, squares: Array, pair: Indices | int) -> tuple[Array, Array]:
        """Energy, and force over distance, before the potential is moved.

        The second argument is the place of each pair of kinds in the tables of parameters:
        the first kind times the number of kinds, plus the second one.
        """

    def prepare(self, positions: Array, box: Array | None) -> float:
        """Check the number of particles."""
        check_count(self._kinds, positions)
        return self.cutoff

    def profile(
        self, squares: Array, first: Indices, second: Indices, masses: Array
    ) -> tuple[Array, Array]:
        """Energy, and force over distance, of some pairs."""
        pair: Indices | int = 0
        if self._kinds is not None:
            pair = self._kinds[first] * self._number + self._kinds[second]
        energy, strength = self.bare(squares, pair)
        energy = energy - self._level.take(pair)
        if self.smooth and np.isfinite(self.cutoff):
            distance = np.sqrt(squares)
            slope = self._slope.take(pair)
            energy += slope * (distance - self.cutoff)
            strength = strength - slope / distance
        return energy, strength

    def tail(self, density: float) -> tuple[float, float]:
        """Mean effect of what the cutoff leaves out, for a uniform fluid in three dimensions.

        Only for ``smooth=False``. The energy also takes out the constant that was added to
        each pair.

        Parameters
        ----------
        density
            Number of particles over volume.

        Returns
        -------
        energy : float
            Energy per particle, to add to the one of the simulation.
        pressure : float
            Pressure to add.
        """
        fractions = np.ones(1)
        if self._kinds is not None:
            fractions = np.bincount(self._kinds, minlength=self._number) / len(self._kinds)
        # The integral goes to infinity: with s = cutoff / r, it is from 0 to 1.
        nodes, weights = np.polynomial.legendre.leggauss(60)
        inverse, weights = (nodes + 1) / 2, weights / 2
        distance = self.cutoff / inverse
        weights = weights * distance**2 * self.cutoff / inverse**2
        energy = pressure = 0.0
        for pair, share in enumerate(np.outer(fractions, fractions).ravel()):
            values, strength = self.bare(distance**2, pair)
            inside = self.cutoff**3 / 3 * float(self._level[pair])
            energy += share * 2 * np.pi * density * (float(weights @ values) + inside)
            push = float(weights @ (strength * distance**2))
            pressure += share * 2 / 3 * np.pi * density**2 * push
        return energy, pressure


class LennardJones(Shifted):
    r"""Lennard-Jones potential, :math:`4\varepsilon[(\sigma/r)^{12} - (\sigma/r)^6]`.

    It is the one of neutral atoms: they repel each other when they touch, and attract each
    other weakly when they are apart. For ions, add :class:`Coulomb`.

    Parameters
    ----------
    epsilon
        Depth of the well: one number, or one per particle. For two different particles it is
        the geometric mean.
    sigma
        Distance where the energy is zero: one number, or one per particle. For two different
        particles it is the mean.
    cutoff
        Distance from which there is no force, in the same units as ``sigma``. By default,
        2.5 times the largest ``sigma``.
    smooth
        If true, a line is added to the potential so that its value and the force are zero
        at the cutoff. If false, only a constant is added: the force jumps at the cutoff, and
        the energy is not conserved so well.
    """

    def __init__(
        self,
        epsilon: ArrayLike = 1.0,
        sigma: ArrayLike = 1.0,
        cutoff: float | None = None,
        smooth: bool = True,
    ) -> None:
        self.epsilon = np.asarray(epsilon, dtype=np.float64)
        self.sigma = np.asarray(sigma, dtype=np.float64)
        kinds = None
        table = np.array([[self.epsilon, self.sigma]], dtype=object)
        if self.epsilon.ndim or self.sigma.ndim:
            each = np.stack(np.broadcast_arrays(self.epsilon, self.sigma), axis=1)
            table, kinds = np.unique(each, axis=0, return_inverse=True)
            kinds = kinds.reshape(-1)
        depth, size = table.astype(np.float64).T
        self._depth = np.sqrt(np.outer(depth, depth)).ravel()
        self._size = (np.add.outer(size, size) / 2).ravel() ** 2
        longest = 2.5 * float(size.max()) if cutoff is None else cutoff
        super().__init__(kinds, len(depth), longest, smooth)

    def bare(self, squares: Array, pair: Indices | int) -> tuple[Array, Array]:
        """Energy, and force over distance, before the potential is moved."""
        inverse = 1 / squares
        sixth = (self._size.take(pair) * inverse) ** 3
        scale = 4 * self._depth.take(pair) * sixth
        return scale * (sixth - 1), 6 * scale * (2 * sixth - 1) * inverse


class Pair(Pairwise):
    """Force between particles from a function of the distance.

    Parameters
    ----------
    function
        Function of an array of distances. It returns the energy of each pair, and the force
        on each one, which is positive if they repel each other.
    cutoff
        Distance from which there is no force. By default there is none.
    kinds
        Kind of each particle: 0, 1... If they are given, the function takes two more arrays,
        with the kinds of both particles of each pair.

    Examples
    --------
    Springs between all the particles:

    >>> import numpy as np
    >>> springs = Pair(lambda r: (r**2 / 2, -r))
    >>> springs.evaluate(np.array([[0.0], [3.0]]), np.ones(2), None).energy
    4.5

    The same, with springs that are stiffer between two particles of different kinds:

    >>> stiffness = np.array([[1, 2], [2, 1]])
    >>> springs = Pair(
    ...     lambda r, a, b: (stiffness[a, b] * r**2 / 2, -stiffness[a, b] * r), kinds=[0, 1]
    ... )
    >>> springs.evaluate(np.array([[0.0], [3.0]]), np.ones(2), None).energy
    9.0
    """

    def __init__(
        self,
        function: Callable[..., tuple[Array, Array]],
        cutoff: float = np.inf,
        kinds: ArrayLike | None = None,
    ) -> None:
        super().__init__(cutoff)
        self.function = function
        self.kinds = None if kinds is None else np.asarray(kinds, dtype=np.intp)

    def prepare(self, positions: Array, box: Array | None) -> float:
        """Check the number of particles."""
        check_count(self.kinds, positions)
        return self.cutoff

    def profile(
        self, squares: Array, first: Indices, second: Indices, masses: Array
    ) -> tuple[Array, Array]:
        """Energy, and force over distance, of some pairs."""
        distance = np.sqrt(squares)
        kinds = () if self.kinds is None else (self.kinds[first], self.kinds[second])
        energy, force = self.function(distance, *kinds)
        return np.asarray(energy), np.asarray(force) / distance


def check_count(values: Array | Indices | None, positions: Array) -> None:
    """Raise an error if there is not one value per particle."""
    if values is not None and len(values) != len(positions):
        raise ValueError(
            f"the force is for {len(values)} particles, and there are {len(positions)}"
        )


class External(Force):
    """Force that depends only on the position of each particle, like a trap or a fixed star.

    Parameters
    ----------
    function
        Function of the positions, with one row per particle. It returns the energy of each
        particle, and the force on each one with the shape of the positions.
    """

    def __init__(self, function: Callable[[Array], tuple[Array, Array]]) -> None:
        self.function = function

    def evaluate(self, positions: Array, masses: Array, box: Array | None) -> Result:
        """Compute the forces and the potential energy. The virial is zero."""
        if box is not None:
            positions = positions % box
        energy, forces = self.function(positions)
        return Result(np.asarray(forces, dtype=np.float64), float(np.sum(energy)), 0.0)
