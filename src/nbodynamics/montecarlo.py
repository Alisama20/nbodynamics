"""Pressure and densities at which a liquid boils, with the method of Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.special import expit, logsumexp

from nbodynamics.forces import Array, Indices
from nbodynamics.molecules import GRAM, MOLECULES, Molecule, places

__all__ = ["Boiling", "boiling"]

# Groups of energies of the molecules that enter and leave, in units of the temperature.
_LEAST, _WIDTH, _GROUPS = -60.0, 0.2, 500
_BOXES = 64
_BLOCKS = 10


@dataclass(frozen=True)
class Boiling:
    """A liquid and its vapour in equilibrium, at one temperature.

    Attributes
    ----------
    pressure
        Vapour pressure, in eV/Å³. Divide it by :data:`BAR` to have bars.
    vapour, liquid
        Density of each one, in g/cm³.
    heat
        Heat to boil one molecule at that pressure, in eV.
    error
        Standard error of each value, as another :class:`Boiling`, or None.
    """

    pressure: float
    vapour: float
    liquid: float
    heat: float
    error: Boiling | None = None


def boiling(
    molecule: str | Molecule,
    temperature: float,
    density: float,
    *,
    molecules: int = 240,
    sweeps: int = 200,
    cutoff: float | None = None,
    seed: int | None = None,
) -> Boiling:
    """Find the pressure at which a liquid boils, and the densities of the liquid and the vapour.

    It has 64 boxes of the same size, from an empty one to a full one, whose molecules move,
    turn, enter and leave at random. The energies of the ones that enter and leave say how
    likely each number of molecules is at any pressure. At the vapour pressure, the box is as
    likely to have liquid as vapour.

    Parameters
    ----------
    molecule
        A :class:`Molecule`, or a name of :data:`MOLECULES`. It is rigid, and without charges.
    temperature
        Temperature :math:`k_B T`, in eV, below the critical one.
    density
        Density of the full box, in g/cm³. Take one 6 to 10 % above the one of the liquid.
    molecules
        Number of molecules of the full box.
    sweeps
        Moves of each molecule of the full box. The errors go down with its square root.
    cutoff
        Distance from which the atoms do not act on each other, but on average. By default it is
        three times the size of the largest atom, or less in a small box.
    seed
        Seed of the random numbers.

    Returns
    -------
    Boiling
        The pressure, both densities and the heat, with their errors.

    Raises
    ------
    ValueError
        If the liquid does not boil at that temperature, or it does not fit in the full box.

    Examples
    --------
    The boiling point of methane is 111.7 K at one atmosphere:

    >>> from nbodynamics import BAR, BOLTZMANN
    >>> methane = boiling("methane", 111.7 * BOLTZMANN, 0.46, seed=1)  # doctest: +SKIP
    >>> methane.pressure / BAR  # doctest: +SKIP
    1.0
    """
    if isinstance(molecule, str):
        if molecule not in MOLECULES:
            raise ValueError(
                f"the molecule must be one of {', '.join(MOLECULES)}, got {molecule!r}"
            )
        molecule = MOLECULES[molecule]
    if np.any(molecule.charges):
        raise ValueError("the molecule cannot have charges")
    if not (temperature > 0 and density > 0):
        raise ValueError("the temperature and the density must be positive")
    if molecules < 50 or sweeps < _BLOCKS:
        raise ValueError(f"it needs 50 molecules and {_BLOCKS} sweeps, or more")
    mass = float(np.sum(molecule.masses))
    side = float(np.cbrt(molecules * mass / (density * GRAM)))
    boxes = Boxes(molecule, temperature, side, molecules, _BOXES, cutoff, seed)
    boxes.cool(sweeps * molecules // 4)
    for _ in range(10):
        boxes.settle(sweeps * molecules // 20)
    blocks: list[Counts] = []
    for _ in range(_BLOCKS):
        blocks.append(boxes.run(sweeps * molecules // _BLOCKS))
        whole = _add(blocks)
        boxes.fit(whole)
    found = boxes.boiling(whole)
    parts = np.array([boxes.boiling(_add(blocks[:k] + blocks[k + 1 :])) for k in range(_BLOCKS)])
    error = np.sqrt((_BLOCKS - 1) * parts.var(axis=0))
    units = np.array([1.0, mass / GRAM, mass / GRAM, 1.0])
    return Boiling(*(found * units).tolist(), error=Boiling(*(error * units).tolist()))


class Counts(NamedTuple):
    """What happened with each number of molecules.

    ``ways`` has the molecules that enter and leave. Its axes are the count and the sum of the
    energy, the way, the number of molecules, and the group of energies, where the last one has
    all the rest. ``seen`` has how many times each number was there, and the sums of the energy
    and the virial of the box.
    """

    ways: Array
    seen: Array


def _add(blocks: list[Counts]) -> Counts:
    return Counts(*(np.sum(part, axis=0) for part in zip(*blocks, strict=True)))


class Boxes:
    """Boxes of the same size and temperature, each one with its own numbers of molecules.

    All of them move at the same time. ``level`` has the logarithm of the activity that joins
    each number of molecules with the next one. If both are equally likely, a box wanders among
    its numbers.
    """

    def __init__(
        self,
        molecule: Molecule,
        temperature: float,
        side: float,
        most: int,
        boxes: int,
        cutoff: float | None = None,
        seed: int | None = None,
    ) -> None:
        masses = np.asarray(molecule.masses, dtype=np.float64)
        shape = np.asarray(molecule.positions, dtype=np.float64)
        self._shape = shape - masses @ shape / masses.sum()
        epsilon, sigma = np.asarray(molecule.epsilon), np.asarray(molecule.sigma)
        self._depth = 4 * np.sqrt(np.outer(epsilon, epsilon))
        self._size = np.add.outer(sigma, sigma) ** 2 / 4
        self._extent = 2 * float(np.linalg.norm(self._shape, axis=1).max())
        reach = side / 2 - self._extent
        cutoff = min(3 * float(sigma.max()), reach) if cutoff is None else cutoff
        if not 0 < cutoff <= reach:
            raise ValueError(f"the cutoff must be between 0 and {reach:.4g}, got {cutoff:.4g}")
        self.temperature, self.side, self.most, self.cutoff = temperature, side, most, cutoff
        # What the pairs beyond the cutoff add to the energy and the virial: this times n**2.
        third = self._size**3 / cutoff**3
        near, far = self._depth * third**2 / cutoff**3, self._depth * third
        terms = [(near / 9 - far / 3).sum(), (12 * near / 9 - 6 * far / 3).sum()]
        self.tail = 2 * np.pi / side**3 * np.array(terms)
        # The full boxes have fewer numbers each, because there it is hard to put one more.
        edges = ((most + 1) * np.sqrt(np.linspace(0, 1, boxes + 1))).round().astype(np.intp)
        self.high = np.clip(np.maximum(edges[1:], edges[:-1] + 1), 1, most)
        self.low = np.minimum(edges[:-1], self.high - 1)
        self.ideal = np.log(np.arange(1, most + 2) / side**3)
        self.level = self.ideal
        self.count = (self.low + self.high) // 2
        self._random = np.random.default_rng(seed)
        self._rows = np.arange(boxes)
        self._centres = np.full((3, boxes, most + 2), np.nan)  # in units of the box
        self._arms = np.zeros((3, boxes, most + 2, len(epsilon)))  # from the centre to each atom
        for box, many in enumerate(self.count):
            self._centres[:, box, :many] = self._random.permutation(places(many))[:many].T
            self._arms[:, box, :many] = self._turned(many)
        # Largest move and turn, and how many were tried and accepted.
        self._reach = np.stack([np.full(boxes, 0.1 * cutoff), np.full(boxes, 1.0)])
        self._tries = np.zeros((2, 2, boxes))
        self.state = self._total()

    def _feel(self, centre: Array, arms: Array, last: int, skip: Indices | None) -> Array:
        """Energy and virial of a molecule of each box with the first ones of its box."""
        boxes = len(self._rows)
        apart = []
        squares = np.zeros((boxes, last))
        for k in range(3):
            column = self._centres[k][:, :last] - centre[k][:, None]
            column -= np.rint(column)
            column *= self.side
            apart.append(column)
            squares += column * column
        if skip is not None:
            squares[self._rows, skip] = np.nan
        flat = squares.ravel()
        near = np.flatnonzero(flat < (self.cutoff + self._extent) ** 2)
        box = near // last
        if len(self._shape) == 1:
            sixth = (self._size[0, 0] / flat.take(near)) ** 3
            energy = self._depth[0, 0] * sixth * (sixth - 1)
            virial = 6 * (energy + self._depth[0, 0] * sixth * sixth)
            return np.stack([np.bincount(box, part, boxes) for part in (energy, virial)])
        other = near - box * last
        total, along = np.zeros((2, len(near), *self._size.shape))
        for k in range(3):
            between = apart[k].ravel().take(near)[:, None, None]
            column = between - arms[k][box][:, :, None] + self._arms[k][box, other][:, None]
            total += column * column
            along += column * between
        sixth = (self._size / total) ** 3
        sixth[total > self.cutoff**2] = 0.0
        energy = self._depth * sixth * (sixth - 1)
        virial = 6 * (energy + self._depth * sixth * sixth) * along / total
        return np.stack(
            [np.bincount(box, part.sum(axis=(1, 2)), boxes) for part in (energy, virial)]
        )

    def _total(self) -> Array:
        """Energy and virial of all the pairs of each box."""
        state = np.zeros((2, len(self._rows)))
        with np.errstate(all="ignore"):
            for i in range(1, int(self.count.max())):
                state += self._feel(self._centres[:, :, i], self._arms[:, :, i], i, None)
        return state

    def _turned(self, many: int) -> Array:
        """Atoms of some molecules with random turns, from their centres."""
        if len(self._shape) == 1:
            return np.zeros((3, many, 1))
        turns = Rotation.from_quat(self._random.standard_normal((many, 4))).as_matrix()
        return np.asarray(np.einsum("mij,aj->ima", turns, self._shape))

    def _move(self) -> None:
        """Move or turn a molecule of each box."""
        random = self._random
        boxes = len(self._rows)
        chosen = (random.random(boxes) * self.count).astype(np.intp)
        centre, arms = self._centres[:, self._rows, chosen], self._arms[:, self._rows, chosen]
        kind = int(len(self._shape) > 1 and random.random() < 0.5)
        after, turned = centre, arms
        if kind == 0:
            after = centre + self._reach[0] / self.side * random.uniform(-1, 1, (3, boxes))
            after -= np.floor(after)
        else:
            axis = random.standard_normal((boxes, 3))
            angle = self._reach[1] * random.uniform(-1, 1, boxes)
            axis *= (angle / np.linalg.norm(axis, axis=1))[:, None]
            turned = np.einsum("mij,jma->ima", Rotation.from_rotvec(axis).as_matrix(), arms)
        last = int(self.count.max())
        change = self._feel(after, turned, last, chosen) - self._feel(centre, arms, last, chosen)
        kept = np.log(random.random(boxes)) < -change[0] / self.temperature
        kept &= self.count > 0
        rows = np.flatnonzero(kept)
        self._centres[:, rows, chosen[rows]] = after[:, rows]
        self._arms[:, rows, chosen[rows]] = turned[:, rows]
        self.state[:, rows] += change[:, rows]
        self._tries[0, kind] += self.count > 0
        self._tries[1, kind] += kept

    def _exchange(self) -> tuple[Array, Array]:
        """Put or take a molecule of each box, and return if it enters and its energy."""
        random = self._random
        boxes = len(self._rows)
        enter = random.random(boxes) < 0.5
        chosen = np.where(enter, self.count, (random.random(boxes) * self.count).astype(np.intp))
        centre = np.where(enter, random.random((3, boxes)), self._centres[:, self._rows, chosen])
        arms = np.where(enter[:, None], self._turned(boxes), self._arms[:, self._rows, chosen])
        change = self._feel(centre, arms, int(self.count.max()) + 1, chosen)
        lower = np.where(enter, self.count, self.count - 1)
        energy = (change[0] + self.tail[0] * (2 * lower + 1)) / self.temperature
        sign = np.where(enter, 1, -1)
        after = self.count + sign
        cost = sign * (energy + self.ideal[lower] - self.level[lower])
        kept = np.log(random.random(boxes)) < -cost
        kept &= (after >= self.low) & (after <= self.high)
        self.state[:, kept] += (sign * change)[:, kept]
        rows = np.flatnonzero(kept & enter)
        self._centres[:, rows, self.count[rows]] = centre[:, rows]
        self._arms[:, rows, self.count[rows]] = arms[:, rows]
        self.count[rows] += 1
        rows = np.flatnonzero(kept & ~enter)
        self.count[rows] -= 1
        end = self.count[rows]
        self._centres[:, rows, chosen[rows]] = self._centres[:, rows, end]
        self._arms[:, rows, chosen[rows]] = self._arms[:, rows, end]
        self._centres[:, rows, end] = np.nan
        return enter, energy

    def run(self, moves: int) -> Counts:
        """Move a molecule of each box and put or take another one, many times."""
        size, boxes = self.most + 1, len(self._rows)
        ways, counts = np.empty((2, moves, boxes), dtype=np.intp)
        energies = np.empty((moves, boxes))
        seen = np.zeros((3, size))
        with np.errstate(all="ignore"):
            for k in range(moves):
                self._move()
                for part, weight in zip(seen, (None, *self.state), strict=True):
                    part += np.bincount(self.count, weight, size)
                counts[k] = self.count
                ways[k], energies[k] = self._exchange()
            group = np.floor((energies - _LEAST) / _WIDTH)
        rest = ~((group >= 0) & (group < _GROUPS))
        group[rest], energies[rest] = _GROUPS, 0.0
        index = (group.astype(np.intp) + (_GROUPS + 1) * (counts + size * (1 - ways))).ravel()
        self.state = self._total()
        shape = (2, size, _GROUPS + 1)
        tally = [np.bincount(index, w, np.prod(shape)) for w in (None, energies.ravel())]
        return Counts(np.reshape(tally, (2, *shape)), seen)

    def _tune(self) -> None:
        """Change the size of the moves, so that some 30 % of them are accepted."""
        tries, kept = self._tries
        share = np.divide(kept, tries, out=np.full(tries.shape, 0.3), where=tries > 0)
        self._reach *= np.clip(share / 0.3, 0.5, 2.0)
        self._reach[0] = np.minimum(self._reach[0], self.side / 2)
        self._reach[1] = np.minimum(self._reach[1], np.pi)
        self._tries[:] = 0

    def cool(self, moves: int) -> None:
        """Melt the crystal of the start, and cool it little by little, with closed boxes."""
        usual = self.temperature
        with np.errstate(all="ignore"):
            for hot in np.geomspace(3, 1, 20):
                self.temperature = hot * usual
                for _ in range(moves // 20):
                    self._move()
                self._tune()
        self.temperature = usual
        self.state = self._total()

    def settle(self, moves: int) -> None:
        """Find a first value of the level with some moves."""
        ways = self.run(moves).ways
        self._tune()
        # The molecules that enter and leave the same number: here it does not matter.
        self._fit(ways[:, 0, :-1], ways[:, 1, :-1])

    def fit(self, counts: Counts) -> Array:
        """Find the level where each number of molecules is as likely as the next one."""
        return self._fit(counts.ways[:, 0, :-1], counts.ways[:, 1, 1:])

    def _fit(self, enter: Array, leave: Array) -> Array:
        """Fit the level to the molecules that enter and the ones that leave.

        For the same energy, the ratio of both says the activity (Bennett, 1976). All the
        numbers are fitted at the same time with a smooth curve, with the maximum likelihood.
        """
        size = self.most
        ends = np.linspace(0, size - 1, size // 10 + 1)
        knots = np.concatenate([ends[[0] * 3], ends, ends[[-1] * 3]])
        basis = BSpline.design_matrix(np.arange(size), knots, 3).toarray()
        bend = np.diff(np.eye(basis.shape[1]), 2, axis=0)
        stiff = bend.T @ bend + 1e-6 * np.eye(basis.shape[1])  # it only matters without data
        tries = np.stack([enter[0].sum(axis=1), leave[0].sum(axis=1)])
        both = np.all(tries > 0, axis=0)
        rows = basis[both]
        many = np.stack([enter[0, both, :-1], leave[0, both, :-1]])
        energy = np.stack([enter[1, both, :-1], leave[1, both, :-1]]) / np.maximum(many, 1)
        energy += np.log(tries[0, both] / tries[1, both])[:, None]
        values = np.linalg.lstsq(basis, (self.level - self.ideal)[:-1], rcond=None)[0]
        for _ in range(200):
            chance = expit(energy - (rows @ values)[:, None])  # to be one that enters
            slope = (many[1] * chance[1] - many[0] * (1 - chance[0])).sum(axis=1)
            weight = (many * chance * (1 - chance)).sum(axis=(0, 2))
            step = np.linalg.solve(
                rows.T @ (weight[:, None] * rows) + stiff, rows.T @ slope - stiff @ values
            )
            largest = float(np.abs(step).max())
            values += step * min(1.0, 2 / max(largest, 1e-300))
            if largest < 1e-6:
                break
        found = basis @ values
        self.level = self.ideal + np.append(found, found[-1])
        return self.level[:-1]

    def boiling(self, counts: Counts) -> Array:
        """Vapour pressure, molecules per volume of the vapour and the liquid, and heat."""
        level = self.fit(counts)
        volume, number = self.side**3, np.arange(self.most + 1)
        times, energy, virial = counts.seen
        energy = energy / np.maximum(times, 1) + self.tail[0] * number**2
        virial = virial / np.maximum(times, 1) + self.tail[1] * number**2
        push = (number * self.temperature + virial / 3) / volume
        # The vapour is the part with less molecules than the ones where a drop appears.
        low = int(np.argmax(np.maximum.accumulate(level) - level))
        top = int(np.argmax(level[: low + 1]))
        if level[top] - level[low] < 0.1:
            raise ValueError("there is no boiling at this temperature, or the density is too low")
        gas = number[: top + 1]
        summed = np.append(0, np.cumsum(level))
        liquid, pressure = 0.93 * self.most, 0.0
        for _ in range(100):
            # The forces of the liquid make the same pressure, as a mean over its numbers.
            near = (np.abs(number / liquid - 1) < 0.1) & (times > 0)
            curve = np.polynomial.Polynomial.fit(
                number[near], push[near], 2, w=np.sqrt(times[near])
            )
            slope = max(float(curve.deriv()(liquid)), 1e-3 * self.temperature / volume)
            spread = liquid * self.temperature / (volume * slope)
            change = float((pressure - curve(liquid) - curve.deriv(2)(liquid) * spread / 2) / slope)
            liquid += float(np.clip(change, -0.02 * liquid, 0.02 * liquid))
            if liquid > 0.98 * self.most:
                raise ValueError("the liquid does not fit: the density is too low")
            # At the vapour pressure, a box with vapour is as likely as one with liquid.
            needed = float(np.interp(liquid, number, summed) - np.log(2 * np.pi * spread) / 2)

            def balance(activity: float) -> float:
                return liquid * activity - needed - logsumexp(gas * activity - summed[gas])

            activity = float(brentq(balance, level[0] - 50, level[top] + 50))
            weights = gas * activity - summed[gas]
            pressure = self.temperature / volume * float(logsumexp(weights))
            if abs(change) < 1e-6 * liquid:
                break
        chance = np.exp(weights - weights.max())
        chance /= chance.sum()
        vapour = float(chance @ gas)
        inside = np.polynomial.Polynomial.fit(
            number[near], energy[near], 2, w=np.sqrt(times[near])
        )(liquid)
        heat = (chance @ energy[gas] + pressure * volume) / vapour
        heat -= (inside + pressure * volume) / liquid
        return np.array([pressure, vapour / volume, liquid / volume, heat])
