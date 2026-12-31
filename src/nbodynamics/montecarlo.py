"""Pressure and densities at which a liquid boils, with the method of Monte Carlo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.special import expit, logsumexp

from nbodynamics.forces import Array, Indices
from nbodynamics.molecules import MOLECULES, Molecule
from nbodynamics.units import GRAM

__all__ = ["Boiling", "boiling"]

# Groups of energies of the molecules that enter and leave, in units of the temperature.
_LEAST, _WIDTH, _GROUPS = -60.0, 0.2, 500
_BOXES = 64
_STEPS = 20  # of molecular dynamics, each time that the molecules move
_CHANGES = 6  # molecules that enter or leave in each sweep, for each one of the full box
_BLOCKS = 10  # times that the level changes
_PARTS = 8  # groups of boxes, for the errors
_ABOVE = "it does not boil: the temperature is close to the critical one, or above"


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
    *,
    density: float | None = None,
    molecules: int = 240,
    sweeps: int = 60,
    cutoff: float | None = None,
    seed: int | None = None,
) -> Boiling:
    """Find the pressure at which a liquid boils, and the densities of the liquid and the vapour.

    It has 64 boxes of the same size, from an empty one to a full one. The molecules move with
    molecular dynamics, and they enter and leave at random. The energies of the ones that enter
    and leave say how likely each number of molecules is at any pressure. At the vapour pressure,
    the box is as likely to have liquid as vapour.

    Parameters
    ----------
    molecule
        A :class:`Molecule`, or a name of :data:`MOLECULES`. It is rigid, and without charges.
    temperature
        Temperature :math:`k_B T`, in eV, below the critical one.
    density
        Density of the full box, in g/cm³, some 8 % above the one of the liquid, or more close to
        the critical point. By default, the first boxes find it.
    molecules
        Number of molecules of the full box.
    sweeps
        Times that the molecules move. The errors go down with its square root.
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
    Methane boils at 111.7 K at one atmosphere:

    >>> from nbodynamics import BAR, BOLTZMANN
    >>> methane = boiling("methane", 111.7 * BOLTZMANN, seed=1)  # doctest: +SKIP
    >>> round(methane.pressure / BAR, 1)  # doctest: +SKIP
    1.1
    """
    if isinstance(molecule, str):
        if molecule not in MOLECULES:
            raise ValueError(
                f"the molecule must be one of {', '.join(MOLECULES)}, got {molecule!r}"
            )
        molecule = MOLECULES[molecule]
    if np.any(molecule.charges):
        raise ValueError("the molecule cannot have charges")
    if not (temperature > 0 and (density is None or density > 0)):
        raise ValueError("the temperature and the density must be positive")
    if molecules < 50 or sweeps < _BLOCKS:
        raise ValueError(f"it needs 50 molecules and {_BLOCKS} sweeps, or more")
    random = np.random.default_rng(seed)
    unit = float(np.sum(molecule.masses)) / GRAM
    number = _guess(molecule, temperature, random) if density is None else density / unit

    def prepare() -> Boxes:
        side = float(np.cbrt(molecules / number))
        boxes = Boxes(molecule, temperature, side, molecules, _BOXES, cutoff, random)
        boxes.relax()
        for _ in range(10):
            boxes.settle(3)
        return boxes

    for _ in range(5):
        boxes = prepare()
        if density is not None:
            break
        try:
            liquid, spread = boxes.boiling(boxes.run(3).total())[[2, 4]]
        except ValueError as problem:
            if "fit" not in str(problem):
                break  # close to the critical point, only the whole run says it
            number *= 1.1
            continue
        # The spread is some 2 to 5 %, but so few sweeps can give much more.
        better = float(liquid * (1.05 + 2 * min(spread, 0.08)))
        if abs(number / better - 1) < 0.05:
            break
        number = better
    for more in (True, True, False):
        boxes.widen()
        counts = boxes.run(sweeps // _BLOCKS)
        for _ in range(_BLOCKS - 1):
            boxes.fit(counts.total())
            counts = counts.add(boxes.run(sweeps // _BLOCKS))
        try:
            found = boxes.boiling(counts.total())
            # The errors come from leaving out each group of boxes.
            parts = np.array([boxes.boiling(counts.total(without=k)) for k in range(_PARTS)])
            break
        except ValueError as problem:
            if density is not None or not more or "fit" not in str(problem):
                raise
            number *= 1.1  # the short runs did not see that the box is too light
            boxes = prepare()
    error = np.sqrt((_PARTS - 1) * parts.var(axis=0))
    units = np.array([1.0, unit, unit, 1.0])
    pressure, vapour, liquid, heat = (found[:4] * units).tolist()
    return Boiling(pressure, vapour, liquid, heat, Boiling(*(error[:4] * units).tolist()))


def _guess(molecule: Molecule, temperature: float, random: np.random.Generator) -> float:
    """Molecules per volume of a box a bit denser than the liquid, from the energy of a pair.

    At the critical temperature, the second virial coefficient is some -6 times the volume of a
    molecule (Vliegenthart and Lekkerkerker, 2000). The density follows the one of the simple
    liquids (Guggenheim, 1945).
    """
    masses, sizes = np.asarray(molecule.masses), np.asarray(molecule.sigma)
    depth, many = np.asarray(molecule.epsilon), 20000
    places = np.asarray(molecule.positions, dtype=np.float64)
    places = places - masses @ places / masses.sum()
    extent, size = float(np.abs(places).max()), float(sizes.max())
    where = random.uniform(-extent - size, extent + size, (many, 1, 3))
    inside = np.any(np.linalg.norm(where - places, axis=2) < sizes / 2, axis=1)
    volume = float(np.mean(inside)) * (2 * extent + 2 * size) ** 3
    far = 5 * size + 2 * extent
    distance = far * (np.arange(many) + random.random(many)) / many
    turns = Rotation.from_quat(random.standard_normal((2 * many, 4))).as_matrix()
    one, two = np.split(np.einsum("nij,aj->nai", turns, places), 2)
    two[:, :, 0] += distance[:, None]
    square = np.sum((one[:, :, None] - two[:, None]) ** 2, axis=3)
    sixth = (np.add.outer(sizes, sizes) ** 2 / 4 / square) ** 3
    energy = np.sum(4 * np.sqrt(np.outer(depth, depth)) * (sixth**2 - sixth), axis=(1, 2))
    deep = -float(energy.min())
    if deep <= 0:
        raise ValueError("a gas without attraction does not boil")

    def second(heat: float) -> float:
        """Second virial coefficient over the volume of a molecule, plus 6."""
        cloud = np.expm1(np.minimum(-energy / heat, 500))
        return 6 - 2 * np.pi * far * float(np.mean(distance**2 * cloud)) / volume

    critical = float(brentq(second, 0.1 * deep, 10 * deep))
    below = max(1 - temperature / critical, 0.04)
    liquid = 0.175 / volume * (1 + 0.75 * below + 1.75 * below ** (1 / 3))
    return float(liquid * (1 + 0.045 * below**-0.6))


def _curve(numbers: Indices, values: Array, times: Array, middle: float) -> Polynomial:
    """Parabola through some mean values, close to a number of molecules."""
    close = np.abs(numbers / middle - 1)
    near = (times > 0) & (close < max(0.08, np.sort(close[times > 0])[:5][-1] + 1e-9))
    return Polynomial.fit(numbers[near], values[near], 2, w=np.sqrt(times[near]))


def _ahead(row: Array) -> Array:
    """Values of the molecules of a ring that are 1, 2, 3... places after each one."""
    many = len(row)
    return np.ndarray((many // 2, many), np.float64, np.concatenate([row, row]), 8, (8, 8))


class Counts(NamedTuple):
    """What happened with each number of molecules, in each group of boxes.

    ``ways`` has the molecules that enter and leave. After the one of the groups, its axes are
    the count and the sum of the energy, the way, the number of molecules, and the group of
    energies, where the last one has all the rest. ``seen`` has how many times each number was
    there, and the sums of the energy and the virial of the box.
    """

    ways: Array
    seen: Array

    def add(self, other: Counts) -> Counts:
        """Add what happened later."""
        return Counts(self.ways + other.ways, self.seen + other.seen)

    def total(self, without: int | None = None) -> Counts:
        """Add all the groups of boxes, or all but one."""
        kept = [k for k in range(len(self.seen)) if k != without]
        return Counts(self.ways[kept].sum(axis=0), self.seen[kept].sum(axis=0))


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
        random: np.random.Generator | int | None = None,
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
        # The full boxes have fewer numbers each, because there it is hard to put one more. A box
        # of each part begins as a gas, because a drop does not evaporate often.
        share = np.linspace(0, 1, max(boxes - _PARTS, 0) + 1)
        edges = (most * np.sqrt(1 / 36 + 35 / 36 * share)).round().astype(np.intp)
        gas = np.full(min(_PARTS, boxes), edges[0])
        self.high = np.maximum(np.append(gas, edges[1:]), 1)
        self.low = np.minimum(np.append(0 * gas, edges[:-1]), self.high - 1)
        self.ideal = np.log(np.arange(1, most + 2) / side**3)
        self.level = self.ideal
        self.count = (self.low + self.high) // 2
        self.count[: len(gas)] = np.linspace(0, edges[0], len(gas)).astype(np.intp)
        self._random = np.random.default_rng(random)
        self._rows = np.arange(boxes)
        self._centres = np.full((3, boxes, most + 2), np.nan)  # in units of the box
        self._arms = np.zeros((len(epsilon), 3, boxes, most + 2))  # from the centre to each atom
        for box, many in enumerate(self.count.tolist()):
            self._centres[:, box, :many] = self._random.random((3, many))
            self._arms[:, :, box, :many] = self._turned(many)
        # What the molecules weigh does not change where they are, so all have a mass of one, and
        # they turn as balls. The steps are short enough for that.
        self._inertia = np.array([1.0, 3 * np.mean(self._shape**2)][: 1 + (len(epsilon) > 1)])
        self._step = np.full(boxes, 0.015 * float(sigma.max()) / temperature**0.5)
        half = most // 2 + 1
        self._room = np.empty((9, half * (most + 1)))
        self._ring = np.empty(half * (2 * most + 3))

    def _feel(self, centres: Array, arms: Array, others: Array, theirs: Array) -> Array:
        """Energy of some molecules, each one with its row of others."""
        gaps = []
        for one, row in zip(centres, others, strict=True):
            gap = row - one[:, None]
            gap -= np.rint(gap)
            gap *= self.side
            gaps.append(gap)
        total = np.zeros(centres.shape[1])
        for a, b in np.argwhere(self._depth):
            square = np.zeros(gaps[0].shape)
            for k, gap in enumerate(gaps):
                line = gap + theirs[b, k] - arms[a, k][:, None] if len(arms) > 1 else gap
                square += line * line
            # It is false where there is no molecule.
            far = self._size[a, b] / np.where(square < self.cutoff**2, square, np.inf)
            far *= far * far
            total += self._depth[a, b] * (np.einsum("ij,ij->i", far, far) - far.sum(axis=1))
        return total

    def _forces(self, centres: Array, arms: Array) -> tuple[Array, Array]:
        """Energy and virial of each box, and the acceleration of its molecules and turns."""
        atoms = len(arms)
        state, forces = np.zeros((2, len(self._rows))), np.zeros(arms.shape)
        for box, many in enumerate(self.count.tolist()):
            half = many // 2
            if half == 0:
                continue
            # The molecules make a ring, and each one looks at the ones of the next half of it.
            room = self._room[:, : half * many].reshape(-1, half, many)
            gaps, lines = room[:3], room[3:6] if atoms > 1 else room[:3]
            square, sixth, far = room[6:]
            # One place more in each row of the first view moves it one place in the second.
            ring = self._ring[: half * (2 * many + 1)]
            ring[:] = 0
            put = ring.reshape(half, 2 * many + 1)[:, 1 : many + 1]
            seen = ring[: half * 2 * many].reshape(half, 2 * many)
            for k, gap in enumerate(gaps):
                row = centres[k, box, :many]
                np.subtract(_ahead(row), row, out=gap)
                gap -= np.rint(gap, out=square)
                gap *= self.side
            for a, b in np.argwhere(self._depth):
                square[:] = 0
                for k, line in enumerate(lines):
                    if atoms > 1:
                        np.add(gaps[k], _ahead(arms[b, k, box, :many]), out=line)
                        line -= arms[a, k, box, :many]
                    square += np.multiply(line, line, out=far)
                np.divide(self._size[a, b], square, out=far)
                np.multiply(far, far, out=sixth)
                sixth *= far
                np.multiply(sixth, self._depth[a, b], out=far)
                far *= square < self.cutoff**2
                if many % 2 == 0:  # these pairs come twice
                    far[-1] /= 2
                state[0, box] += np.vdot(far, sixth) - far.sum()
                sixth *= 12
                sixth -= 6
                far *= sixth
                if atoms == 1:
                    state[1, box] += far.sum()
                far /= square
                for k, line in enumerate(lines):
                    line *= far
                    if atoms > 1:
                        state[1, box] += np.vdot(line, gaps[k])
                    forces[a, k, box, :many] -= line.sum(axis=0)
                    put[:] = line
                    both = seen.sum(axis=0)
                    forces[b, k, box, :many] += both[:many] + both[many:]
        if atoms == 1:
            return state, forces
        turns = np.cross(arms, forces, axis=1).sum(axis=0)
        return state, np.stack([forces.sum(axis=0), turns / self._inertia[1]])

    def _turned(self, many: int) -> Array:
        """Atoms of some molecules with random turns, from their centres."""
        if len(self._shape) == 1 or many == 0:
            return np.zeros((len(self._shape), 3, many))
        turns = Rotation.from_quat(self._random.standard_normal((many, 4))).as_matrix()
        return np.asarray(np.einsum("mij,aj->aim", turns, self._shape))

    def _place(self, centres: Array, arms: Array, moves: Array) -> tuple[Array, Array]:
        """Move the centre of each molecule, and turn it."""
        centres = centres + moves[0] / self.side
        if len(moves) == 1:
            return centres, arms
        angle = np.sqrt(np.sum(moves[1] ** 2, axis=0))
        axis = moves[1] / np.maximum(angle, 1e-300)
        side = np.cross(axis[None], arms, axis=1)
        along = np.sum(axis * arms, axis=1, keepdims=True) * axis
        return centres, along + (arms - along) * np.cos(angle) + side * np.sin(angle)

    def relax(self) -> None:
        """Take the molecules apart, because they start anywhere."""
        size = float(np.sqrt(self._size.max()))
        usual = 25 * float(self._depth.sum()) / size or 1.0
        arm = np.sqrt(self._inertia)[:, None, None, None]
        with np.errstate(all="ignore"):
            for _ in range(30):
                pull = arm * self._forces(self._centres, self._arms)[1]
                pull /= np.abs(pull).max(axis=1, keepdims=True) + usual
                self._centres, self._arms = self._place(
                    self._centres, self._arms, 0.1 * size * pull / arm
                )
            self._centres %= 1

    def _move(self, state: Array, pull: Array) -> Array:
        """Move all the molecules with some steps of molecular dynamics.

        Each box keeps the new places or not, from the error of its energy (Duane, 1987). So the
        result does not depend on the steps. It takes what the forces say of the places of now,
        and returns the likelihood of the new ones in each box.
        """
        random = self._random
        inertia = self._inertia[:, None, None, None]
        inside = np.arange(self.most + 2) < self.count[:, None]
        speeds = random.standard_normal((len(inertia), *self._centres.shape))
        speeds *= np.sqrt(self.temperature / inertia) * inside
        step = (self._step * random.uniform(0.8, 1.2, len(self._rows)))[:, None]
        centres, arms = self._centres, self._arms
        before = state[0] + np.sum(inertia * speeds**2, axis=(0, 1, 3)) / 2
        for _ in range(_STEPS):
            speeds += step / 2 * pull
            centres, arms = self._place(centres, arms, step * speeds)
            state, pull = self._forces(centres, arms)
            speeds += step / 2 * pull
        after = state[0] + np.sum(inertia * speeds**2, axis=(0, 1, 3)) / 2
        chance = np.nan_to_num(np.exp(np.minimum((before - after) / self.temperature, 0)))
        kept = np.flatnonzero(random.random(len(chance)) < chance)
        self._centres[:, kept], self._arms[:, :, kept] = centres[:, kept] % 1, arms[:, :, kept]
        return np.asarray(chance)

    def _exchange(self) -> tuple[NDArray[np.bool_], Array]:
        """Put or take a molecule of each box, and return if it enters and its energy."""
        random = self._random
        boxes = len(self._rows)
        enter = random.random(boxes) < 0.5
        chosen = np.where(enter, self.count, (random.random(boxes) * self.count).astype(np.intp))
        centre = np.where(enter, random.random((3, boxes)), self._centres[:, self._rows, chosen])
        arms = np.where(enter, self._turned(boxes), self._arms[:, :, self._rows, chosen])
        self._centres[:, self._rows, chosen] = np.nan  # it does not feel itself
        last = int(self.count.max())
        energy = self._feel(centre, arms, self._centres[:, :, :last], self._arms[..., :last])
        sign = np.where(enter, 1, -1)
        lower = np.minimum(self.count, self.count + sign)
        energy = (energy + self.tail[0] * (2 * lower + 1)) / self.temperature
        cost = sign * (energy + self.ideal[lower] - self.level[lower])
        after = self.count + sign
        kept = np.log(random.random(boxes)) < -cost
        kept &= (after >= self.low) & (after <= self.high)
        rows = np.flatnonzero(enter == kept)
        self._centres[:, rows, chosen[rows]] = centre[:, rows]
        self._arms[:, :, rows, chosen[rows]] = arms[:, :, rows]
        # The last one takes the place of the one that leaves.
        rows = np.flatnonzero(kept & ~enter)
        end = after[rows]
        self._centres[:, rows, chosen[rows]] = self._centres[:, rows, end]
        self._arms[:, :, rows, chosen[rows]] = self._arms[:, :, rows, end]
        self._centres[:, rows, end] = np.nan
        self.count = np.where(kept, after, self.count)
        return enter, energy

    def run(self, sweeps: int, tune: bool = False) -> Counts:
        """Move the molecules, and put and take many of them, some times."""
        size, boxes, many = self.most + 1, len(self._rows), _CHANGES * self.most
        ways, counts = np.empty((2, sweeps, many, boxes), dtype=np.intp)
        energies, states = np.empty((sweeps, many, boxes)), np.empty((2, sweeps, boxes))
        with np.errstate(all="ignore"):
            for sweep in range(sweeps):
                for k in range(many):
                    counts[sweep, k] = self.count
                    ways[sweep, k], energies[sweep, k] = self._exchange()
                state, pull = self._forces(self._centres, self._arms)
                chance = self._move(state, pull)
                states[:, sweep] = state
                if tune:
                    self._step *= np.exp((chance - 0.7) / 2)
            group = np.floor((energies - _LEAST) / _WIDTH)
        rest = ~((group >= 0) & (group < _GROUPS))
        group[rest], energies[rest] = _GROUPS, 0.0
        part = self._rows % _PARTS
        index = counts + size * (1 - ways + 2 * part)
        index = group.astype(np.intp) + (_GROUPS + 1) * index
        shape = (_PARTS, 2, size, _GROUPS + 1)
        tally = [np.bincount(index.ravel(), w, np.prod(shape)) for w in (None, energies.ravel())]
        # The first exchange of each sweep comes just after the state of the one before.
        index = np.vstack([counts[1:, 0], self.count[None]]) + size * part
        seen = [
            np.bincount(index.ravel(), w, _PARTS * size) for w in (None, *states.reshape(2, -1))
        ]
        return Counts(
            np.stack([one.reshape(shape) for one in tally], axis=1),
            np.stack([one.reshape(_PARTS, size) for one in seen], axis=1),
        )

    def settle(self, sweeps: int) -> None:
        """Find a first value of the level, and the longest steps that most boxes accept."""
        ways = self.run(sweeps, tune=True).total().ways
        # The molecules that enter and leave the same number: here it does not matter.
        self._fit(ways[:, 0, :-1], ways[:, 1, :-1])

    def fit(self, counts: Counts) -> Array:
        """Find the level where each number of molecules is as likely as the next one."""
        return self._fit(counts.ways[:, 0, :-1], counts.ways[:, 1, 1:])

    def widen(self) -> None:
        """Let each box have the numbers of its neighbours too, so that several have each one.

        With wider ranges, the errors of a cold liquid come out 1.3 times too small. All the boxes
        share the level, and if it is a bit wrong, they drift together for a long time.
        """
        end = len(self._rows) - 1
        self.low = self.low[np.maximum(self._rows - 1, 0)]
        self.high = self.high[np.minimum(self._rows + 1, end)]

    def _fit(self, enter: Array, leave: Array) -> Array:
        """Fit the level to the molecules that enter and the ones that leave.

        For the same energy, the ratio of both says the activity (Bennett, 1976). All the
        numbers are fitted at the same time with a smooth curve, with the maximum likelihood.
        """
        size = self.most
        ends = np.linspace(0, size - 1, max(size // 10, 1) + 1)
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
        return np.asarray(self.level[:-1])

    def boiling(self, counts: Counts) -> Array:
        """Vapour pressure, molecules per volume of the vapour and the liquid, and heat.

        The last value is the part that the number of molecules of a box of liquid changes.
        """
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
            raise ValueError(_ABOVE)
        gas = number[: max(top, 1) + 1]
        summed = np.append(0, np.cumsum(level))

        def balance(activity: float, liquid: float, needed: float) -> float:
            """Likelihood of the liquid over the one of the vapour, as a logarithm."""
            return float(liquid * activity - needed - logsumexp(gas * activity - summed[gas]))

        def vapour_of(liquid: float) -> tuple[float, float, Array]:
            """Pressure of the vapour next to a liquid, spread of the latter, and weights."""
            slope = float(_curve(number, push, times, liquid).deriv()(liquid))
            spread = liquid * self.temperature / max(volume * slope, 1e-3 * self.temperature)
            # At the vapour pressure, a box with vapour is as likely as one with liquid.
            needed = float(np.interp(liquid, number, summed) - np.log(2 * np.pi * spread) / 2)
            ends = level[0] - 50, level[top] + 50
            if balance(ends[1], liquid, needed) <= 0:
                raise ValueError(_ABOVE)
            weights = gas * float(brentq(balance, *ends, args=(liquid, needed))) - summed[gas]
            pressure = self.temperature / volume * float(np.logaddexp(0, logsumexp(weights[1:])))
            return pressure, spread, weights

        def surplus(liquid: float) -> float:
            """Pressure that the forces of a liquid make, minus the one of its vapour."""
            return float(_curve(number, push, times, liquid)(liquid)) - vapour_of(liquid)[0]

        # From a full box down, the liquid is the first one with the pressure of its vapour.
        less = 0.98 * self.most
        if surplus(less) <= 0:
            raise ValueError("the liquid does not fit: the density is too low")
        while surplus(less) > 0:
            less -= 1
            if less <= top + 1:
                raise ValueError(_ABOVE)
        liquid = float(brentq(surplus, less, less + 1))
        # Its pressure is a mean over its numbers, and that moves it a bit, by some 0.1 %.
        bend = float(_curve(number, push, times, liquid).deriv(2)(liquid))
        shift = bend * vapour_of(liquid)[1] ** 2 * volume / (2 * liquid * self.temperature)
        liquid -= float(np.clip(shift, -0.02 * liquid, 0.02 * liquid))
        pressure, spread, weights = vapour_of(liquid)
        chance = np.exp(weights - weights.max())
        chance /= chance.sum()
        vapour = float(chance @ gas)
        inside = _curve(number, energy, times, liquid)(liquid)
        heat = (chance @ energy[gas] + pressure * volume) / vapour
        heat -= (inside + pressure * volume) / liquid
        return np.array([pressure, vapour / volume, liquid / volume, heat, spread**0.5 / liquid])
