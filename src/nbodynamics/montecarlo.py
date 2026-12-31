"""Monte Carlo of small molecules, in many boxes at the same time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from nbodynamics.forces import Array, Indices
from nbodynamics.molecules import MOLECULES, Molecule, places

__all__ = ["MonteCarlo", "Samples"]


@dataclass(frozen=True)
class Samples:
    """What a Monte Carlo simulation saves. The first axis is the sample, the second the box.

    Attributes
    ----------
    count
        Number of molecules.
    volume, energy, pressure
        Volume, potential energy and pressure.
    mass
        Mass of a molecule.
    """

    count: Array
    volume: Array
    energy: Array
    pressure: Array
    mass: float

    @property
    def density(self) -> Array:
        """Mass over volume."""
        return np.asarray(self.mass * self.count / self.volume)


class MonteCarlo:
    """Boxes with molecules that move at random, with the method of Metropolis.

    There are no velocities and no time. Each move is kept or not with a probability that
    depends on the change of the energy, so in the end the boxes show each state as often as
    the real fluid at that temperature. The molecules can also appear and disappear, which is
    not possible with :class:`Simulation`.

    All the boxes advance at the same time, so many of them take little more than one. Each one
    can have its own temperature, density or pressure.

    Parameters
    ----------
    molecule
        A name of :data:`MOLECULES`, or a :class:`Molecule`. It does not bend.
    temperature
        Temperature :math:`k_B T`: one number, or one per box.
    density
        Mass over volume at the start, in the units of the molecule.
    count
        Number of molecules in each box at the start.
    pressure
        If it is given, the volume of each box changes, and this is the mean pressure.
    fugacity
        If it is given, the boxes are open: molecules come from a gas and go to it. For a thin
        gas it is its pressure.
    phases
        If true, each box exchanges volume and molecules with the next one: 0 with 1, 2 with
        3... Below the critical temperature, one of them ends with the liquid and the other with
        its vapour (Panagiotopoulos, 1987).
    cutoff
        Distance from which there is no force of Lennard-Jones. The mean effect of the rest is
        added.
    seed
        Seed of the random numbers.
    """

    def __init__(
        self,
        molecule: str | Molecule,
        temperature: ArrayLike,
        density: ArrayLike,
        count: ArrayLike = 256,
        *,
        pressure: ArrayLike | None = None,
        fugacity: ArrayLike | None = None,
        phases: bool = False,
        cutoff: float | None = None,
        tail: bool = True,
        seed: int | None = None,
    ) -> None:
        if isinstance(molecule, str):
            molecule = MOLECULES[molecule]
        masses = np.asarray(molecule.masses, dtype=np.float64)
        self.mass = float(masses.sum())
        shape = np.asarray(molecule.positions, dtype=np.float64)
        self._shape = shape - masses @ shape / self.mass
        epsilon, sigma = np.asarray(molecule.epsilon), np.asarray(molecule.sigma)
        self._depth = 4 * np.sqrt(np.outer(epsilon, epsilon))
        self._size = np.add.outer(sigma, sigma) ** 2 / 4
        self.cutoff = 3.0 * float(sigma[epsilon > 0].max()) if cutoff is None else float(cutoff)
        given = [temperature, density, count]
        given += [1.0 if value is None else value for value in (pressure, fugacity)]
        table = np.array(np.broadcast_arrays(*np.atleast_1d(*given)), dtype=np.float64)
        self.temperature, density, number, self.pressure, self.fugacity = table
        self._squeezed, self._open, self._phases = (
            pressure is not None,
            fugacity is not None,
            phases,
        )
        self.count = number.astype(np.intp)
        boxes = len(self.count)
        volume = self.mass * np.maximum(self.count, 1) / density
        self.lengths = np.cbrt(volume)
        self._random = np.random.default_rng(seed)
        self._rows = np.arange(boxes)
        room = int(self.count.max()) + 2
        self._centres = np.full((3, boxes, room), np.nan)  # in units of the box
        self._arms = np.zeros((3, boxes, room, len(epsilon)))  # from the centre to each atom
        for box, many in enumerate(self.count):
            self._centres[:, box, :many] = self._random.permutation(places(many))[:many].T
            self._arms[:, box, :many] = self._turned(many)
        # Largest move, turn and change of volume, and how many were tried and accepted.
        self._reach = np.stack(
            [np.full(boxes, 0.1 * self.cutoff), np.full(boxes, 1.0), np.full(boxes, 0.02)]
        )
        self._tries = np.zeros((2, 3, boxes))
        third = self._size**3 / self.cutoff**3
        rest = self._depth * third * (third / self.cutoff**6 / 9 - 1 / 3)
        push = self._depth * third * (4 / 9 * third / self.cutoff**6 - 2 / 3)
        self._tail = (
            (2 * np.pi * float(rest.sum()), 2 * np.pi * float(push.sum())) if tail else (0, 0)
        )
        self._extent = 2 * float(np.linalg.norm(self._shape, axis=1).max())
        self.energy = self._total(self.lengths)[0]
        self._solid = True

    # Energies ------------------------------------------------------------------------------

    def _pairs(self, centre: Array, arms: Array, last: int, skip: Indices | None, lengths: Array):
        """Energy and virial of one molecule of each box with the first ones."""
        apart = []
        squares = np.zeros((len(self._rows), last))
        for k in range(3):
            column = self._centres[k][:, :last] - centre[k][:, None]
            column -= np.rint(column)
            column *= lengths[:, None]
            apart.append(column)
            squares += column * column
        if skip is not None:
            squares[self._rows, skip] = np.nan
        near = np.flatnonzero(squares.ravel() < (self.cutoff + self._extent) ** 2)
        box, other = np.divmod(near, last)
        return box, other, near, apart, squares

    def _feel(
        self,
        centre: Array,
        arms: Array,
        last: int,
        skip: Indices | None,
        lengths: Array,
        virial: bool = False,
    ) -> tuple[Array, Array]:
        box, other, near, apart, squares = self._pairs(centre, arms, last, skip, lengths)
        boxes = len(self._rows)
        if len(self._shape) == 1:
            inverse = 1 / squares.ravel().take(near)
            sixth = (self._size[0, 0] * inverse) ** 3
            sixth[inverse < 1 / self.cutoff**2] = 0.0
            scale = self._depth[0, 0] * sixth
            energy = np.bincount(box, scale * (sixth - 1), boxes)
            push = np.bincount(box, scale * (12 * sixth - 6), boxes) if virial else energy
            return energy, push
        total = np.zeros((len(near), *self._size.shape))
        along = np.zeros_like(total)
        for k in range(3):
            centres = apart[k].ravel().take(near)[:, None, None]
            column = centres + self._arms[k][box, other][:, None] - arms[k][box][:, :, None]
            total += column * column
            if virial:
                along += column * centres
        inverse = 1 / total
        sixth = (self._size * inverse) ** 3
        sixth[total > self.cutoff**2] = 0.0
        scale = self._depth * sixth
        energy = np.bincount(box, (scale * (sixth - 1)).sum(axis=(1, 2)), boxes)
        push = energy
        if virial:
            push = np.bincount(
                box, (scale * (12 * sixth - 6) * inverse * along).sum(axis=(1, 2)), boxes
            )
        return energy, push

    def _total(self, lengths: Array) -> tuple[Array, Array]:
        """Energy and virial of all the pairs of each box."""
        energy, virial = np.zeros((2, len(lengths)))
        with np.errstate(all="ignore"):
            for i in range(1, int(self.count.max())):
                one, push = self._feel(
                    self._centres[:, :, i], self._arms[:, :, i], i, None, lengths, virial=True
                )
                energy += one
                virial += push
        return energy, virial

    def _beyond(self, count: Array, lengths: Array) -> Array:
        return np.asarray(self._tail[0] * count**2 / lengths**3)

    # Moves ---------------------------------------------------------------------------------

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
            after = centre + self._reach[0] / self.lengths * random.uniform(-1, 1, (3, boxes))
            after -= np.floor(after)
        else:
            axis = random.standard_normal((boxes, 3))
            axis *= (self._reach[1] * random.uniform(-1, 1, boxes) / np.linalg.norm(axis, axis=1))[
                :, None
            ]
            turned = np.einsum("mij,jma->ima", Rotation.from_rotvec(axis).as_matrix(), arms)
        last = int(self.count.max())
        before = self._feel(centre, arms, last, chosen, self.lengths)[0]
        change = self._feel(after, turned, last, chosen, self.lengths)[0] - before
        kept = (np.log(random.random(boxes)) < -change / self.temperature) & (self.count > 0)
        rows = np.flatnonzero(kept)
        self._centres[:, rows, chosen[rows]] = after[:, rows]
        self._arms[:, rows, chosen[rows]] = turned[:, rows]
        self.energy[rows] += change[rows]
        self._tries[0, kind] += self.count > 0
        self._tries[1, kind] += kept

    def _exchange(self) -> None:
        """Put or take a molecule of each box, or move it from one box to the next one."""
        random = self._random
        boxes = len(self._rows)
        if self._phases:
            side = np.repeat(random.random(boxes // 2) < 0.5, 2)
            enter = side == (self._rows % 2 == 0)
        else:
            enter = random.random(boxes) < 0.5
        chosen = np.where(enter, self.count, (random.random(boxes) * self.count).astype(np.intp))
        centre = np.where(enter, random.random((3, boxes)), self._centres[:, self._rows, chosen])
        arms = np.where(enter[:, None], self._turned(boxes), self._arms[:, self._rows, chosen])
        last = int(self.count.max()) + 1
        energy = self._feel(centre, arms, last, chosen, self.lengths)[0]
        sign = np.where(enter, 1, -1)
        after = self.count + sign
        volume = self.lengths**3
        rest = self._beyond(after, self.lengths) - self._beyond(self.count, self.lengths)
        cost = (sign * energy + rest) / self.temperature
        cost += np.where(enter, np.log(after / volume), np.log(volume / self.count))
        if self._phases:
            cost = np.repeat(cost[::2] + cost[1::2], 2)
            kept = np.repeat(np.log(random.random(boxes // 2)), 2) < -cost
        else:
            cost -= sign * np.log(self.fugacity / self.temperature)
            kept = np.log(random.random(boxes)) < -cost
        self.energy[kept] += (sign * energy)[kept]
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
        if self.count.max() + 2 > self._centres.shape[2]:
            more = self._centres.shape[2] // 2
            self._centres = np.concatenate(
                [self._centres, np.full((3, boxes, more), np.nan)], axis=2
            )
            self._arms = np.concatenate(
                [self._arms, np.zeros((3, boxes, more, len(self._shape)))], axis=2
            )

    def _breathe(self) -> None:
        """Change the volume of each box."""
        random = self._random
        volume = self.lengths**3
        if self._phases:
            pairs = volume.reshape(-1, 2)
            whole = pairs.sum(axis=1)
            grow = self._reach[2, ::2] * random.uniform(-1, 1, len(whole))
            ratio = pairs[:, 0] / pairs[:, 1] * np.exp(grow)
            after = np.stack([whole * ratio / (1 + ratio), whole / (1 + ratio)], axis=1).ravel()
        else:
            after = volume * np.exp(self._reach[2] * random.uniform(-1, 1, len(volume)))
        lengths = np.cbrt(after)
        energy = self._total(lengths)[0]
        rest = self._beyond(self.count, lengths) - self._beyond(self.count, self.lengths)
        cost = (energy - self.energy + rest) / self.temperature
        cost -= (self.count + 1) * np.log(after / volume)
        cost[lengths < 2 * self.cutoff] = np.inf
        if self._phases:
            cost = np.repeat(cost[::2] + cost[1::2], 2)
            kept = np.repeat(np.log(random.random(len(cost) // 2)), 2) < -cost
        else:
            cost += self.pressure * (after - volume) / self.temperature
            kept = np.log(random.random(len(cost))) < -cost
        self.lengths = np.where(kept, lengths, self.lengths)
        self.energy = np.where(kept, energy, self.energy)
        self._tries[0, 2] += 1
        self._tries[1, 2] += kept

    def _sweep(self) -> None:
        """Try as many moves as molecules, and one change of the volume."""
        exchange = self._open or self._phases
        with np.errstate(all="ignore"):
            for _ in range(max(int(self.count.max()), 1)):
                if exchange and self._random.random() < 0.5:
                    self._exchange()
                else:
                    self._move()
            if self._squeezed or self._phases:
                self._breathe()

    def _tune(self) -> None:
        """Change the size of the moves, so that some 40 % of them are accepted."""
        tries, kept = self._tries
        share = np.divide(kept, tries, out=np.full(tries.shape, 0.4), where=tries > 0)
        self._reach *= np.clip(share / 0.4, 0.5, 2.0)
        self._reach[0] = np.minimum(self._reach[0], self.lengths / 2)
        self._reach[1] = np.minimum(self._reach[1], np.pi)
        self._reach[2] = np.minimum(self._reach[2], 0.5)
        self._tries[:] = 0

    def relax(self, sweeps: int) -> None:
        """Bring the boxes to equilibrium, and choose the size of the moves.

        The first time, a quarter of the sweeps are at a temperature that is 5 times higher, and
        with closed boxes, to melt the crystal of the start.
        """
        if self._solid:
            self._solid = False
            usual, self.temperature = self.temperature, 5 * self.temperature
            with np.errstate(all="ignore"):
                for k in range(sweeps // 4 * int(self.count.max())):
                    self._move()
                    if k % 1000 == 999:
                        self._tune()
            self.temperature = usual
            self.energy = self._total(self.lengths)[0]
        for k in range(sweeps):
            self._sweep()
            if k % 10 == 9:
                self._tune()
                self.energy = self._total(self.lengths)[0]

    def run(self, sweeps: int, every: int = 1) -> Samples:
        """Move the molecules, and save a sample from time to time."""
        frames = sweeps // every
        count, volume, energy, pressure = np.empty((4, frames, len(self._rows)))
        for k in range(1, sweeps + 1):
            self._sweep()
            if k % every == 0:
                frame = k // every - 1
                self.energy, virial = self._total(self.lengths)
                volume[frame] = self.lengths**3
                count[frame] = self.count
                energy[frame] = self.energy + self._beyond(self.count, self.lengths)
                pressure[frame] = (self.count * self.temperature + virial / 3) / volume[
                    frame
                ] + self._tail[1] * (self.count / volume[frame]) ** 2
        return Samples(count, volume, energy, pressure, self.mass)
