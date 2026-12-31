"""Motion of the particles with symplectic integrators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from nbodynamics.bodies import Bodies
from nbodynamics.bonds import Bonded
from nbodynamics.forces import Array, Force, Neighbours, Result, add_forces
from nbodynamics.rigid import Rigid

__all__ = ["Langevin", "Simulation", "Trajectory"]

# Fractions of the step. Each one is a step of velocity Verlet, and the sequence is
# symmetric. Order 4: Suzuki (1990). Orders 6 and 8: Kahan and Li (1997).
_FOURTH = 1 / (4 - 4 ** (1 / 3))
_HALVES = {
    2: [1.0],
    4: [_FOURTH, _FOURTH, 1 - 4 * _FOURTH],
    6: [
        0.39216144400731413928,
        0.33259913678935943860,
        -0.70624617255763935981,
        0.082213596293550800230,
        0.79854399093482996340,
    ],
    8: [
        0.13020248308889008088,
        0.56116298177510838456,
        -0.38947496264484728641,
        0.15884190655515560090,
        -0.39590389413323757734,
        0.18453964097831570709,
        0.25837438768632204729,
        0.29501172360931029887,
        -0.60550853383003451170,
    ],
}
_FRACTIONS = {order: half[:-1] + half[::-1] for order, half in _HALVES.items()}
VOLUME = 25  # steps between two changes of the volume, at constant pressure


@dataclass(frozen=True)
class Langevin:
    r"""Heat bath: friction and random kicks, :math:`-\gamma m v` and noise.

    Parameters
    ----------
    temperature
        Temperature :math:`k_B T`, in units of energy.
    friction
        Rate :math:`\gamma`. Its inverse is the time to forget the velocities.
    """

    temperature: float
    friction: float


@dataclass(frozen=True)
class Trajectory:
    """What a simulation saves. The first axis of each array is the time.

    Attributes
    ----------
    times
        Time of each frame.
    positions, velocities
        Arrays with axes for the frame, the particle and the coordinate. In a periodic box
        the positions go on outside it: use ``positions % box`` to plot them.
    potential, virial
        Potential energy, and the sum of distance times force of the pairs.
    middle
        Kinetic energy in the middle of the steps: the mean of the one before each frame and
        the one after it. The temperature and the pressure come from it.
    masses
        As in :class:`Simulation`.
    boxes
        Lengths of the box, with one row per frame, or None.
    rigid
        Number of rigid distances.
    """

    times: Array
    positions: Array
    velocities: Array
    potential: Array
    virial: Array
    middle: Array
    masses: Array
    boxes: Array | None
    rigid: int = 0

    @property
    def box(self) -> Array | None:
        """Lengths of the box in the last frame, or None. Only a constant pressure changes them."""
        return None if self.boxes is None else np.asarray(self.boxes[-1])

    @property
    def volume(self) -> Array:
        """Volume of the box in each frame."""
        if self.boxes is None:
            raise ValueError("the volume needs a periodic box")
        return np.asarray(np.prod(self.boxes, axis=1))

    @property
    def density(self) -> Array:
        """Total mass over the volume in each frame."""
        return np.asarray(self.masses.sum() / self.volume)

    @property
    def relative(self) -> Array:
        """Positions from the centre of mass, as if it started at the origin and did not move.

        A heat bath also pushes the whole system. Use them to measure the diffusion.
        """
        centre = np.einsum("p,fpk->fk", self.masses, self.positions) / self.masses.sum()
        return np.asarray(self.positions - centre[:, None])

    @property
    def kinetic(self) -> Array:
        """Kinetic energy."""
        squares = np.einsum("fpk,fpk->fp", self.velocities, self.velocities)
        return np.asarray(squares @ self.masses / 2)

    @property
    def energy(self) -> Array:
        """Total energy."""
        return self.kinetic + self.potential

    @property
    def momentum(self) -> Array:
        """Total momentum, with one row per frame."""
        return np.asarray(np.einsum("p,fpk->fk", self.masses, self.velocities))

    @property
    def angular_momentum(self) -> Array:
        """Total angular momentum around the origin: a vector in 3D, and a number in 2D."""
        if self.positions.shape[2] not in (2, 3):
            raise ValueError("the angular momentum needs two or three dimensions")
        x, p = self.positions, self.masses[:, None] * self.velocities
        parts = [
            (x[..., i] * p[..., j] - x[..., j] * p[..., i]).sum(axis=1)
            for i, j in ((1, 2), (2, 0), (0, 1))[-1 if x.shape[2] == 2 else 0 :]
        ]
        return np.asarray(parts[0] if len(parts) == 1 else np.stack(parts, axis=1))

    @property
    def temperature(self) -> Array:
        """Temperature of each frame, in units of energy.

        In a periodic box the total momentum is taken out, with its degrees of freedom. Each
        rigid distance also takes out one.

        It comes from the velocities in the middle of the steps. The ones at the end of a step,
        which are in ``velocities``, miss a part ``(step * frequency)**2 / 4`` of the energy of
        a spring.
        """
        _, count, ndim = self.positions.shape
        free = count * ndim - self.rigid
        if self.boxes is None:
            return np.asarray(2 * self.middle / free)
        drift = np.einsum("fk,fk->f", self.momentum, self.momentum) / (2 * self.masses.sum())
        return np.asarray(2 * (self.middle - drift) / max(free - ndim, 1))

    @property
    def pressure(self) -> Array:
        """Pressure of each frame, from the temperature and the virial. It needs a box."""
        if self.boxes is None:
            raise ValueError("the pressure needs a periodic box")
        _, count, ndim = self.positions.shape
        free = count - self.rigid / ndim
        return np.asarray((free * self.temperature + self.virial / ndim) / self.volume)


class Simulation:
    """Particles that move with some forces.

    The integrator is velocity Verlet, or a sequence of its steps with a higher order. All of
    them are symplectic: the error of the energy stays bounded, and does not grow with time.

    Parameters
    ----------
    positions, velocities
        Arrays with one row per particle, in any number of dimensions.
    masses
        Mass of each particle, or one number for all.
    forces
        One force, or a list of them: :class:`Gravity`, :class:`LennardJones`,
        :class:`Pair` or :class:`External`.
    box
        Length of a periodic box: one number, or one per axis. None is an open space.
    rigid
        Pairs of particles whose distance does not change, with one row per pair, such as the
        atoms of a molecule of water. The step can then be longer.
    order
        Order of the integrator: 2, 4, 6 or 8. They compute the forces 1, 5, 9 and 17 times
        per step.
    bath
        Heat bath. It needs order 2.
    pressure
        Pressure that the box keeps. It needs a bath and a periodic box. The volume then changes
        from time to time, with the method of Monte Carlo, and each molecule moves as a whole.
    seed
        Seed of the random numbers of the bath and the volume.

    Attributes
    ----------
    positions, velocities, masses, time
        The present state.

    Examples
    --------
    A planet around a star:

    >>> import numpy as np
    >>> from nbodynamics import Gravity
    >>> sun_and_planet = Simulation(
    ...     [[0, 0], [1, 0]], [[0, 0], [0, 1]], [1, 1e-9], Gravity(), order=4
    ... )
    >>> orbit = sun_and_planet.run(step=2 * np.pi / 100, steps=100)
    >>> print(orbit.positions[-1, 1].round(5) + 0.0)
    [1. 0.]
    """

    def __init__(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        masses: ArrayLike,
        forces: Force | Sequence[Force],
        *,
        box: ArrayLike | None = None,
        rigid: ArrayLike | None = None,
        order: int = 2,
        bath: Langevin | None = None,
        pressure: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.positions = np.array(positions, dtype=np.float64)
        self.velocities = np.array(velocities, dtype=np.float64)
        if self.positions.ndim != 2 or self.positions.shape != self.velocities.shape:
            raise ValueError(
                "positions and velocities must have one row per particle, got shapes "
                f"{self.positions.shape} and {self.velocities.shape}"
            )
        count, ndim = self.positions.shape
        self.masses = np.array(np.broadcast_to(masses, count), dtype=np.float64)
        if not np.all(self.masses > 0):
            raise ValueError("the masses must be positive")
        if not (np.all(np.isfinite(self.positions)) and np.all(np.isfinite(self.velocities))):
            raise ValueError("the positions and the velocities must be finite")
        self.forces = [forces] if isinstance(forces, Force) else list(forces)
        self.box = None if box is None else np.array(np.broadcast_to(box, ndim), dtype=np.float64)
        if self.box is not None and not np.all(self.box > 0):
            raise ValueError("the box must be positive")
        if order not in _FRACTIONS:
            raise ValueError(f"order must be 2, 4, 6 or 8, got {order}")
        if bath is not None and order != 2:
            raise ValueError("a heat bath needs order 2")
        if pressure is not None and (bath is None or self.box is None):
            raise ValueError("a constant pressure needs a heat bath and a periodic box")
        self.order = order
        self.bath = bath
        self.pressure = pressure
        self.time = 0.0
        self._random = np.random.default_rng(seed)
        self._neighbours: dict[bytes, Neighbours] = {}
        self._rigid: Rigid | None = None
        if rigid is not None and np.size(rigid):
            self._rigid = Rigid(rigid, self.positions, self.masses, self.box)
        self._now = self._evaluate()
        if not np.isfinite(self._now.energy):
            raise ValueError("two particles are at the same point")
        self._bodies: Bodies | None = None
        self._reach = 0.01  # largest change of the logarithm of the volume
        self._tries = self._changes = self._steps = 0

    def run(self, step: float, steps: int, every: int = 1) -> Trajectory:
        """Move the particles, and save the state from time to time.

        A second call goes on from the last state.

        Parameters
        ----------
        step
            Time step.
        steps
            Number of steps.
        every
            Steps between two frames of the trajectory. The first one is the present state.

        Returns
        -------
        Trajectory
            The frames.

        Raises
        ------
        FloatingPointError
            If the energy is not finite, because the step is too long.
        """
        if steps < 0 or every < 1:
            raise ValueError("steps must be zero or more, and every one or more")
        frames = steps // every + 1
        shape = (frames, *self.positions.shape)
        positions, velocities = np.empty(shape), np.empty(shape)
        times, potential, virial, middle = np.empty((4, frames))
        boxes = None if self.box is None else np.empty((frames, len(self.box)))
        self._straighten()
        for index in range(steps + 1):
            if index:
                self._advance(step)
            if index % every == 0:
                frame = index // every
                times[frame] = self.time
                positions[frame], velocities[frame] = self.positions, self.velocities
                potential[frame] = self._now.energy
                virial[frame], middle[frame] = self._measure(step)
                if boxes is not None:
                    boxes[frame] = self.box
        rigid = 0 if self._rigid is None else len(self._rigid)
        masses = self.masses.copy()
        return Trajectory(
            times, positions, velocities, potential, virial, middle, masses, boxes, rigid
        )

    def relax(self, steps: int = 200, reach: float = 0.1) -> float:
        """Move the particles downhill, to take out large forces before a simulation.

        The velocities do not change.

        Parameters
        ----------
        steps
            Largest number of steps. It stops before if they become very short.
        reach
            Distance that the particle with the largest force moves in the first step.

        Returns
        -------
        float
            The potential energy.
        """
        shortest = 1e-6 * reach
        for _ in range(steps):
            largest = np.sqrt(np.einsum("pk,pk->p", self._now.forces, self._now.forces).max())
            if largest == 0 or reach < shortest:
                break
            before, last = self.positions, self._now
            self.positions = before + reach / largest * last.forces
            try:
                if self._rigid is not None:
                    self._rigid.move(before, self.positions)
                self._now = self._evaluate()
                better = self._now.energy < last.energy
            except FloatingPointError:
                better = False
            if better:
                reach *= 1.2
            else:
                self.positions, self._now = before, last
                reach *= 0.2
        return self._now.energy

    def merge(self, radii: ArrayLike) -> Array:
        """Join the particles that touch. The total mass and momentum do not change.

        A new particle takes the place of the first one of its group, so the order is kept.

        Parameters
        ----------
        radii
            Radius of each particle.

        Returns
        -------
        ndarray
            Radius of each particle that is left. The volumes are added, so the density does
            not change.
        """
        radii = np.array(np.broadcast_to(radii, len(self.masses)), dtype=np.float64)
        if self.box is not None or self._rigid is not None:
            raise ValueError(
                "the particles of a periodic box, or with rigid distances, cannot be joined"
            )
        tree = cKDTree(self.positions)
        i, j = tree.query_pairs(2 * float(radii.max()), output_type="ndarray").T
        distance = np.linalg.norm(self.positions[i] - self.positions[j], axis=1)
        touch = distance <= radii[i] + radii[j]
        if not np.any(touch):
            return radii
        i, j = i[touch], j[touch]
        links = coo_array((np.ones(len(i)), (i, j)), shape=(len(radii),) * 2)
        count, group = connected_components(links, directed=False)
        masses = np.bincount(group, self.masses, count)

        def mean(values: Array) -> Array:
            columns = [np.bincount(group, self.masses * x, count) / masses for x in values.T]
            return np.stack(columns, axis=1)

        self.positions, self.velocities = mean(self.positions), mean(self.velocities)
        self.masses = masses
        self._now = self._evaluate()
        return np.asarray(np.cbrt(np.bincount(group, radii**3, count)))

    def _measure(self, step: float) -> tuple[float, float]:
        """Virial, and kinetic energy in the middle of the steps before and after this moment."""
        if self.order > 2:
            step = 0.0  # the velocities at the end of the step do not have that error
        pulls = self._now.forces / self.masses[:, None]
        virial = self._now.virial
        if self._rigid is not None:
            virial += self._rigid.hold(self.positions, self.velocities, pulls, step)
        squares = np.einsum("pk,pk->p", self.velocities, self.velocities)
        squares += step**2 / 4 * np.einsum("pk,pk->p", pulls, pulls)
        return virial, float(self.masses @ squares) / 2

    def _evaluate(self) -> Result:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return add_forces(self.forces, self._neighbours, self.positions, self.masses, self.box)

    def _kick(self, time: float) -> None:
        self.velocities += time * self._now.forces / self.masses[:, None]

    def _drift(self, time: float) -> None:
        before = self.positions
        self.positions = before + time * self.velocities
        if self._rigid is not None:
            self._rigid.move(before, self.positions)
            self.velocities = (self.positions - before) / time

    def _straighten(self) -> None:
        """Take out the part of the velocities that changes the rigid distances."""
        if self._rigid is not None:
            self._rigid.project(self.positions, self.velocities)

    def _advance(self, step: float) -> None:
        for fraction in _FRACTIONS[self.order]:
            part = fraction * step
            self._kick(part / 2)
            if self.bath is None:
                self._drift(part)
            else:
                # With rigid distances, it is the method of Leimkuhler and Matthews (2016).
                self._straighten()
                self._drift(part / 2)
                self._straighten()
                self._exchange_heat(self.bath, part)
                self._straighten()
                self._drift(part / 2)
            self._now = self._evaluate()
            if not np.isfinite(self._now.energy):
                raise FloatingPointError("the simulation is not stable: use a shorter step")
            self._kick(part / 2)
            self._straighten()
        self.time += step
        self._steps += 1
        if self.pressure is not None and self._steps % VOLUME == 0:
            self._change_volume(self.pressure)

    def _change_volume(self, pressure: float) -> None:
        """Try another volume, and keep it with the probability of Metropolis.

        The velocities do not change, nor the shape of the molecules.
        """
        if self.bath is None or self.box is None:
            raise ValueError("a constant pressure needs a heat bath and a periodic box")
        if self._bodies is None:
            self._bodies = Bodies(self._links(), self.positions, self.masses, self.box)
        before, box, last = self.positions, self.box, self._now
        grow = self._reach * self._random.uniform(-1, 1)  # of the logarithm of the volume
        factor = float(np.exp(grow / len(box)))
        self.positions = self._bodies.scale(before, box, factor)
        self._fit(box * factor)
        self._now = self._evaluate()
        work = self._now.energy - last.energy + pressure * float(np.prod(box) * np.expm1(grow))
        cost = work / self.bath.temperature - (self._bodies.number + 1) * grow
        self._tries += 1
        if -cost > np.log(self._random.random()):
            self._changes += 1
        else:
            self.positions, self._now = before, last
            self._fit(box)
        if self._tries == 10:
            # Between a quarter and three quarters of the changes should be accepted.
            if self._changes < 3:
                self._reach /= 1.1
            elif self._changes > 7:
                self._reach = min(1.1 * self._reach, 0.3)
            self._tries = self._changes = 0

    def _fit(self, box: Array) -> None:
        self.box = box
        if self._rigid is not None:
            self._rigid.fit(box)

    def _links(self) -> NDArray[np.intp]:
        """Pairs of particles of the same molecule, from the springs and the rigid distances."""
        links = [] if self._rigid is None else [self._rigid.pairs]
        for force in self.forces:
            if isinstance(force, Bonded):
                rows = force.particles
                links += [rows[:, k : k + 2] for k in range(rows.shape[1] - 1)]
        return np.concatenate([np.empty((0, 2), dtype=np.intp), *links])

    def _exchange_heat(self, bath: Langevin, time: float) -> None:
        """Exact solution of the friction and the noise (Leimkuhler and Matthews, 2013)."""
        keep = np.exp(-bath.friction * time)
        width = np.sqrt((1 - keep**2) * bath.temperature / self.masses)
        noise: NDArray[np.float64] = self._random.standard_normal(self.velocities.shape)
        self.velocities = keep * self.velocities + width[:, None] * noise
