"""Force between charges, also in a periodic box."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.fft import irfftn, next_fast_len, rfftn
from scipy.special import erf, erfc

from nbodynamics.forces import Array, Indices, Pairwise, Result, check_count

__all__ = ["Coulomb"]


class Coulomb(Pairwise):
    r"""Force between charges, :math:`V = k q_i q_j / r`.

    In a periodic box the sum over all the images is the one of Ewald. The part of the near
    pairs is computed one by one, and the rest on a mesh with a Fourier transform (Essmann et
    al., 1995), so the time grows almost as the number of particles. The box is surrounded by
    a conductor. If the total charge is not zero, a uniform background compensates it.

    Parameters
    ----------
    charges
        Charge of each particle.
    constant
        Constant :math:`k` in the units of the simulation. :data:`nbodynamics.COULOMB` is the
        one for electronvolts, ångströms and charges of the electron.
    cutoff
        In a periodic box, distance from which the mesh does all the work. It changes the time
        but not the result. By default it is chosen from the density.
    tolerance
        Error of the forces in a periodic box, over their typical value in a dense salt.
    exclude
        Pairs of particles that do not feel this force, with one row per pair, such as the
        atoms of the same molecule. Their images in a periodic box still do.

    Examples
    --------
    The energy of each pair of ions in the crystal of the common salt is
    :math:`-1.7476\,k q^2 / d`, with :math:`d` the distance between two ions:

    >>> import numpy as np
    >>> from nbodynamics import crystal
    >>> salt = crystal("rock salt", cells=3, spacing=2.0)
    >>> charges = np.where(salt.kinds == 0, 1, -1)
    >>> force = Coulomb(charges, tolerance=1e-6)
    >>> energy = force.evaluate(salt.positions, np.ones(len(charges)), salt.box).energy
    >>> print(round(2 * energy / len(charges), 4))
    -1.7476
    """

    def __init__(
        self,
        charges: ArrayLike,
        constant: float = 1.0,
        cutoff: float | None = None,
        tolerance: float = 1e-4,
        exclude: ArrayLike | None = None,
    ) -> None:
        super().__init__(np.inf if cutoff is None else cutoff, exclude)
        if not 1e-12 <= tolerance <= 1e-2:
            raise ValueError(f"the tolerance must be from 1e-12 to 1e-2, got {tolerance}")
        self.charges = np.asarray(charges, dtype=np.float64)
        self.constant = float(constant)
        self.tolerance = float(tolerance)
        self._screening = 0.0
        self._mesh: _Mesh | None = None

    def prepare(self, positions: Array, box: Array | None) -> float:
        """Choose the parameters of the sum for a box, and return the cutoff."""
        check_count(self.charges, positions)
        if box is None:
            self._screening = 0.0
            return np.inf
        if len(box) != 3:
            raise ValueError("the charges need three dimensions in a periodic box")
        reach = self.cutoff
        if not np.isfinite(reach):
            # A sphere with some 60 particles takes about the same time as the mesh.
            sphere = (45 / np.pi * np.prod(box) / len(positions)) ** (1 / 3)
            reach = min(float(sphere), float(box.min()) / 2)
        # The error of the near pairs is exp(-(screening * reach)**2).
        self._screening = np.sqrt(-np.log(self.tolerance)) / reach
        if self._mesh is None or not self._mesh.fits(box, self._screening):
            self._mesh = _Mesh(box.copy(), self._screening, self.tolerance)
        return reach

    def profile(
        self, squares: Array, first: Indices, second: Indices, masses: Array
    ) -> tuple[Array, Array]:
        """Energy, and force over distance, of some near pairs."""
        distance = np.sqrt(squares)
        bare = self.constant * self.charges[first] * self.charges[second] / distance
        if not self._screening:
            return bare, bare / squares
        energy = bare * erfc(self._screening * distance)
        cloud = 2 * self._screening / np.sqrt(np.pi) * np.exp(-(self._screening**2) * squares)
        return energy, energy / squares + bare * cloud / distance

    def beyond(self, positions: Array, masses: Array, box: Array | None) -> Result | None:
        """Part of the mesh, of the charge of each particle with itself, and of the background."""
        if box is None or self._mesh is None:
            return None
        forces, energy, virial = self._mesh.evaluate(positions, self.charges)
        # The mesh is not the same everywhere, so it leaves a very small total force.
        forces -= masses[:, None] / masses.sum() * forces.sum(axis=0)
        itself = self._screening / np.sqrt(np.pi) * float(self.charges @ self.charges)
        background = -np.pi / 2 * self.charges.sum() ** 2 / self._screening**2 / np.prod(box)
        energy += float(background) - itself
        virial += 3 * float(background)
        if self.exclude is not None:
            # The mesh has all the pairs, so the ones that are left out are subtracted.
            i, j = self.exclude.pairs.T
            apart = positions[i] - positions[j]
            apart -= box * np.rint(apart / box)
            squares = np.einsum("pk,pk->p", apart, apart)
            distance = np.sqrt(squares)
            bare = self.charges[i] * self.charges[j] / distance
            cloud = 2 * self._screening / np.sqrt(np.pi) * np.exp(-(self._screening**2) * squares)
            part = bare * erf(self._screening * distance)
            strength = part / squares - bare * cloud / distance
            energy -= float(np.sum(part))
            virial -= float(strength @ squares)
            for k in range(3):
                push = strength * apart[:, k]
                forces[:, k] -= np.bincount(i, push, len(forces))
                forces[:, k] += np.bincount(j, push, len(forces))
        return Result(self.constant * forces, self.constant * energy, self.constant * virial)


class _Mesh:
    """Smooth part of the sum of Ewald on a mesh, for one box."""

    def __init__(self, box: Array, screening: float, tolerance: float) -> None:
        self.box, self.screening = box, screening
        # The error of the mesh is some 0.05 * (screening * step)**order. The order is the number
        # of points along each axis for one charge: with more points, the step can be longer.
        self.order = 6
        while self.order < 12 and (tolerance / 0.05) ** (1 / self.order) < 0.3:
            self.order += 2
        step = (tolerance / 0.05) ** (1 / self.order) / screening
        self.shape = tuple(
            next_fast_len(max(self.order, int(np.ceil(length / step))), real=True) for length in box
        )
        modulus = []
        for points in self.shape:
            # Fourier transform of the function that spreads the charge.
            turns = np.outer(np.arange(points), np.arange(self.order)) / points
            wave = np.exp(2j * np.pi * turns) @ _spread(np.zeros(1), self.order)[0][:, 0]
            modulus.append(np.abs(wave) ** 2)
        frequency = [
            np.fft.fftfreq(points, length / points)
            for points, length in zip(self.shape, box, strict=True)
        ]
        half = self.shape[2] // 2 + 1
        frequency[2], modulus[2] = np.abs(frequency[2][:half]), modulus[2][:half]
        x, y, z = np.meshgrid(*frequency, indexing="ij", sparse=True)
        squares = x**2 + y**2 + z**2
        squares[0, 0, 0] = 1.0
        a, b, c = np.meshgrid(*modulus, indexing="ij", sparse=True)
        decay = (np.pi / screening) ** 2 * squares
        self._kernel = np.exp(-decay) / (np.pi * np.prod(box) * squares * a * b * c)
        self._kernel[0, 0, 0] = 0.0
        # Half of the waves are not in the transform of real numbers, so the others count twice.
        twice = np.full(half, 2.0)
        twice[0] = 1.0
        if self.shape[2] % 2 == 0:
            twice[-1] = 1.0
        self._energy = twice / 2 * self._kernel
        self._virial = self._energy * (1 - 2 * decay)

    def fits(self, box: Array, screening: float) -> bool:
        """Tell if the mesh is for this box."""
        return screening == self.screening and np.array_equal(box, self.box)

    def evaluate(self, positions: Array, charges: Array) -> Result:
        """Compute the forces, the energy and the virial, for a constant of one."""
        points = np.array(self.shape)
        scaled = (positions / self.box % 1) * points
        corner = np.floor(scaled)
        weights = [_spread(column, self.order) for column in (scaled - corner).T]
        places = [
            (column.astype(np.intp)[:, None] - np.arange(self.order - 1, -1, -1)) % length
            for column, length in zip(corner.T, self.shape, strict=True)
        ]
        blocks = [slice(k, k + 512) for k in range(0, len(positions), 512)]
        around = [self._places(places, block) for block in blocks]
        spread = np.zeros(int(np.prod(points)))
        for block, place in zip(blocks, around, strict=True):
            x, y, z = (value[:, block].T for value, _ in weights)
            plane = (charges[block, None] * x)[:, :, None] * y[:, None]
            cloud = plane[:, :, :, None] * z[:, None, None]
            spread += np.bincount(place.ravel(), cloud.ravel(), len(spread))
        waves = rfftn(spread.reshape(self.shape))
        power = waves.real**2 + waves.imag**2
        potential = irfftn(waves * self._kernel, self.shape, norm="forward").ravel()
        forces = np.empty_like(positions)
        for block, place in zip(blocks, around, strict=True):
            near = potential.take(place)
            (x, dx), (y, dy), (z, dz) = (
                (value[:, block], slope[:, block]) for value, slope in weights
            )
            line = np.einsum("pabc,cp->pab", near, z)
            slope = np.einsum("pabc,cp->pab", near, dz)
            forces[block, 0] = np.einsum("pab,bp,ap->p", line, y, dx)
            forces[block, 1] = np.einsum("pab,bp,ap->p", line, dy, x)
            forces[block, 2] = np.einsum("pab,bp,ap->p", slope, y, x)
        forces *= -charges[:, None] * points / self.box
        return Result(
            forces, float(np.sum(self._energy * power)), float(np.sum(self._virial * power))
        )

    def _places(self, places: list[Indices], block: slice) -> Indices:
        x, y, z = (place[block] for place in places)
        plane = (x[:, :, None] * self.shape[1] + y[:, None]) * self.shape[2]
        return np.asarray(plane[:, :, :, None] + z[:, None, None])


def _spread(fraction: Array, order: int) -> tuple[Array, Array]:
    """Part of a charge that goes to each point of the mesh, and its slope, with splines.

    The first axis is for the points, from the farthest one on the left of the charge.
    """
    weights = np.stack([1 - fraction, fraction])
    nothing = np.zeros((1, len(fraction)))
    for size in range(3, order + 1):
        lower, upper = np.concatenate([weights, nothing]), np.concatenate([nothing, weights])
        k = np.arange(size)[:, None]
        weights = ((1 + k - fraction) * lower + (fraction + size - 1 - k) * upper) / (size - 1)
    return weights, upper - lower
