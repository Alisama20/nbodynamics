"""Liquids of molecules, such as water or solar salt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from nbodynamics.bonds import Angles, Bonds, Torsions
from nbodynamics.charges import Coulomb
from nbodynamics.crystals import crystal
from nbodynamics.forces import Array, Force, Indices, LennardJones
from nbodynamics.simulation import Simulation
from nbodynamics.units import BOLTZMANN, COULOMB, GRAM

__all__ = ["MOLECULES", "Liquid", "Molecule", "liquid"]

_KJ = 1 / 96.48533212  # one kJ/mol in eV
_KCAL = 4.184 * _KJ


@dataclass(frozen=True, eq=False)
class Molecule:
    """Atoms of a molecule or an ion, and the forces between them.

    The units are electronvolts, ångströms, atomic masses, charges of the electron and radians.
    The atoms of different molecules act on each other with :class:`LennardJones` and
    :class:`Coulomb`. The ones of the same molecule, only with the forces that are given here.

    Parameters
    ----------
    atoms
        Name of each atom.
    positions
        Positions of the atoms, with one row for each one.
    masses, charges
        Mass and charge of each atom.
    epsilon, sigma
        Depth and size of Lennard-Jones for each atom.
    rigid
        Pairs of atoms whose distance does not change.
    bonds
        Springs: both atoms, the stiffness and the length, as in :class:`Bonds`.
    angles
        Three atoms, the stiffness and the angle, as in :class:`Angles`.
    torsions
        Four atoms and the terms, as in :class:`Torsions`.
    """

    atoms: Sequence[str]
    positions: ArrayLike
    masses: Sequence[float]
    charges: Sequence[float]
    epsilon: Sequence[float]
    sigma: Sequence[float]
    rigid: Sequence[tuple[int, int]] = ()
    bonds: Sequence[tuple[int, int, float, float]] = ()
    angles: Sequence[tuple[int, int, int, float, float]] = ()
    torsions: Sequence[tuple[int, int, int, int, Sequence[float]]] = ()

    def __post_init__(self) -> None:
        count = len(self.atoms)
        if np.shape(self.positions) != (count, 3):
            raise ValueError(f"positions must have shape {(count, 3)}")
        for name in ("masses", "charges", "epsilon", "sigma"):
            if len(getattr(self, name)) != count:
                raise ValueError(f"{name} must have {count} values")


class Liquid(NamedTuple):
    """A box with molecules, with what :class:`Simulation` needs.

    Attributes
    ----------
    positions, masses
        Position and mass of each atom.
    forces
        List of forces.
    box
        Lengths of the box.
    rigid
        Pairs of atoms whose distance does not change.
    atoms
        Name of each atom.
    charges
        Charge of each atom.
    molecules
        Number of the molecule of each atom.
    """

    positions: Array
    masses: Array
    forces: list[Force]
    box: Array
    rigid: Indices
    atoms: NDArray[np.str_]
    charges: Array
    molecules: Indices


def _water(
    length: float, angle: float, charge: float, epsilon: float, sigma: float, **shape: object
) -> Molecule:
    half = np.deg2rad(angle) / 2
    side = length * np.array([[np.sin(half), np.cos(half), 0], [-np.sin(half), np.cos(half), 0]])
    return Molecule(
        ["O", "H", "H"],
        np.concatenate([np.zeros((1, 3)), side]),
        [15.999, 1.008, 1.008],
        [-2 * charge, charge, charge],
        [epsilon, 0, 0],
        [sigma, 0, 0],
        **shape,  # type: ignore[arg-type]
    )


def _ion(name: str, mass: float, epsilon: float, sigma: float) -> Molecule:
    return Molecule([name], np.zeros((1, 3)), [mass], [1.0], [epsilon], [sigma])


def _groups(mass: float, epsilon: float, sigma: float, length: float = 0.0) -> Molecule:
    """One group of atoms, or two of them at a distance. The energy is in kelvins."""
    ends = [0.0] if length == 0 else [-length / 2, length / 2]
    count = len(ends)
    return Molecule(
        ["C"] * count,
        [[end, 0.0, 0.0] for end in ends],
        [mass] * count,
        [0.0] * count,
        [epsilon * BOLTZMANN] * count,
        [sigma] * count,
        rigid=[(0, 1)] if count == 2 else (),
    )


_SIDES = [(0, 1), (0, 2), (1, 2)]
_TURNS = np.deg2rad([0, 120, 240])
_OXYGENS = 1.2676 * np.stack([np.cos(_TURNS), np.sin(_TURNS), 0 * _TURNS], axis=1)

#: Molecules that :func:`liquid` knows. The waters are SPC/E (Berendsen et al., 1987), TIP3P
#: (Jorgensen et al., 1983) and SPC/Fw, whose bonds move (Wu et al., 2006). The ions of solar
#: salt, ``"nitrate"``, ``"sodium"`` and ``"potassium"``, are the ones of Anagnostopoulos et al.
#: (2019). They are for molten salts, and not for solutions in water. ``"methane"``, ``"ethane"``
#: and ``"ethylene"`` are the ones of TraPPE (Martin and Siepmann, 1998; Wick et al., 2000), where
#: a carbon and its hydrogens are one atom.
MOLECULES: Mapping[str, Molecule] = {
    "SPC/E": _water(1.0, 109.47, 0.4238, 0.650 * _KJ, 3.166, rigid=_SIDES),
    "TIP3P": _water(0.9572, 104.52, 0.417, 0.1521 * _KCAL, 3.1507, rigid=_SIDES),
    "SPC/Fw": _water(
        1.012,
        113.24,
        0.41,
        0.1554253 * _KCAL,
        3.165492,
        bonds=[(0, k, 1059.162 * _KCAL, 1.012) for k in (1, 2)],
        angles=[(1, 0, 2, 75.90 * _KCAL, np.deg2rad(113.24))],
    ),
    "nitrate": Molecule(
        ["N", "O", "O", "O"],
        np.concatenate([np.zeros((1, 3)), _OXYGENS]),
        [14.007, 15.999, 15.999, 15.999],
        [0.95, -0.65, -0.65, -0.65],
        [0.004017509, 0.003469129, 0.003469129, 0.003469129],
        [3.431, 3.285, 3.285, 3.285],
        bonds=[(0, k, 1050 * _KCAL, 1.2676) for k in (1, 2, 3)],
        angles=[(i, 0, j, 210 * _KCAL, 2 * np.pi / 3) for i, j in ((1, 2), (1, 3), (2, 3))],
        torsions=[(0, 1, 2, 3, (120 * _KCAL, -120 * _KCAL))],
    ),
    "methane": _groups(16.043, 148.0, 3.73),
    "ethane": _groups(15.035, 98.0, 3.75, 1.54),
    "ethylene": _groups(14.027, 85.0, 3.675, 1.33),
    "sodium": _ion("Na", 22.98976928, 0.0066373, 2.407),
    "potassium": _ion("K", 39.0983, 0.004336, 3.188),
}


def liquid(
    contents: Mapping[str | Molecule, int],
    density: float,
    cutoff: float = 9.0,
    seed: int | None = None,
) -> Liquid:
    """Make a periodic box with molecules, without two of them on top of each other.

    They start at the places of a crystal, each one with a random turn, and then move downhill.
    Heat them for some picoseconds before a measurement.

    Parameters
    ----------
    contents
        Number of molecules of each kind. The kinds are names of :data:`MOLECULES`, or a
        :class:`Molecule`.
    density
        Density, in g/cm³.
    cutoff
        Distance from which there is no force of Lennard-Jones, and from which the mesh does
        the electric forces. In a small box, it is 45 % of the box.
    seed
        Seed of the random numbers.

    Returns
    -------
    Liquid
        The positions, the masses, the forces and the box.

    Examples
    --------
    Water at 298 K, with a step of 2 fs:

    >>> from nbodynamics import BOLTZMANN, FEMTOSECOND, Langevin, Simulation
    >>> water = liquid({"SPC/E": 64}, density=0.997, seed=1)
    >>> bath = Langevin(298 * BOLTZMANN, friction=0.05)
    >>> simulation = Simulation(
    ...     water.positions, 0 * water.positions, water.masses, water.forces,
    ...     box=water.box, rigid=water.rigid, bath=bath, seed=1,
    ... )
    >>> run = simulation.run(step=2 * FEMTOSECOND, steps=10)
    """
    kinds: list[Molecule] = []
    for kind, number in contents.items():
        if isinstance(kind, str):
            if kind not in MOLECULES:
                raise ValueError(
                    f"the molecule must be one of {', '.join(MOLECULES)}, got {kind!r}"
                )
            kind = MOLECULES[kind]
        if number < 0:
            raise ValueError(f"the number of molecules must be zero or more, got {number}")
        kinds += [kind] * number
    if not kinds or not density > 0:
        raise ValueError("a liquid needs some molecules and a positive density")
    random = np.random.default_rng(seed)
    masses = np.concatenate([kind.masses for kind in kinds])
    side = float(np.cbrt(masses.sum() / (density * GRAM)))
    places = random.permutation(_places(len(kinds)))[: len(kinds)] * side
    turns = Rotation.from_quat(random.standard_normal((len(kinds), 4)))
    sizes = [len(kind.atoms) for kind in kinds]
    starts = np.cumsum([0, *sizes[:-1]])
    positions = np.concatenate(
        [
            place + turn.apply(np.asarray(kind.positions, dtype=np.float64))
            for place, turn, kind in zip(places, turns, kinds, strict=True)
        ]
    )

    def rows(name: str, size: int) -> tuple[Indices, list[tuple[float, ...]]]:
        """Collect the atoms and the constants of one kind of force."""
        found = [
            (np.add(row[:size], start), row[size:])
            for kind, start in zip(kinds, starts, strict=True)
            for row in getattr(kind, name)
        ]
        atoms = np.array([atoms for atoms, _ in found], dtype=np.intp).reshape(-1, size)
        return atoms, [constants for _, constants in found]

    inside = [
        (start + i, start + j)
        for start, size in zip(starts, sizes, strict=True)
        for i, j in combinations(range(size), 2)
    ]
    exclude = np.array(inside, dtype=np.intp).reshape(-1, 2)
    charges = np.concatenate([kind.charges for kind in kinds])
    reach = min(cutoff, 0.45 * side)  # the rest is the margin of the list of neighbours
    forces: list[Force] = [
        LennardJones(
            np.concatenate([kind.epsilon for kind in kinds]),
            np.concatenate([kind.sigma for kind in kinds]),
            cutoff=reach,
            smooth=False,
            exclude=exclude,
            tail=True,
        )
    ]
    if np.any(charges):
        forces.append(Coulomb(charges, COULOMB, cutoff=reach, exclude=exclude))
    bonds, springs = rows("bonds", 2)
    if springs:
        forces.append(Bonds(bonds, *np.transpose(springs)))
    angles, springs = rows("angles", 3)
    if springs:
        forces.append(Angles(angles, *np.transpose(springs)))
    torsions, series = rows("torsions", 4)
    if series:
        length = max(len(terms) for (terms,) in series)  # type: ignore[arg-type]
        padded = [[*terms, *[0.0] * (length - len(terms))] for (terms,) in series]  # type: ignore
        forces.append(Torsions(torsions, padded))
    rigid = rows("rigid", 2)[0]
    box = np.full(3, side)
    start = Simulation(positions, 0 * positions, masses, forces, box=box, rigid=rigid)
    start.relax()
    return Liquid(
        start.positions,
        masses,
        forces,
        box,
        rigid,
        np.concatenate([kind.atoms for kind in kinds]),
        charges,
        np.repeat(np.arange(len(kinds)), sizes),
    )


def _places(count: int) -> Array:
    """Places in a cube of side one, as far as possible from each other."""
    best, apart = np.zeros((1, 3)), 0.0
    for name, sites, near in (
        ("simple cubic", 1, 1.0),
        ("bcc", 2, np.sqrt(3) / 2),
        ("fcc", 4, np.sqrt(1 / 2)),
    ):
        cells = int(np.ceil(np.cbrt(count / sites) - 1e-9))
        if near / cells > apart:
            best, apart = crystal(name, cells, 1 / cells).positions, near / cells
    return best
