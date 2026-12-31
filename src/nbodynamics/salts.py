"""Alkali halides, solid and molten, with the potential of Tosi and Fumi."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from nbodynamics.forces import Array, Indices, Shifted

__all__ = ["SALTS", "TosiFumi"]

# Radius (Å), atomic mass, and electrons of the outer shell of each ion.
_IONS = {
    "Li": (0.816, 6.94, 2),
    "Na": (1.170, 22.98976928, 8),
    "K": (1.463, 39.0983, 8),
    "Rb": (1.587, 85.4678, 8),
    "F": (1.179, 18.998403163, 8),
    "Cl": (1.585, 35.45, 8),
    "Br": (1.716, 79.904, 8),
    "I": (1.907, 126.90447, 8),
}
# Length of the repulsion (Å), and dispersion between two cations, between a cation and an
# anion, and between two anions: C in 1e-79 J m^6, and D in 1e-99 J m^8.
_SALTS = {
    "LiF": (0.299, (0.073, 0.8, 14.5), (0.03, 0.6, 17)),
    "LiCl": (0.342, (0.073, 2.0, 111), (0.03, 2.4, 223)),
    "LiBr": (0.353, (0.073, 2.5, 185), (0.03, 3.3, 423)),
    "LiI": (0.430, (0.073, 3.3, 378), (0.03, 5.3, 1060)),
    "NaF": (0.330, (1.68, 4.5, 16.5), (0.8, 3.8, 20)),
    "NaCl": (0.317, (1.68, 11.2, 116), (0.8, 13.9, 233)),
    "NaBr": (0.340, (1.68, 14.0, 196), (0.8, 19, 450)),
    "NaI": (0.386, (1.68, 19.1, 392), (0.8, 31, 1100)),
    "KF": (0.338, (24.3, 19.5, 18.6), (24, 21, 22)),
    "KCl": (0.337, (24.3, 48, 124.5), (24, 73, 250)),
    "KBr": (0.335, (24.3, 60, 206), (24, 99, 470)),
    "KI": (0.355, (24.3, 82, 403), (24, 156, 1130)),
    "RbF": (0.328, (59.4, 31, 18.9), (82, 40, 23)),
    "RbCl": (0.318, (59.4, 79, 130), (82, 134, 260)),
    "RbBr": (0.335, (59.4, 99, 215), (82, 180, 490)),
    "RbI": (0.337, (59.4, 135, 428), (82, 280, 1200)),
}
_JOULE = 1 / 1.602176634e-19  # in eV

#: Names of the salts that :class:`TosiFumi` knows.
SALTS = tuple(_SALTS)


class TosiFumi(Shifted):
    r"""Repulsion and dispersion between the ions of an alkali halide, solid or molten.

    The potential is

    .. math:: b\,(1 + z_i/n_i + z_j/n_j)\,e^{(\sigma_i + \sigma_j - r)/\rho} - C/r^6 - D/r^8,

    in electronvolts and ångströms. Fumi and Tosi (1964) found its parameters from the
    crystals at room temperature. Add :class:`Coulomb` for the charges.

    Parameters
    ----------
    salt
        Name of the salt, one of :data:`SALTS`.
    charges
        Charge of each ion. Only its sign matters here.
    cutoff
        Distance from which there is no force.
    smooth
        If true, the force is zero at the cutoff. If false, it jumps there, and :meth:`tail`
        gives the effect of the rest.
    tail
        If true, the energy and the pressure in a periodic box have that effect. It needs
        ``smooth=False``.

    Attributes
    ----------
    masses
        Mass of each ion, in atomic units.

    Examples
    --------
    Common salt at 1500 K, with the constants for these units:

    >>> import numpy as np
    >>> from nbodynamics import BOLTZMANN, COULOMB, FEMTOSECOND
    >>> from nbodynamics import Coulomb, Langevin, Simulation, crystal
    >>> solid = crystal("rock salt", cells=3, spacing=6.6)
    >>> charges = np.where(solid.kinds == 0, 1, -1)
    >>> ions = TosiFumi("NaCl", charges, cutoff=9.0)
    >>> salt = Simulation(
    ...     solid.positions, 0 * solid.positions, ions.masses,
    ...     [ions, Coulomb(charges, COULOMB, cutoff=9.0)], box=solid.box,
    ...     bath=Langevin(1500 * BOLTZMANN, friction=0.1), seed=1,
    ... )
    >>> run = salt.run(step=2 * FEMTOSECOND, steps=10)
    """

    def __init__(
        self,
        salt: str,
        charges: ArrayLike,
        cutoff: float = 10.0,
        smooth: bool = True,
        tail: bool = False,
    ) -> None:
        if salt not in _SALTS:
            raise ValueError(f"the salt must be one of {', '.join(SALTS)}, got {salt!r}")
        kinds = np.where(np.asarray(charges) > 0, 0, 1)
        self.salt = salt
        self._length, dispersion, quadrupole = _SALTS[salt]
        cation = next(name for name in _IONS if salt.startswith(name))
        ions = _IONS[cation], _IONS[salt.removeprefix(cation)]
        size, mass, shell = np.array(ions).T
        part = np.array([1, -1]) / shell
        repulsion = 0.338e-19 * _JOULE * (1 + np.add.outer(part, part))
        self._repulsion = (repulsion * np.exp(np.add.outer(size, size) / self._length)).ravel()
        table = np.array([0, 1, 1, 2])
        self._sixth = np.array(dispersion)[table] * 1e-79 * 1e60 * _JOULE
        self._eighth = np.array(quadrupole)[table] * 1e-99 * 1e80 * _JOULE
        self.masses = mass[kinds]
        super().__init__(kinds, 2, cutoff, smooth, tail=tail)

    def bare(self, squares: Array, pair: Indices | int) -> tuple[Array, Array]:
        """Energy, and force over distance, before the potential is moved."""
        distance = np.sqrt(squares)
        inverse = 1 / squares
        cube = inverse**3
        wall = self._repulsion.take(pair) * np.exp(-distance / self._length)
        six = self._sixth.take(pair) * cube
        eight = self._eighth.take(pair) * cube * inverse
        strength = wall / (self._length * distance) - (6 * six + 8 * eight) * inverse
        return wall - six - eight, strength
