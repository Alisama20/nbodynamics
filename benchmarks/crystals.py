"""Size of the cube of 16 crystals with the potential of Tosi and Fumi, against measurements.

The potential was made from these crystals, so this checks the parameters and the forces. The
simulation is at 0 K and the measurements at room temperature, where the crystals are some
0.5 to 1 % larger.

Measurements: https://en.wikipedia.org/wiki/Lattice_constant
"""

import numpy as np
from scipy.optimize import brentq

from verletnbody import COULOMB, SALTS, Coulomb, TosiFumi, crystal

# In angstroms, in the order of SALTS.
MEASURED = [
    *(4.03, 5.14, 5.50, 6.01),  # Li with F, Cl, Br and I
    *(4.63, 5.64, 5.97, 6.47),  # Na
    *(5.34, 6.29, 6.60, 7.07),  # K
    *(5.65, 6.59, 6.89, 7.35),  # Rb
]


def pressure(spacing, salt):
    """Pressure of a crystal at rest, from its virial."""
    solid = crystal("rock salt", 5, spacing)
    charges = 1 - 2 * solid.kinds
    ions = TosiFumi(salt, charges, cutoff=solid.box[0] / 2, smooth=False)
    volume, masses = np.prod(solid.box), np.ones(len(charges))
    virial = ions.evaluate(solid.positions, masses, solid.box).virial
    virial += Coulomb(charges, COULOMB).evaluate(solid.positions, masses, solid.box).virial
    return virial / (3 * volume) + ions.tail(len(charges) / volume)[1]


def main():
    print("salt   simulation  measurement")
    errors = []
    for salt, measured in zip(SALTS, MEASURED, strict=True):
        size = brentq(pressure, 0.93 * measured, 1.03 * measured, args=(salt,), xtol=1e-4)
        errors.append(size / measured - 1)
        print(f"{salt:5s}  {size:10.3f}  {measured:11.2f}  {errors[-1]:+.1%}")
    print(f"mean {np.mean(errors):+.1%}, from {min(errors):+.1%} to {max(errors):+.1%}")


if __name__ == "__main__":
    main()
