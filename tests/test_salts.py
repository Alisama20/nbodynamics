import numpy as np
import pytest
from scipy.integrate import quad

from verletnbody import COULOMB, SALTS, Coulomb, TosiFumi, crystal

# Side of the cube of each crystal at room temperature, in angstroms.
MEASURED = [4.03, 5.14, 5.5, 6.01, 4.63, 5.64, 5.97, 6.47, 5.34, 6.29, 6.6, 7.07, 5.65, 6.59]
MEASURED += [6.89, 7.35]


@pytest.mark.parametrize(("salt", "side"), list(zip(SALTS, MEASURED, strict=True)))
def test_crystal_has_the_measured_size(salt, side):
    def virial(spacing):
        solid = crystal("rock salt", 3, spacing)
        charges, masses = 1 - 2 * solid.kinds, np.ones(len(solid.kinds))
        ions = TosiFumi(salt, charges, cutoff=solid.box[0] / 2, smooth=False)
        parts = (ions, Coulomb(charges, COULOMB, tolerance=1e-6))
        return sum(part.evaluate(solid.positions, masses, solid.box).virial for part in parts)

    # The pressure is zero somewhere between these sizes.
    assert virial(0.98 * side) > 0 > virial(1.005 * side)


def test_energy_of_common_salt():
    # Fumi and Tosi, with the terms of the closest ions in the crystal.
    salt = TosiFumi("NaCl", [1, -1], cutoff=np.inf)
    r = 2.8
    energy = salt.evaluate(np.array([[0, 0, 0], [r, 0, 0]]), np.ones(2), None).energy
    wall = 0.338e-19 * np.exp((1.170 + 1.585 - r) / 0.317)
    joules = wall - 11.2e-79 / (r * 1e-10) ** 6 - 13.9e-99 / (r * 1e-10) ** 8
    assert energy == pytest.approx(joules / 1.602176634e-19)
    np.testing.assert_allclose(salt.masses, [22.99, 35.45], atol=1e-3)


def test_tail_of_two_kinds():
    charges = np.array([1, -1, -1])
    salt = TosiFumi("KBr", charges, cutoff=8.0, smooth=False)
    density, energy, pressure = 0.03, 0.0, 0.0
    for a in range(3):
        for b in range(3):
            pair = TosiFumi("KBr", [charges[a], charges[b]], cutoff=np.inf)

            def value(r, pair=pair):
                return pair.evaluate(np.array([[0, 0, 0], [r, 0, 0]]), np.ones(2), None)

            outside = quad(lambda r: value(r).energy * r**2, 8, np.inf)[0]
            energy += 2 * np.pi * density / 9 * (outside + 8**3 / 3 * value(8.0).energy)
            push = quad(lambda r: value(r).virial * r**2, 8, np.inf)[0]
            pressure += 2 / 3 * np.pi * density**2 / 9 * push
    assert salt.tail(density) == pytest.approx((energy, pressure), rel=1e-6)


def test_wrong_salt():
    with pytest.raises(ValueError, match="must be one of LiF, LiCl"):
        TosiFumi("CsCl", [1, -1])
