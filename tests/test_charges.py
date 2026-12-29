import numpy as np
import pytest
from scipy.special import erfc

from nbodynamics import Coulomb, LennardJones, Simulation, crystal

rng = np.random.default_rng(5)
BOX = np.array([7.0, 8.0, 9.0])
MADELUNG = {
    "rock salt": (1.747564594633, 1 / 2),
    "cesium chloride": (1.762674773071, np.sqrt(3) / 2),
    "zinc blende": (1.638055053389, np.sqrt(3) / 4),
}


def ions(count=40):
    return rng.uniform(0, BOX, (count, 3)), rng.uniform(-1, 1, count), rng.uniform(1, 2, count)


def slow_sum(x, charges, box, screening=1.1, waves=14):
    """Sum of Ewald without a mesh and without a cutoff."""
    forces, energy = np.zeros_like(x), 0.0
    apart = x[:, None] - x[None]
    for image in np.ndindex(5, 5, 5):
        d = apart + box * (np.array(image) - 2)
        r = np.linalg.norm(d, axis=2)
        r = np.where(r > 0, r, np.inf)
        product = np.outer(charges, charges)
        near = product * erfc(screening * r) / r
        energy += np.sum(near) / 2
        cloud = product * 2 * screening / np.sqrt(np.pi) * np.exp(-((screening * r) ** 2))
        forces += np.sum(((near + cloud) / r**2)[..., None] * np.where(r[..., None] < 1e9, d, 0), 1)
    steps = np.array(list(np.ndindex((2 * waves + 1,) * 3))) - waves
    k = 2 * np.pi * steps[np.any(steps, axis=1)] / box
    squares = np.sum(k**2, axis=1)
    weight = 4 * np.pi / np.prod(box) / squares * np.exp(-squares / (4 * screening**2))
    phase = np.exp(1j * x @ k.T)
    total = charges @ phase
    energy += np.sum(weight * np.abs(total) ** 2) / 2
    forces += charges[:, None] * ((phase * total.conj()).imag * weight @ k)
    energy -= screening / np.sqrt(np.pi) * np.sum(charges**2)
    energy -= np.pi / 2 * np.sum(charges) ** 2 / screening**2 / np.prod(box)
    return energy, forces


def test_two_charges_without_a_box():
    result = Coulomb([2, -3], constant=5).evaluate(np.array([[0.0], [2.0]]), np.ones(2), None)
    assert result.energy == pytest.approx(-15)
    np.testing.assert_allclose(result.forces, [[7.5], [-7.5]])
    assert result.virial == pytest.approx(-15)


@pytest.mark.parametrize("name", MADELUNG)
def test_constant_of_madelung(name):
    exact, distance = MADELUNG[name]
    solid = crystal(name, 3, 2.0)
    charges = 1 - 2 * solid.kinds
    result = Coulomb(charges, tolerance=1e-9).evaluate(
        solid.positions, np.ones(len(charges)), solid.box
    )
    energy = -2 * result.energy / len(charges) * 2 * distance
    assert energy == pytest.approx(exact, rel=1e-8)
    assert np.abs(result.forces).max() < 1e-8


def test_crystal_of_electrons_with_a_background():
    solid = crystal("bcc", 3, 1.0)
    count = len(solid.positions)
    force = Coulomb(np.ones(count), tolerance=1e-9)
    energy = force.evaluate(solid.positions, np.ones(count), solid.box).energy / count
    assert energy * (3 / (8 * np.pi)) ** (1 / 3) == pytest.approx(-0.895929255682, rel=1e-8)


def test_box_against_the_sum_without_a_mesh():
    x, charges, masses = ions()
    energy, forces = slow_sum(x, charges, BOX)
    result = Coulomb(charges, tolerance=1e-10).evaluate(x + 3 * BOX, masses, BOX)
    assert result.energy == pytest.approx(energy, rel=1e-9)
    np.testing.assert_allclose(result.forces, forces, atol=1e-9 * np.abs(forces).max())


def test_virial_is_the_derivative_with_the_size_of_the_box():
    x, charges, masses = ions()
    force = Coulomb(charges, tolerance=1e-10)
    h = 1e-4
    up, down = (force.evaluate(x * s, masses, BOX * s).energy for s in (1 + h, 1 - h))
    assert force.evaluate(x, masses, BOX).virial == pytest.approx((down - up) / (2 * h), rel=1e-6)


@pytest.mark.parametrize("tolerance", [1e-2, 1e-4, 1e-7])
@pytest.mark.parametrize("cutoff", [None, 7.0, 10.0])
def test_error_is_the_tolerance(tolerance, cutoff):
    solid = crystal("rock salt", 4, 5.6)
    x = solid.positions + rng.normal(scale=0.4, size=solid.positions.shape)
    charges, masses = 1 - 2 * solid.kinds, np.ones(len(x))
    exact = Coulomb(charges, tolerance=1e-10).evaluate(x, masses, solid.box)
    result = Coulomb(charges, cutoff=cutoff, tolerance=tolerance).evaluate(x, masses, solid.box)
    error = np.linalg.norm(result.forces - exact.forces) / np.linalg.norm(exact.forces)
    assert tolerance / 10 < error < 1.6 * tolerance


def test_energy_and_momentum_do_not_change():
    solid = crystal("rock salt", 2, 2.6)
    charges, masses = 1 - 2 * solid.kinds, 1.0 + solid.kinds
    v = rng.normal(scale=0.3, size=solid.positions.shape)
    v -= masses @ v / masses.sum()
    forces = [LennardJones(cutoff=2.5), Coulomb(charges, tolerance=1e-5)]
    run = Simulation(solid.positions, v, masses, forces, box=solid.box).run(0.002, 400)
    assert np.ptp(run.energy) < 1e-3 * run.kinetic.mean()
    assert np.abs(run.momentum).max() < 1e-10


def test_wrong_charges():
    x, charges, masses = ions(10)
    with pytest.raises(ValueError, match="for 9 particles, and there are 10"):
        Coulomb(charges[:9]).evaluate(x, masses, BOX)
    with pytest.raises(ValueError, match="three dimensions"):
        Coulomb(charges).evaluate(x[:, :2], masses, BOX[:2])
    with pytest.raises(ValueError, match="tolerance must be"):
        Coulomb(charges, tolerance=0.1)
    with pytest.raises(ValueError, match="more than half of the box"):
        Coulomb(charges, cutoff=4).evaluate(x, masses, BOX)


def test_pairs_that_are_left_out_of_a_periodic_box():
    x, charges, masses = ions()
    pairs = np.array([[0, 1], [5, 3], [0, 9]])
    energy, forces = slow_sum(x, charges, BOX)[:2]
    for i, j in pairs:
        apart = x[i] - x[j]
        apart -= BOX * np.rint(apart / BOX)
        r = np.linalg.norm(apart)
        energy -= charges[i] * charges[j] / r
        forces[i] -= charges[i] * charges[j] * apart / r**3
        forces[j] += charges[i] * charges[j] * apart / r**3
    result = Coulomb(charges, tolerance=1e-8, exclude=pairs).evaluate(x, masses, BOX)
    assert result.energy == pytest.approx(energy, rel=1e-6)
    np.testing.assert_allclose(result.forces, forces, atol=1e-6 * np.abs(forces).max())
    # The virial is still the derivative of the energy with the size.
    h = 1e-5
    change = [
        Coulomb(charges, tolerance=1e-8, exclude=pairs).evaluate(x * s, masses, BOX * s).energy
        for s in (1 - h, 1 + h)
    ]
    assert result.virial == pytest.approx((change[0] - change[1]) / (2 * h), rel=1e-4)
