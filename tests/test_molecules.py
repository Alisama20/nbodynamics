import numpy as np
import pytest

from verletnbody import (
    Angles,
    Bonds,
    Coulomb,
    External,
    Langevin,
    LennardJones,
    Simulation,
    Torsions,
)

rng = np.random.default_rng(5)
TRIANGLE = np.array([[0.0, 0, 0], [1, 0, 0], [-0.3, 0.95, 0]])
SIDES = np.array([[0, 1], [0, 2], [1, 2]])
MASSES = np.array([16.0, 1, 1])


def lengths(positions, pairs):
    return np.linalg.norm(positions[..., pairs[:, 0], :] - positions[..., pairs[:, 1], :], axis=-1)


def gas(count, side):
    """Triangles with random places, turns and velocities."""
    turns = np.linalg.qr(rng.standard_normal((count, 3, 3)))[0]
    x = (TRIANGLE @ turns + rng.uniform(0, side, (count, 1, 3))).reshape(-1, 3)
    pairs = (SIDES + 3 * np.arange(count)[:, None, None]).reshape(-1, 2)
    return x, rng.standard_normal(x.shape), np.tile(MASSES, count), pairs


def test_bond_with_the_exact_period():
    # Two masses on a spring turn into one with the reduced mass.
    bond = Simulation([[0.0], [1.1]], [[0.0], [0.0]], [1, 3], Bonds([[0, 1]], 12.0, 1.0), order=8)
    period = 2 * np.pi / np.sqrt(12 * (1 + 1 / 3))
    run = bond.run(period / 40, 20)
    np.testing.assert_allclose(run.positions[-1, 1] - run.positions[-1, 0], 0.9, atol=1e-9)


def test_angle_and_torsion_of_known_shapes():
    corner = np.array([[1.0, 0, 0], [0, 0, 0], [0, 2, 0]])
    bent = Angles([[0, 1, 2]], 3.0, np.pi / 3).evaluate(corner, np.ones(3), None)
    assert bent.energy == pytest.approx(1.5 * (np.pi / 6) ** 2)
    turn = np.deg2rad(40)
    chain = np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1], [np.cos(turn), np.sin(turn), 1]])
    terms = np.array([0.3, -1.2, 0.8])
    twist = Torsions([[0, 1, 2, 3]], terms).evaluate(chain, np.ones(4), None)
    assert twist.energy == pytest.approx(terms @ np.cos(turn) ** np.arange(3))


def test_molecule_on_both_sides_of_a_periodic_box():
    x, _, _, pairs = gas(1, 0.0)
    broken = (x + 0.2) % 10
    assert np.ptp(broken) > 5
    for force in (Bonds(pairs, 2.0, 0.9), Angles([[1, 0, 2]], 2.0, 1.0)):
        whole = force.evaluate(x, MASSES, None)
        np.testing.assert_allclose(
            force.evaluate(broken, MASSES, np.full(3, 10.0)).forces, whole.forces
        )
    run = Simulation(broken, 0 * x, MASSES, [], box=10.0, rigid=pairs).run(0.1, 3)
    np.testing.assert_allclose(run.positions, np.broadcast_to(broken, run.positions.shape))


@pytest.mark.parametrize("order", [2, 4, 6])
def test_rigid_molecule_keeps_the_order_of_the_integrator(order):
    trap = External(lambda x: (np.sum(x**4 / 4 + x[:, :1] * x[:, 1:2], axis=1), slope(x)))

    def slope(x):
        cross = np.stack([x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1)
        return -(x**3) - 3 * cross

    _, v, _, _ = gas(1, 0.0)

    def end(steps):
        molecule = Simulation(TRIANGLE, v, [2, 1, 1], trap, rigid=SIDES, order=order)
        return molecule.run(1.0 / steps, steps, steps)

    coarse, fine, exact = (end(steps) for steps in (20, 40, 400))
    errors = [np.linalg.norm(run.positions[-1] - exact.positions[-1]) for run in (coarse, fine)]
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.5)
    np.testing.assert_allclose(
        lengths(fine.positions, SIDES), lengths(TRIANGLE, SIDES)[None].repeat(2, 0), rtol=1e-11
    )
    assert np.ptp(exact.energy) < 1e-3 * exact.kinetic[0]


def test_step_back_with_rigid_distances():
    x, v, masses, pairs = gas(4, 3.0)
    force = Coulomb(np.tile([-2.0, 1, 1], 4), exclude=pairs)
    molecules = Simulation(x, v, masses, force, rigid=pairs)
    start = molecules.run(0.01, 0).velocities[0]
    molecules.run(0.01, 50)
    back = molecules.run(-0.01, 50)
    np.testing.assert_allclose(back.positions[-1], x, atol=1e-9)
    np.testing.assert_allclose(back.velocities[-1], start, atol=1e-9)


def test_pressure_of_a_gas_of_rigid_molecules():
    # Without forces, only the motion of each centre of mass makes pressure.
    x, v, masses, pairs = gas(300, 20.0)
    v /= np.sqrt(masses)[:, None]  # all of them at the same temperature
    run = Simulation(x, v, masses, [], box=20.0, rigid=pairs).run(0.05, 20, 10)
    centres = np.einsum("a,fmak->fmk", MASSES, run.velocities.reshape(3, 300, 3, 3)) / 18
    expected = 18 * np.einsum("fmk,fmk->f", centres, centres)
    np.testing.assert_allclose(2 * run.kinetic + run.virial, expected, rtol=1e-9)
    np.testing.assert_allclose(run.pressure, 300 * run.temperature / 20**3, rtol=0.15)
    np.testing.assert_allclose(run.energy, run.energy[0], rtol=1e-10)


def test_heat_bath_with_rigid_molecules():
    x, _, masses, pairs = gas(300, 20.0)
    bath = Langevin(1.7, friction=1.0)
    molecules = Simulation(x, 0 * x, masses, [], box=20.0, rigid=pairs, bath=bath, seed=1)
    molecules.run(0.1, 100)
    run = molecules.run(0.1, 200)
    assert run.temperature.mean() == pytest.approx(1.7, rel=0.02)
    centres = np.einsum("a,fmak->fmk", MASSES, run.velocities.reshape(201, 300, 3, 3)) / 18
    assert 18 * np.mean(centres**2) == pytest.approx(1.7, rel=0.03)
    np.testing.assert_allclose(
        lengths(run.positions[-1], pairs), np.tile(lengths(TRIANGLE, SIDES), 300), rtol=1e-11
    )


def test_relax_goes_downhill():
    pair = Simulation([[0.0], [0.9]], [[0.0], [0.0]], 1.0, LennardJones(cutoff=np.inf))
    assert pair.relax() == pytest.approx(-1, rel=1e-6)
    assert np.diff(pair.positions[:, 0]) == pytest.approx(2 ** (1 / 6), rel=1e-3)
    x, v, masses, pairs = gas(8, 2.5)
    size = np.tile([1.0, 0, 0], 8)
    force = LennardJones(size, size, cutoff=np.inf, exclude=pairs)
    molecules = Simulation(x, v, masses, force, rigid=pairs)
    before = molecules.run(0.0, 0).potential[0]
    assert molecules.relax() < min(before, 0)
    np.testing.assert_allclose(
        lengths(molecules.positions, pairs), np.tile(lengths(TRIANGLE, SIDES), 8), rtol=1e-11
    )
    # Nothing moves without forces.
    alone = Simulation([[0.0, 0]], [[0.0, 0]], 1.0, LennardJones())
    assert alone.relax() == 0


def test_wrong_molecules():
    with pytest.raises(ValueError, match="twice"):
        Bonds([[1, 1]], 1.0, 1.0)
    with pytest.raises(ValueError, match="2 rows"):
        Torsions([[0, 1, 2, 3]], np.ones((2, 3)))
    with pytest.raises(ValueError, match="three dimensions"):
        Torsions([[0, 1, 2, 3]], [1.0]).evaluate(np.eye(4)[:, :2], np.ones(4), None)
    x = np.zeros((3, 3))
    x[:, 0] = [0, 1, 2]
    with pytest.raises(ValueError, match="more rigid distances"):
        Simulation(x, 0 * x, 1.0, [], rigid=SIDES)
    with pytest.raises(ValueError, match="different particles"):
        Simulation(x, 0 * x, 1.0, [], rigid=[[1, 1]])
    with pytest.raises(ValueError, match="same point"):
        Simulation(0 * x, 0 * x, 1.0, [], rigid=[[0, 1]])
    with pytest.raises(ValueError, match="cannot be joined"):
        Simulation(x, 0 * x, 1.0, [], rigid=[[0, 1]]).merge(0.1)
    fast = Simulation(x, x[:, ::-1] * 1e3, 1.0, [], rigid=[[0, 1], [1, 2]])
    with pytest.raises(FloatingPointError, match="shorter step"):
        fast.run(1.0, 5)
