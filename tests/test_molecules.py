import numpy as np
import pytest

from nbodynamics import (
    BOLTZMANN,
    FEMTOSECOND,
    Angles,
    Bonds,
    Coulomb,
    External,
    Langevin,
    LennardJones,
    Molecule,
    Simulation,
    Torsions,
    liquid,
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
    np.testing.assert_allclose(2 * run.middle + run.virial, expected, rtol=1e-9)
    np.testing.assert_allclose(run.pressure, 300 * run.temperature / 20**3, rtol=0.15)
    np.testing.assert_allclose(run.energy, run.energy[0], rtol=1e-10)


def test_heat_bath_with_rigid_molecules():
    x, _, masses, pairs = gas(300, 20.0)
    bath = Langevin(1.7, friction=1.0)
    molecules = Simulation(x, 0 * x, masses, [], box=20.0, rigid=pairs, bath=bath, seed=1)
    molecules.run(0.05, 200)
    run = molecules.run(0.05, 400)
    # Each limit is four times the spread of 56 seeds, or more.
    assert run.temperature.mean() == pytest.approx(1.7, rel=0.04)
    centres = np.einsum("a,fmak->fmk", MASSES, run.velocities.reshape(401, 300, 3, 3)) / 18
    assert 18 * np.mean(centres**2) == pytest.approx(1.7, rel=0.06)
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
    # A first step that is too long for the fixed distances is only tried again.
    before = molecules.relax(steps=0)
    assert molecules.relax(steps=20, reach=50.0) <= before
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


def test_water_has_the_density_and_the_shape_of_the_model():
    water = liquid({"SPC/E": 30}, density=0.9, seed=2)
    assert water.masses.sum() / np.prod(water.box) == pytest.approx(0.9 * 0.602214076)
    assert water.charges.sum() == pytest.approx(0)
    assert list(water.atoms[:3]) == ["O", "H", "H"]
    np.testing.assert_array_equal(water.molecules, np.repeat(np.arange(30), 3))
    distance = lengths(water.positions, water.rigid).reshape(-1, 3)
    # The distance between both hydrogens comes from the angle, 109.47 degrees.
    np.testing.assert_allclose(distance, [[1, 1, 1.63298]] * 30, rtol=1e-5)
    # Two atoms of different molecules are not on top of each other.
    apart = water.positions[:, None] - water.positions
    apart -= water.box * np.rint(apart / water.box)
    other = water.molecules[:, None] != water.molecules
    assert np.linalg.norm(apart, axis=2)[other].min() > 1


def test_energy_of_two_molecules_of_water():
    water = liquid({"TIP3P": 2}, density=0.01, seed=1)
    x, q = water.positions, water.charges
    x[3:] += x[0] - x[3] + [2.7, 0.8, 0.3]
    r = np.linalg.norm(x[:3, None] - x[None, 3:], axis=2)
    ratio = (3.1507 / np.array([r[0, 0], water.forces[0].cutoff])) ** 6
    # Lennard-Jones is moved so that it is zero at the cutoff.
    near, end = 4 * 0.1521 * 4.184 / 96.48533212 * (ratio**2 - ratio)
    exact = 14.3996454784 * np.sum(np.outer(q[:3], q[3:]) / r) + near - end
    result = [force.evaluate(x, water.masses, None).energy for force in water.forces]
    assert sum(result) == pytest.approx(exact, rel=1e-9)


def test_mixture_with_bonds_angles_and_torsions():
    salt = liquid({"nitrate": 4, "sodium": 3, "potassium": 1}, density=1.7, seed=3)
    assert salt.charges.sum() == pytest.approx(0)
    assert sorted(set(salt.atoms)) == ["K", "N", "Na", "O"]
    assert len(salt.rigid) == 0
    bonds, angles, torsions = salt.forces[2:]
    assert [len(force.particles) for force in (bonds, angles, torsions)] == [12, 12, 4]
    fluid = Simulation(
        salt.positions,
        0 * salt.positions,
        salt.masses,
        salt.forces,
        box=salt.box,
        rigid=salt.rigid,
        bath=Langevin(700 * BOLTZMANN, friction=0.5),
        seed=1,
    )
    fluid.run(FEMTOSECOND, 300, 300)
    fluid.bath = None
    run = fluid.run(FEMTOSECOND, 200, 10)
    assert np.ptp(run.energy) < 0.01 * run.kinetic.mean()
    # A nitrate stays almost flat.
    parts = run.positions[-1, :16].reshape(4, 4, 3)
    sides = parts[:, 1:] - parts[:, :1]
    height = np.abs(np.linalg.det(sides)) / np.prod(np.linalg.norm(sides, axis=2), axis=1)
    assert height.max() < 0.6


def test_own_molecule():
    # Two torsions with a different number of terms, and no charges.
    chain = np.array([[1.0, 1, 0], [0, 0, 0], [0, 0, 1.5], [1, -1, 1.5]])
    names, ones = ["C"] * 4, [1.0] * 4
    none = [0.0] * 4
    torsions = [(0, 1, 2, 3, [1.0, 2.0]), (3, 2, 1, 0, [0.0, 0.0, 3.0])]
    butane = Molecule(names, chain, ones, none, [0.01] * 4, [3.9] * 4, torsions=torsions)
    box = liquid({butane: 2}, density=0.2, seed=1)
    assert len(box.forces) == 2
    np.testing.assert_allclose(box.forces[1].terms, [[1, 2, 0], [0, 0, 3]] * 2)


def test_wrong_liquids():
    with pytest.raises(ValueError, match=r"SPC/E.*got 'wine'"):
        liquid({"wine": 3}, 1.0)
    with pytest.raises(ValueError, match="zero or more"):
        liquid({"SPC/E": -1}, 1.0)
    with pytest.raises(ValueError, match="some molecules"):
        liquid({"SPC/E": 0}, 1.0)
    with pytest.raises(ValueError, match="positions must have shape"):
        Molecule(["O"], [0.0, 0, 0], [1.0], [0.0], [0.0], [0.0])
    with pytest.raises(ValueError, match="charges must have 1 values"):
        Molecule(["O"], [[0.0, 0, 0]], [1.0], [0.0, 1.0], [0.0], [0.0])


def test_temperature_of_a_spring():
    # With one over the frequency as the step, the motion is the same after 6 steps. The energy of
    # the spring and the kinetic one in the middle of the steps have then the same mean, and the
    # velocities at the end of the steps have only 1 - (step * frequency)**2 / 4 of it.
    step = 0.5**0.5
    start = [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]]
    pair = Simulation(start, np.zeros((2, 3)), np.ones(2), [Bonds([(0, 1)], 1.0, 1.0)])
    run = pair.run(step, 5)
    assert run.middle.mean() == pytest.approx(run.potential.mean(), rel=1e-12)
    assert run.kinetic.mean() == pytest.approx(0.75 * run.potential.mean(), rel=1e-12)


def test_temperature_and_pressure_of_a_bath_with_springs():
    # A gas of pairs in one dimension, with a long step for their springs. The pressure is the
    # one of an ideal gas of pairs, because the bath is exact for a spring with any step.
    count, length = 400, 1000.0
    x = np.repeat(rng.uniform(0, length, count), 2) + np.tile([0.0, 1.0], count)
    pairs = np.arange(2 * count).reshape(-1, 2)
    bath = Langevin(1.5, friction=0.5)
    springs = Bonds(pairs, 1.0, 0.0)
    gas = Simulation(x[:, None], 0 * x[:, None], 1.0, springs, box=length, bath=bath, seed=1)
    gas.run(0.7, 100, 100)
    run = gas.run(0.7, 2000, 2)
    assert run.temperature.mean() == pytest.approx(1.5, rel=0.01)
    assert run.pressure.mean() == pytest.approx(count * 1.5 / length, rel=0.03)
