import numpy as np
import pytest
from scipy.integrate import quad

from nbodynamics import (
    BAR,
    BOLTZMANN,
    FEMTOSECOND,
    Bonds,
    Coulomb,
    Langevin,
    LennardJones,
    Simulation,
    crystal,
    liquid,
    radial_distribution,
)
from nbodynamics.bodies import Bodies
from nbodynamics.forces import Neighbours, add_forces

rng = np.random.default_rng(11)


def error(values, blocks=20):
    """Standard error of the mean of a series, from the means of its blocks."""
    parts = np.array_split(values, blocks)
    return np.std([part.mean() for part in parts], ddof=1) / blocks**0.5


def test_volume_of_an_ideal_gas(monkeypatch):
    # The volume follows a gamma distribution: its mean is (N + 1) T / p, and its variance
    # (N + 1) (T / p)**2. To change it more often does not change that.
    monkeypatch.setattr("nbodynamics.simulation.VOLUME", 1)
    count, heat, pressure = 9, 1.5, 0.3
    x = rng.uniform(0, 4, (count, 3))
    bath = Langevin(heat, friction=1.0)
    gas = Simulation(x, 0 * x, 1.0, [], box=4.0, bath=bath, pressure=pressure, seed=2)
    gas.run(0.01, 1000, 1000)
    volume = gas.run(0.01, 20_000).volume
    assert volume.mean() == pytest.approx((count + 1) * heat / pressure, abs=4 * error(volume))
    assert volume.std() == pytest.approx((count + 1) ** 0.5 * heat / pressure, rel=0.06)


def test_length_of_a_line_of_atoms(monkeypatch):
    # Each atom of a line only feels the next one, so there is an exact solution. The distance r
    # between two of them has the probability exp(-(V(r) + p r) / T).
    monkeypatch.setattr("nbodynamics.simulation.VOLUME", 5)
    count, heat, pressure = 8, 0.6, 1.0
    force = LennardJones(cutoff=1.9)

    def moment(power):
        def weight(r):
            energy = force.profile(np.array([r * r]), np.zeros(1, int), np.zeros(1, int), None)[0]
            energy = energy[0] if r < force.cutoff else 0.0
            return r**power * np.exp(-(energy + pressure * r) / heat)

        return quad(weight, 0.5, 1.9)[0] + quad(weight, 1.9, 20)[0]

    mean = moment(1) / moment(0)
    spread = moment(2) / moment(0) - mean**2
    exact = count * mean + spread / mean
    x = 1.2 * np.arange(count)[:, None]
    bath = Langevin(heat, friction=1.0)
    line = Simulation(x, 0 * x, 1.0, force, box=1.2 * count, bath=bath, pressure=pressure, seed=3)
    line.run(0.01, 2000, 2000)
    run = line.run(0.01, 40_000, 5)
    assert run.volume.mean() == pytest.approx(exact, abs=4 * error(run.volume))
    assert error(run.volume) < 0.02 * exact  # 28 seeds differ by 1.2 %
    assert run.pressure.mean() == pytest.approx(pressure, abs=4 * error(run.pressure))


def test_gas_of_molecules_at_constant_pressure(monkeypatch):
    # Rigid ones, and others with springs, and some of them on both sides of the box.
    monkeypatch.setattr("nbodynamics.simulation.VOLUME", 2)
    count, heat, pressure = 12, 1.0, 0.2
    x = np.repeat(rng.uniform(0, 5, (count, 1, 3)), 3, axis=1)
    x += [[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]
    first = 3 * np.arange(count)
    pairs = np.concatenate([np.stack([first, first + k], axis=1) for k in (1, 2)])
    x = x.reshape(-1, 3) % 5.0
    half = pairs[:, 0] < 18
    bath = Langevin(heat, friction=1.0)
    gas = Simulation(
        x,
        0 * x,
        1.0,
        Bonds(pairs[~half], 100.0, 1.0),
        box=5.0,
        rigid=pairs[half],
        bath=bath,
        pressure=pressure,
        seed=4,
    )
    gas.run(0.02, 500, 500)
    run = gas.run(0.02, 8000, 2)
    exact = (count + 1) * heat / pressure
    assert run.volume.mean() == pytest.approx(exact, abs=4 * error(run.volume))
    assert np.ptp(run.volume) > exact
    apart = run.positions[:, pairs[:, 0]] - run.positions[:, pairs[:, 1]]
    apart -= run.boxes[:, None] * np.rint(apart / run.boxes[:, None])
    distance = np.linalg.norm(apart, axis=2)
    np.testing.assert_allclose(distance[:, half], 1, rtol=1e-9)
    assert distance[:, ~half].std() == pytest.approx(0.1, rel=0.1)


def test_molecules_that_grow_with_the_box():
    # A chain that is longer than the box, with its atoms in any image of it.
    box = np.array([4.0, 5.0, 6.0])
    chain = np.cumsum(rng.normal(0.8, 0.1, (12, 3)), axis=0)
    chain -= chain.mean(axis=0)
    links = np.stack([np.arange(11), np.arange(1, 12)], axis=1)
    images = rng.integers(-2, 3, (12, 3))
    body = Bodies(links[rng.permutation(11)], chain + images * box, np.ones(12), box)
    assert body.number == 1
    after = body.scale(chain + images * box, box, 1.1)
    np.testing.assert_allclose(np.diff(after - images * 1.1 * box, axis=0), np.diff(chain, axis=0))
    alone = Bodies(np.empty((0, 2), dtype=int), chain, np.ones(12), box)
    assert alone.number == 12
    np.testing.assert_allclose(alone.scale(chain, box, 1.1), 1.1 * chain)


def test_list_of_neighbours_of_a_box_that_changes():
    force = LennardJones(cutoff=2.0)
    solid = crystal("fcc", 4, 1.6)
    x, box, masses = solid.positions, solid.box, np.ones(256)
    neighbours = {}
    made = 0
    for _ in range(60):
        factor = 1 + rng.uniform(-0.004, 0.005)
        x, box = factor * x + rng.normal(0, 0.005, x.shape), factor * box
        last = neighbours.get(b"")
        pairs = None if last is None else last._pairs
        result = add_forces([force], neighbours, x, masses, box)
        made += neighbours[b""]._pairs is not pairs
        exact = add_forces([force], {}, x, masses, box)
        assert result.energy == pytest.approx(exact.energy, rel=1e-12)
        np.testing.assert_allclose(result.forces, exact.forces, atol=1e-9)
    assert made < 30
    # Another shape of the box needs another list.
    assert not neighbours[b""]._complete(x, box * [1, 1, 1.001], 2.0)
    assert Neighbours().find(x, box, 2.0)[0].size > 0


def test_tail_inside_the_force():
    x, box = crystal("fcc", 4, 1.7).positions, np.full(3, 6.8)
    plain = LennardJones(cutoff=2.5, smooth=False)
    whole = LennardJones(cutoff=2.5, smooth=False, tail=True)
    energy, pressure = plain.tail(256 / 6.8**3)
    one, other = (
        Simulation(x, 0 * x, 1.0, force, box=box).run(0.005, 0) for force in (plain, whole)
    )
    assert other.potential[0] - one.potential[0] == pytest.approx(256 * energy)
    assert other.pressure[0] - one.pressure[0] == pytest.approx(pressure)
    # In an open space there is no fluid beyond the cutoff.
    near = (force.evaluate(x, np.ones(256), None).energy for force in (plain, whole))
    assert next(near) == next(near)
    with pytest.raises(ValueError, match="smooth=False"):
        LennardJones(tail=True)
    with pytest.raises(ValueError, match="three dimensions"):
        whole.evaluate(x[:, :2], np.ones(256), box[:2])


def test_pressure_is_the_derivative_of_the_energy_with_the_volume():
    # The tail, the charges and the rest, for molecules that keep their shape.
    water = liquid({"SPC/E": 60}, density=1.0, seed=1)
    x, box = water.positions, water.box
    # The force jumps at the cutoff, so it goes in the widest gap between two distances.
    apart = x[::3][:, None] - x[::3]
    apart -= box * np.rint(apart / box)
    distances = np.unique(np.linalg.norm(apart, axis=2))
    distances = distances[(distances > 5) & (distances < 5.4)]
    widest = np.argmax(np.diff(distances))
    first = water.forces[0]
    water.forces[0] = LennardJones(
        first.epsilon,
        first.sigma,
        cutoff=distances[widest : widest + 2].mean(),
        smooth=False,
        exclude=first.exclude.pairs,
        tail=True,
    )
    body = Bodies(water.rigid, x, water.masses, box)
    water.forces[1] = Coulomb(
        water.charges, 14.4, tolerance=1e-8, exclude=water.forces[1].exclude.pairs
    )
    step = 1e-6

    def energy(factor):
        y = body.scale(x, box, factor)
        return sum(force.evaluate(y, water.masses, factor * box).energy for force in water.forces)

    slope = (energy(1 + step) - energy(1 - step)) / (2 * step)
    still = Simulation(x, 0 * x, water.masses, water.forces, box=box, rigid=water.rigid)
    assert still.run(1e-9, 0).virial[0] == pytest.approx(-slope, rel=1e-5, abs=1e-5)


def test_density_of_water(monkeypatch):
    monkeypatch.setattr("nbodynamics.simulation.VOLUME", 5)
    water = liquid({"SPC/E": 64}, density=0.7, cutoff=5, seed=1)
    x = water.positions
    bath = Langevin(298 * BOLTZMANN, friction=0.1)
    box = Simulation(
        x,
        0 * x,
        water.masses,
        water.forces,
        box=water.box,
        rigid=water.rigid,
        bath=bath,
        pressure=BAR,
        seed=1,
    )
    run = box.run(2 * FEMTOSECOND, 3000, 25)
    # In 6 ps the box has already the density of water. With 42 seeds it is 0.99 +- 0.02 g / cm^3.
    assert run.density[-40:].mean() / 0.602214076 == pytest.approx(0.99, abs=0.1)
    assert run.box == pytest.approx(box.box)
    oxygen = run.positions[-40:, water.atoms == "O"]
    r, density = radial_distribution(oxygen, run.boxes[-40:], bins=60, reach=4.5)
    assert r[np.argmax(density)] == pytest.approx(2.75, abs=0.15)


def test_wrong_pressures():
    x = np.zeros((1, 3))
    with pytest.raises(ValueError, match="heat bath"):
        Simulation(x, x, 1.0, [], box=1.0, pressure=1.0)
    with pytest.raises(ValueError, match="periodic box"):
        Simulation(x, x, 1.0, [], bath=Langevin(1, 1), pressure=1.0)
    alone = Simulation(x, x, 1.0, [], box=1.0, bath=Langevin(1, 1), pressure=1.0)
    alone.bath = None
    with pytest.raises(ValueError, match="heat bath"):
        alone.run(0.1, 25)
    with pytest.raises(ValueError, match="periodic box"):
        _ = Simulation(x, x, 1.0, []).run(0.1, 1).volume
