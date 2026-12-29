import numpy as np
import pytest
from scipy.integrate import trapezoid

from nbodynamics import (
    Angles,
    Bonds,
    Coulomb,
    External,
    Gravity,
    LennardJones,
    Pair,
    Simulation,
    Torsions,
    TosiFumi,
)

rng = np.random.default_rng(7)
BOX = np.array([7.0, 8.0, 9.0])


def gas(count=60, box=BOX):
    """Particles at random that are not too close to each other."""
    points = []
    while len(points) < count:
        x = rng.uniform(0, box)
        apart = np.array([x - y for y in points]).reshape(-1, len(box))
        apart -= box * np.round(apart / box)
        if np.all(np.sum(apart**2, axis=1) > 0.8**2):
            points.append(x)
    return np.array(points)


FORCES = {
    "gravity": Gravity(1.3),
    "soft gravity": Gravity(1.3, softening=0.4),
    "relativity": Gravity(1.3, light=5.0),
    "lennard-jones": LennardJones(0.7, 1.1),
    "lennard-jones, only shifted": LennardJones(0.7, 1.1, cutoff=3.0, smooth=False),
    "lennard-jones, no cutoff": LennardJones(cutoff=np.inf),
    "springs": Pair(lambda r: (r**2 / 2, -r)),
    "short springs": Pair(lambda r: ((r - 2) ** 2 / 2, 2 - r), cutoff=2.0),
    "two kinds": LennardJones(np.repeat([0.7, 1.3], 10), np.repeat([1.0, 0.8], 10), cutoff=2.2),
    "springs of two kinds": Pair(
        lambda r, a, b: ((1 + a + b) * r**2 / 2, -(1 + a + b) * r), kinds=np.repeat([0, 1], 10)
    ),
    "charges": Coulomb(np.linspace(-1, 1.5, 20), 1.3),
    "salt": TosiFumi("KBr", np.repeat([1, -1], 10), cutoff=6.0),
    "lennard-jones without some pairs": LennardJones(exclude=[[0, 1], [7, 3], [19, 0]]),
    "charges without some pairs": Coulomb(np.ones(20), exclude=[[0, 1], [7, 3], [19, 0]]),
    "bonds": Bonds([[0, 7], [7, 19], [2, 0]], [3.0, 2.0, 1.0], 1.5),
    "angles": Angles([[0, 7, 19], [7, 2, 0], [3, 0, 19]], 1.7, [1.0, 2.0, np.pi]),
    "torsions": Torsions([[0, 7, 19, 2], [3, 0, 7, 4], [5, 19, 0, 7]], [0.5, 1.0, -2.0, 0.7]),
    "trap": External(lambda x: (np.sum(x**2, axis=1), -2 * x)),
}


@pytest.mark.parametrize("name", FORCES)
def test_force_is_the_derivative_of_the_energy(name):
    x, masses = gas(20), rng.uniform(1, 2, 20)
    forces = FORCES[name].evaluate(x, masses, None).forces
    h = 1e-5
    for particle, axis in ((0, 0), (7, 1), (19, 2)):
        step = np.zeros_like(x)
        step[particle, axis] = h
        up = FORCES[name].evaluate(x + step, masses, None).energy
        down = FORCES[name].evaluate(x - step, masses, None).energy
        assert forces[particle, axis] == pytest.approx((down - up) / (2 * h), rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("name", [name for name in FORCES if name != "trap"])
def test_virial_is_the_derivative_with_the_scale(name):
    x, masses = gas(20), rng.uniform(1, 2, 20)
    h = 1e-6
    change = [FORCES[name].evaluate(x * (1 + s), masses, None).energy for s in (h, -h)]
    virial = FORCES[name].evaluate(x, masses, None).virial
    assert virial == pytest.approx((change[1] - change[0]) / (2 * h), rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("cutoff", [1.5, 2.5, 3.5])
def test_periodic_box_against_the_sum_over_the_images(cutoff):
    x = gas()
    force = LennardJones(cutoff=cutoff)
    result = force.evaluate(x + BOX * rng.integers(-2, 3, x.shape), np.ones(len(x)), BOX)
    energy, forces = 0.0, np.zeros_like(x)
    for image in np.ndindex(3, 3, 3):
        apart = x[:, None] - x[None] + BOX * (np.array(image) - 1)
        r = np.linalg.norm(apart, axis=2)
        near = (r > 0) & (r < cutoff)
        r = np.where(near, r, 1)
        slope = -48 / cutoff**13 + 24 / cutoff**7
        level = 4 / cutoff**12 - 4 / cutoff**6
        energy += np.sum(near * (4 / r**12 - 4 / r**6 - level - slope * (r - cutoff))) / 2
        push = near * (48 / r**13 - 24 / r**7 + slope) / r
        forces += np.sum(push[..., None] * apart, axis=1)
    assert result.energy == pytest.approx(energy, rel=1e-12)
    np.testing.assert_allclose(result.forces, forces, atol=1e-11 * np.abs(forces).max())


def test_list_of_neighbours_follows_the_particles():
    force = LennardJones()
    x = gas()
    for _ in range(40):
        x = x + rng.normal(scale=0.02, size=x.shape)
        used = force.evaluate(x, np.ones(len(x)), BOX)
        new = LennardJones().evaluate(x, np.ones(len(x)), BOX)
        assert used.energy == pytest.approx(new.energy, rel=1e-12)
    # The same force in another box and with other particles.
    other = force.evaluate(x[:30], np.ones(30), BOX * 1.1)
    assert other.energy == LennardJones().evaluate(x[:30], np.ones(30), BOX * 1.1).energy
    alone = force.evaluate(x[:30], np.ones(30), None)
    assert alone.energy == LennardJones().evaluate(x[:30], np.ones(30), None).energy


def test_lennard_jones_is_smooth_at_the_cutoff():
    force = LennardJones(cutoff=2.5)
    pair = np.array([[0.0, 0.0], [2.5 - 1e-6, 0.0]])
    result = force.evaluate(pair, np.ones(2), None)
    assert abs(result.energy) < 1e-12
    assert np.abs(result.forces).max() < 1e-6
    jump = LennardJones(cutoff=2.5, smooth=False).evaluate(pair, np.ones(2), None)
    assert abs(jump.energy) < 1e-6
    assert jump.forces[0, 0] == pytest.approx(24 / 2.5**7 - 48 / 2.5**13, rel=1e-4)


def test_tail_is_the_integral_of_what_the_cutoff_leaves_out():
    force = LennardJones(epsilon=1.3, sigma=1.2, cutoff=3.1, smooth=False)
    density = 0.4
    r = np.geomspace(3.1, 3e3, 400_001)
    energy = 4 * 1.3 * ((1.2 / r) ** 12 - (1.2 / r) ** 6)
    push = 24 * 1.3 * (2 * (1.2 / r) ** 12 - (1.2 / r) ** 6)
    outside = 2 * np.pi * density * trapezoid(energy * r**2, r)
    inside = 2 * np.pi / 3 * density * 3.1**3 * energy[0]
    pressure = 2 * np.pi / 3 * density**2 * trapezoid(push * r**2, r)
    assert force.tail(density) == pytest.approx((outside + inside, pressure), rel=1e-6)


def test_blocks_of_the_sum_over_all_the_pairs():
    x, masses = rng.normal(size=(300, 2)), rng.uniform(size=300)
    apart = x[:, None] - x[None]
    r = np.sqrt(np.sum(apart**2, axis=2) + 0.1**2)
    result = Gravity(softening=0.1).evaluate(x, masses, None)
    forces = -np.einsum("i,j,ij,ijk->ik", masses, masses, 1 / r**3, apart)
    np.testing.assert_allclose(result.forces, forces, rtol=1e-10)
    pairs = np.triu_indices(300, 1)
    assert result.energy == pytest.approx(-np.sum(np.outer(masses, masses)[pairs] / r[pairs]))


def test_mixture_against_a_function_of_the_kinds():
    epsilon, sigma = np.array([0.5, 1.5]), np.array([1.0, 0.7])
    kinds = rng.integers(0, 2, 60)

    def function(r, a, b):
        depth, size = np.sqrt(epsilon[a] * epsilon[b]), (sigma[a] + sigma[b]) / 2
        sixth, last = (size / r) ** 6, (size / 2.5) ** 6
        energy = 4 * depth * (sixth * (sixth - 1) - last * (last - 1))
        return energy, 24 * depth * sixth * (2 * sixth - 1) / r

    x, masses = gas(), np.ones(60)
    force = LennardJones(epsilon[kinds], sigma[kinds], cutoff=2.5, smooth=False)
    result = force.evaluate(x, masses, BOX)
    other = Pair(function, cutoff=2.5, kinds=kinds).evaluate(x, masses, BOX)
    assert result.energy == pytest.approx(other.energy, rel=1e-12)
    np.testing.assert_allclose(result.forces, other.forces, atol=1e-11)


def test_forces_with_different_cutoffs_share_the_distances():
    x, masses = gas(), rng.uniform(1, 2, 60)
    forces = [
        LennardJones(cutoff=3.0),
        LennardJones(0.4, 0.9, cutoff=1.8),
        Coulomb(rng.uniform(-1, 1, 60), cutoff=2.5),
        External(lambda x: (np.sum(x, axis=1), -np.ones_like(x))),
    ]
    alone = [force.evaluate(x, masses, BOX) for force in forces]
    together = Simulation(x, 0 * x, masses, forces, box=BOX).run(0.1, 0)
    assert together.potential[0] == pytest.approx(sum(part.energy for part in alone), rel=1e-12)
    assert together.virial[0] == pytest.approx(sum(part.virial for part in alone), rel=1e-12)


def test_external_force_in_a_box():
    trap = External(lambda x: (x[:, 0], np.full_like(x, -1.0)))
    assert trap.evaluate(np.array([[12.5]]), np.ones(1), np.array([10.0])).energy == 2.5


def test_wrong_cutoff():
    with pytest.raises(ValueError, match="must be positive"):
        LennardJones(cutoff=0)
    for force in (LennardJones(cutoff=4), Gravity()):
        with pytest.raises(ValueError, match="more than half of the box"):
            force.evaluate(gas(5), np.ones(5), BOX)


def test_wrong_number_of_particles():
    for force in (LennardJones(np.ones(4)), Pair(lambda r, a, b: (r, r), kinds=[0, 1, 0, 1])):
        with pytest.raises(ValueError, match="for 4 particles, and there are 5"):
            force.evaluate(gas(5), np.ones(5), None)


def test_pairs_that_are_left_out():
    x, masses = gas(20), np.ones(20)
    pairs = np.array([[0, 1], [3, 7], [19, 4], [1, 0]])
    for make, box in (
        (lambda exclude: LennardJones(cutoff=3.4, exclude=exclude), BOX),
        (lambda exclude: LennardJones(cutoff=np.inf, exclude=exclude), None),
        (lambda exclude: Pair(lambda r: (r**2 / 2, -r), exclude=exclude), None),
    ):
        whole, part = (make(e).evaluate(x, masses, box) for e in (None, pairs))
        energy, forces = 0.0, np.zeros_like(x)
        for i, j in pairs[:3]:
            apart = x[i] - x[j]
            apart = apart if box is None else apart - box * np.rint(apart / box)
            two = make(None).evaluate(np.array([apart, 0 * apart]), np.ones(2), None)
            energy += two.energy
            forces[[i, j]] += two.forces
        assert part.energy == pytest.approx(whole.energy - energy, rel=1e-11)
        np.testing.assert_allclose(part.forces, whole.forces - forces, atol=1e-9)


def test_forces_that_leave_out_different_pairs():
    x = gas()
    one, other = LennardJones(exclude=[[0, 1]]), LennardJones(0.5, exclude=[[2, 3]])
    both = Simulation(x, 0 * x, 1.0, [one, other], box=BOX).run(0.001, 0)
    parts = [force.evaluate(x, np.ones(len(x)), BOX).energy for force in (one, other)]
    assert both.potential[0] == pytest.approx(sum(parts), rel=1e-12)


def test_wrong_pairs_to_leave_out():
    with pytest.raises(ValueError, match="two columns"):
        LennardJones(exclude=[[0, 1, 2]])
    x = gas(5)
    with pytest.raises(ValueError, match="particle 9"):
        LennardJones(exclude=[[0, 9]]).evaluate(x, np.ones(5), BOX)
