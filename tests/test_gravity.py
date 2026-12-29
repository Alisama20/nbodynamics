import numpy as np
import pytest

from nbodynamics import Gravity, Simulation

rng = np.random.default_rng(11)
COUNT = 3200  # enough to use the groups
MASSES = rng.uniform(0.1, 2, COUNT)


def cluster():
    """Sphere of Plummer."""
    radius = 1 / np.sqrt(rng.uniform(0, 0.99, COUNT) ** (-2 / 3) - 1)
    direction = rng.standard_normal((COUNT, 3))
    return radius[:, None] * direction / np.linalg.norm(direction, axis=1)[:, None]


def disc():
    radius, angle = rng.gamma(2, 1, COUNT), rng.uniform(0, 2 * np.pi, COUNT)
    return radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)


BODIES = {
    "cluster": cluster(),
    "disc": disc(),
    "two groups": np.concatenate([0.1 * cluster()[:900], cluster()[900:] + np.array([9, 5, 0])]),
    "line": rng.standard_normal((COUNT, 1)),
}


@pytest.mark.parametrize("name", BODIES)
@pytest.mark.parametrize("tolerance", [1e-2, 1e-3, 1e-5])
def test_groups_have_the_error_of_the_tolerance(name, tolerance):
    x = BODIES[name]
    exact = Gravity(1.3, softening=0.1).evaluate(x, MASSES, None)
    groups = Gravity(1.3, softening=0.1, tolerance=tolerance).evaluate(x, MASSES, None)
    assert groups.energy != exact.energy
    error = (groups.forces - exact.forces) / MASSES[:, None]
    assert np.linalg.norm(error) < 2 * tolerance * np.linalg.norm(exact.forces / MASSES[:, None])
    assert groups.energy == pytest.approx(exact.energy, rel=tolerance)
    assert groups.virial == pytest.approx(exact.virial, rel=5 * tolerance)
    size = np.abs(exact.forces).sum(axis=0)
    np.testing.assert_allclose(groups.forces.sum(axis=0) / size, 0, atol=1e-13)


def test_groups_without_softening():
    x = BODIES["cluster"]
    exact, groups = (
        Gravity(tolerance=tolerance).evaluate(x, MASSES, None) for tolerance in (None, 1e-4)
    )
    np.testing.assert_allclose(groups.forces, exact.forces, atol=1e-3 * np.abs(exact.forces).max())
    assert groups.virial == pytest.approx(groups.energy, rel=1e-4)


def test_few_bodies_add_all_the_pairs():
    x, masses = BODIES["cluster"][:500], MASSES[:500]
    exact = Gravity().evaluate(x, masses, None)
    assert Gravity(tolerance=1e-2).evaluate(x, masses, None).energy == exact.energy


def test_the_same_force_with_another_number_of_bodies():
    force = Gravity(tolerance=1e-3)
    for count in (COUNT, 3100, COUNT):
        x, masses = BODIES["cluster"][:count], MASSES[:count]
        exact = Gravity().evaluate(x, masses, None)
        assert force.evaluate(x, masses, None).energy == pytest.approx(exact.energy, rel=1e-3)


def test_cluster_in_equilibrium():
    # In units of the total mass and the scale of Plummer, the energy is -3 pi / 64.
    x = BODIES["cluster"]
    speed = np.sqrt(2) * (1 + np.sum(x**2, axis=1)) ** -0.25
    fraction = np.sqrt(rng.beta(1.5, 4.5, COUNT))
    direction = rng.standard_normal((COUNT, 3))
    v = (speed * fraction)[:, None] * direction / np.linalg.norm(direction, axis=1)[:, None]
    stars = Simulation(x, v, 1 / COUNT, Gravity(softening=0.05, tolerance=5e-3))
    run = stars.run(0.05, 40, 40)
    assert run.energy[0] == pytest.approx(-3 * np.pi / 64, rel=0.05)
    np.testing.assert_allclose(run.energy, run.energy[0], rtol=1e-3)
    half = np.median(np.linalg.norm(run.positions, axis=2), axis=1)
    assert half[1] == pytest.approx(half[0], rel=0.05)
    np.testing.assert_allclose(run.momentum[1], run.momentum[0], atol=1e-14)


def test_two_bodies_at_the_same_point():
    x = BODIES["cluster"].copy()
    x[7] = x[1200]
    with pytest.raises(ValueError, match="same point"):
        Simulation(x, 0 * x, 1.0, Gravity(tolerance=1e-2))


def test_wrong_options():
    with pytest.raises(ValueError, match="1e-6 to 1e-2"):
        Gravity(tolerance=0.1)
    with pytest.raises(ValueError, match="relativity"):
        Gravity(light=5.0, tolerance=1e-3)
