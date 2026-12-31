import numpy as np
import pytest
from scipy.integrate import quad

from nbodynamics import BOLTZMANN, MOLECULES, LennardJones, Molecule, Simulation, boiling
from nbodynamics.molecules import GRAM
from nbodynamics.montecarlo import Boxes

ATOM = Molecule(["A"], [[0.0, 0, 0]], [1.0], [0.0], [1.0], [1.0])
# Two different atoms, whose centre of mass is not in the middle.
PAIR = Molecule(
    ["A", "B"], [[0.0, 0, 0], [0.6, 0, 0]], [1.0, 3.0], [0.0, 0.0], [1.0, 0.7], [1.0, 1.2]
)


@pytest.mark.parametrize("molecule", [ATOM, PAIR], ids=["atoms", "molecules"])
def test_energy_and_virial_are_the_ones_of_the_forces(molecule):
    boxes = Boxes(molecule, 1.2, 7.0, 30, 4, cutoff=2.4, seed=1)
    boxes.cool(600)
    for _ in range(3):
        boxes.settle(300)
    kept = boxes.run(300).total()
    assert kept.seen[0].sum() == 4 * 300
    assert np.all(boxes.count >= boxes.low)
    assert np.all(boxes.count <= boxes.high)
    size = len(molecule.masses)
    before = boxes.state.copy()
    with np.errstate(all="ignore"):
        for _ in range(100):
            boxes._move()
            boxes._exchange()
    assert not np.allclose(before, boxes.state)
    np.testing.assert_allclose(boxes.state, boxes._total(), rtol=1e-9)
    for box, count in enumerate(boxes.count):
        centres = boxes._centres[:, box, :count].T * 7.0
        atoms = (centres + boxes._arms[:, :, box, :count].transpose(0, 2, 1)).swapaxes(0, 1)
        first = size * np.arange(count)
        bonds = np.stack([first, first + 1], axis=1) if size > 1 else None
        force = LennardJones(
            np.tile(molecule.epsilon, count),
            np.tile(molecule.sigma, count),
            cutoff=2.4,
            smooth=False,
            exclude=bonds,
            tail=True,
        )
        x = atoms.reshape(-1, 3)
        still = Simulation(x, 0 * x, np.tile(molecule.masses, count), force, box=7.0, rigid=bonds)
        virial = boxes.state[1, box] + boxes.tail[1] * count**2
        assert still.run(1e-9, 0).virial[0] == pytest.approx(virial, rel=1e-6)
        # The force has another zero of the energy, so here it is a sum over the pairs.
        i, j = np.triu_indices(len(x), 1)
        i, j = np.stack([i, j])[:, i // size != j // size]
        apart = x[i] - x[j]
        square = np.sum((apart - 7 * np.rint(apart / 7)) ** 2, axis=1)
        epsilon, sigma = (np.array(row) for row in (molecule.epsilon, molecule.sigma))
        i, j = i % size, j % size
        sixth = ((sigma[i] + sigma[j]) ** 2 / 4 / square) ** 3 * (square < 2.4**2)
        energy = np.sum(4 * np.sqrt(epsilon[i] * epsilon[j]) * (sixth**2 - sixth))
        assert boxes.state[0, box] == pytest.approx(energy, rel=1e-9)


def test_ideal_gas():
    nothing = Molecule(["A"], [[0.0, 0, 0]], [1.0], [0.0], [0.0], [1.0])
    boxes = Boxes(nothing, 1.0, 7.0, 20, 4, seed=1)
    boxes.settle(200)
    np.testing.assert_allclose(boxes.level, boxes.ideal, atol=1e-6)


@pytest.mark.parametrize("molecule", [ATOM, PAIR], ids=["atoms", "molecules"])
def test_second_molecule(molecule):
    # The activity of the second one comes from an integral over the positions of a pair.
    heat, side, cutoff = 1.0, 6.0, 1.8
    boxes = Boxes(molecule, heat, side, 2, 48, cutoff, seed=2)
    for _ in range(3):
        boxes.settle(500)
    blocks = [boxes.run(1500) for _ in range(10)]
    level = np.array([boxes.fit(block.total())[1] for block in blocks]) - np.log(2 / side**3)
    if molecule is ATOM:

        def cloud(r):
            energy = 4 * (r**-12 - r**-6) if r < cutoff else 0.0
            return 4 * np.pi * r * r * (np.exp(-energy / heat) - 1)

        exact = 1 + quad(cloud, 1e-6, cutoff, limit=200)[0] / side**3
    else:
        random = np.random.default_rng(3)
        turned = random.standard_normal((2, 400_000, 3))
        turned /= np.linalg.norm(turned, axis=2)[..., None]
        reach = cutoff + 0.9
        centre = random.uniform(-reach, reach, (400_000, 3))
        energy = np.zeros(400_000)
        for one, start in enumerate((-0.45, 0.15)):
            for two, end in enumerate((-0.45, 0.15)):
                apart = centre + end * turned[1] - start * turned[0]
                size = (molecule.sigma[one] + molecule.sigma[two]) / 2
                sixth = (size**2 / np.sum(apart**2, axis=1)) ** 3
                sixth[np.sum(apart**2, axis=1) > cutoff**2] = 0
                energy += (
                    4 * np.sqrt(molecule.epsilon[one] * molecule.epsilon[two]) * (sixth**2 - sixth)
                )
        exact = 1 + (2 * reach / side) ** 3 * np.mean(np.exp(-energy / heat) - 1)
    exact = -np.log(exact) + 3 * boxes.tail[0] / heat
    error = level.std(ddof=1) / 10**0.5
    assert error < 0.01
    assert level.mean() == pytest.approx(exact, abs=4 * error + 0.002)
    assert abs(exact) > 0.03


def test_boiling_of_lennard_jones():
    # NIST, at a temperature of 1.
    found = boiling(ATOM, 1.0, 0.76 / GRAM, molecules=100, sweeps=80, cutoff=2.4, seed=1)
    exact = (2.49576e-2, 2.95686e-2 / GRAM, 0.701018 / GRAM, 5.42359)
    for name, value, spread in zip(
        ("pressure", "vapour", "liquid", "heat"), exact, (0.08, 0.08, 0.03, 0.03), strict=True
    ):
        assert getattr(found, name) == pytest.approx(value, rel=spread), name
        assert 0 < getattr(found.error, name) < spread * value, name


def test_what_does_not_boil():
    with pytest.raises(ValueError, match="no boiling"):
        boiling(ATOM, 3.0, 0.7 / GRAM, molecules=60, sweeps=10, seed=1)
    with pytest.raises(ValueError, match="too low"):
        boiling(ATOM, 0.9, 0.65 / GRAM, molecules=60, sweeps=10, seed=1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"molecule": "gold"}, "must be one of"),
        ({"molecule": "SPC/E"}, "charges"),
        ({"temperature": 0.0}, "positive"),
        ({"molecules": 10}, "50 molecules"),
        ({"cutoff": 40.0}, "cutoff must be between"),
    ],
)
def test_wrong_arguments(change, message):
    given = {"molecule": "methane", "temperature": 150 * BOLTZMANN, "density": 0.4, "sweeps": 10}
    with pytest.raises(ValueError, match=message):
        boiling(**(given | change))


def test_groups_of_atoms():
    ethane = MOLECULES["ethane"]
    assert np.ptp(ethane.positions, axis=0)[0] == pytest.approx(1.54)
    boxes = Boxes(ethane, 200 * BOLTZMANN, 25.0, 60, 8, seed=1)
    counts = boxes.run(20).add(boxes.run(20))
    assert counts.total().ways[0].sum() == 2 * 20 * 8
    assert counts.total(without=3).seen[0].sum() == 2 * 20 * 7
