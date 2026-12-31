import numpy as np
import pytest

from nbodynamics import (
    BOLTZMANN,
    GRAM,
    MOLECULES,
    LennardJones,
    Molecule,
    Simulation,
    boiling,
    montecarlo,
)
from nbodynamics.montecarlo import Boxes

ATOM = Molecule(["A"], [[0.0, 0, 0]], [1.0], [0.0], [1.0], [1.0])
# Two different atoms, whose centre of mass is not in the middle.
PAIR = Molecule(
    ["A", "B"], [[0.0, 0, 0], [0.6, 0, 0]], [1.0, 3.0], [0.0, 0.0], [1.0, 0.7], [1.0, 1.2]
)
BOTH = pytest.mark.parametrize("molecule", [ATOM, PAIR], ids=["atoms", "molecules"])


def atoms(boxes, box):
    """Positions of the atoms of a box, one molecule after another."""
    count = boxes.count[box]
    centres = boxes._centres[:, box, :count] * boxes.side
    return (centres + boxes._arms[:, :, box, :count]).transpose(2, 0, 1).reshape(-1, 3)


@BOTH
def test_energies_and_forces_of_the_boxes(molecule):
    size, side = len(molecule.masses), 7.0
    boxes = Boxes(molecule, 1.2, side, 30, 16, 2.4, 1)
    boxes.relax()
    for _ in range(3):
        boxes.settle(4)
    assert np.all((boxes.low <= boxes.count) & (boxes.count <= boxes.high))
    state, pull = boxes._forces(boxes._centres, boxes._arms)
    for box, count in enumerate(boxes.count):
        x, kinds = atoms(boxes, box), np.tile(np.arange(size), count)
        assert np.all(np.isnan(boxes._centres[:, box, count:]))
        first = size * np.arange(count)
        bonds = np.stack([first, first + 1], axis=1) if size > 1 else None
        epsilon, sigma = (np.array(row) for row in (molecule.epsilon, molecule.sigma))
        masses = np.tile(molecule.masses, count)
        if count > 1:
            force = LennardJones(
                epsilon[kinds], sigma[kinds], cutoff=2.4, smooth=False, exclude=bonds, tail=True
            )
            still = Simulation(x, 0 * x, masses, force, box=side, rigid=bonds)
            virial = state[1, box] + boxes.tail[1] * count**2
            assert still.run(1e-9, 0).virial[0] == pytest.approx(virial, rel=1e-6)
        # That force has another zero of the energy, so here it is a sum over the pairs.
        i, j = np.triu_indices(len(x), 1)
        i, j = np.stack([i, j])[:, i // size != j // size]
        apart = x[i] - x[j]
        square = np.sum((apart - side * np.rint(apart / side)) ** 2, axis=1)
        i, j = kinds[i], kinds[j]
        sixth = ((sigma[i] + sigma[j]) ** 2 / 4 / square) ** 3 * (square < 2.4**2)
        energy = np.sum(4 * np.sqrt(epsilon[i] * epsilon[j]) * (sixth**2 - sixth))
        assert state[0, box] == pytest.approx(energy, rel=1e-9, abs=1e-12)
    # The accelerations are the slopes of the energy, with some of the pairs at the cutoff.
    moves = np.random.default_rng(1).standard_normal(pull.shape)
    ends = [
        boxes._forces(*boxes._place(boxes._centres, boxes._arms, step * moves))[0][0]
        for step in (-1e-6, 1e-6)
    ]
    moves[:, :, np.arange(32) >= boxes.count[:, None]] = 0
    slope = np.einsum("k,kabc,kabc->b", boxes._inertia, pull, moves)
    close = np.abs((ends[0] - ends[1]) / 2e-6 - slope) < 1e-4 * np.abs(slope) + 1e-6
    assert np.mean(close) > 0.8


@BOTH
def test_one_more_molecule(molecule):
    boxes = Boxes(molecule, 1.2, 7.0, 30, 16, 2.4, 1)
    boxes.relax()
    before = boxes._forces(boxes._centres, boxes._arms)[0][0]
    boxes.low, boxes.high = 0 * boxes.low, np.full(16, 30)
    count = boxes.count
    kept = np.zeros(16, dtype=bool)
    changed = 0
    for _ in range(200):
        with np.errstate(all="ignore"):
            enter, energy = boxes._exchange()
        after = boxes._forces(boxes._centres, boxes._arms)[0][0]
        kept = boxes.count != count
        np.testing.assert_array_equal((boxes.count - count)[kept], np.where(enter, 1, -1)[kept])
        lower = np.minimum(boxes.count, count)
        energy = 1.2 * energy - boxes.tail[0] * (2 * lower + 1)
        change = np.where(enter, energy, -energy)
        np.testing.assert_allclose((after - before)[kept], change[kept], atol=1e-9)
        np.testing.assert_allclose(after[~kept], before[~kept], atol=1e-9)
        count, before, changed = boxes.count, after, changed + kept.sum()
    assert changed > 100


def cloud(molecule, heat, cutoff):
    """Integrals over the places and turns of a molecule close to another one, at random."""
    random, many = np.random.default_rng(3), 400_000
    masses, places = np.array(molecule.masses), np.array(molecule.positions)
    places = places[:, 0] - masses @ places[:, 0] / masses.sum()
    turns = random.standard_normal((2, many, 3))
    turns /= np.linalg.norm(turns, axis=2)[..., None]
    reach = cutoff + 2 * np.abs(places).max()
    centre = random.uniform(-reach, reach, (many, 3))
    energy = np.zeros(many)
    for one, start in enumerate(places):
        for two, end in enumerate(places):
            square = np.sum((centre + end * turns[1] - start * turns[0]) ** 2, axis=1)
            size = (molecule.sigma[one] + molecule.sigma[two]) / 2
            sixth = (size**2 / square) ** 3 * (square < cutoff**2)
            depth = np.sqrt(molecule.epsilon[one] * molecule.epsilon[two])
            energy += 4 * depth * (sixth**2 - sixth)
    weight = np.exp(-energy / heat)
    volume = (2 * reach) ** 3
    return volume * np.mean(weight - 1), volume * np.mean(np.minimum(energy, 1e9) * weight)


@BOTH
def test_two_molecules_move(molecule, monkeypatch):
    # The mean energy of a pair, also if the steps are so long that the boxes reject some.
    monkeypatch.setattr(montecarlo, "_STEPS", 3)
    heat, cutoff = 1.0, 1.6
    side = 2 * cutoff + (2.0 if molecule is PAIR else 0.1)
    boxes = Boxes(molecule, heat, side, 2, 40, cutoff, 5)
    boxes.count[:] = 2
    boxes._centres[:, :, :2] = np.random.default_rng(6).random((3, 40, 2))
    boxes._arms[:, :, :, :2] = boxes._turned(80).reshape(-1, 3, 40, 2)
    boxes.relax()
    boxes._step[:] = 0.09
    energies, chances = [], []
    with np.errstate(all="ignore"):
        for _ in range(500):
            state, pull = boxes._forces(boxes._centres, boxes._arms)
            energies.append(state[0])
            chances.append(boxes._move(state, pull))
    more, energy = cloud(molecule, heat, cutoff)
    exact = energy / (side**3 + more)
    means = np.mean(energies[50:], axis=0)
    error = means.std(ddof=1) / 40**0.5
    assert 0.3 < np.mean(chances) < 0.95
    assert error < 0.1 * abs(exact)
    assert means.mean() == pytest.approx(exact, abs=4 * error)


def test_ideal_gas():
    nothing = Molecule(["A"], [[0.0, 0, 0]], [1.0], [0.0], [0.0], [1.0])
    boxes = Boxes(nothing, 1.0, 7.0, 20, 16, random=1)
    boxes.relax()
    boxes.settle(5)
    np.testing.assert_allclose(boxes.level, boxes.ideal, atol=1e-6)


@BOTH
def test_level_of_the_second_molecule(molecule, monkeypatch):
    # Its activity comes from the same integral over the places of a pair.
    monkeypatch.setattr(montecarlo, "_STEPS", 3)
    monkeypatch.setattr(montecarlo, "_CHANGES", 40)
    heat, side, cutoff = 1.0, 6.0, 1.8
    boxes = Boxes(molecule, heat, side, 2, 48, cutoff, 2)
    boxes.relax()
    for _ in range(3):
        boxes.settle(5)
    blocks = [boxes.run(25) for _ in range(10)]
    level = np.array([boxes.fit(block.total())[1] for block in blocks]) - np.log(2 / side**3)
    exact = 3 * boxes.tail[0] / heat - np.log(1 + cloud(molecule, heat, cutoff)[0] / side**3)
    error = level.std(ddof=1) / 10**0.5
    assert error < 0.01
    assert level.mean() == pytest.approx(exact, abs=4 * error + 0.002)
    assert abs(exact) > 0.03


@pytest.mark.parametrize("guess", [0.75, 1.0])
def test_boiling_of_lennard_jones(guess, monkeypatch):
    # NIST, at a temperature of 1. If the first box is not dense enough, it finds another one.
    first = montecarlo._guess
    monkeypatch.setattr(montecarlo, "_guess", lambda *of: guess * first(*of))
    found = boiling(ATOM, 1.0, molecules=100, sweeps=20, seed=1)
    exact = (2.49576e-2, 2.95686e-2 / GRAM, 0.701018 / GRAM, 5.42359)
    # Each limit is four times the spread of 56 seeds, or more.
    for name, value, spread in zip(
        ("pressure", "vapour", "liquid", "heat"), exact, (0.08, 0.1, 0.06, 0.07), strict=True
    ):
        assert getattr(found, name) == pytest.approx(value, rel=spread), name
        assert 0 < getattr(found.error, name) < spread * value, name


def test_boiling_again_in_a_denser_box(monkeypatch):
    # The short runs, of 3 sweeps, like the box. The whole one says that the liquid does not fit.
    real, refused, densities = Boxes.boiling, [], []

    def boil(boxes, counts):
        density = boxes.most / boxes.side**3
        if counts.seen[0].sum() > 3 * 64 and not refused:
            refused.append(density)
            raise ValueError("the liquid does not fit")
        densities.append(density)
        return real(boxes, counts)

    monkeypatch.setattr(montecarlo, "_guess", lambda *of: 0.8)
    monkeypatch.setattr(Boxes, "boiling", boil)
    found = boiling(ATOM, 1.0, molecules=60, sweeps=10, seed=1)
    assert densities[-1] == pytest.approx(1.1 * refused[0], rel=0.03)
    assert found.liquid * GRAM == pytest.approx(0.7, abs=0.08)


@pytest.mark.parametrize("seed", [1, 3, 22])
def test_a_box_that_is_too_light(seed):
    # The liquid has a density of 0.75. Some seeds gave a false one, below the one of the box.
    with pytest.raises(ValueError, match="too low"):
        boiling(ATOM, 0.9, density=0.65 / GRAM, molecules=60, sweeps=10, seed=seed)


@pytest.mark.parametrize("seed", [1, 2])
def test_a_vapour_with_less_than_one_molecule(seed):
    # It is so cold that even two molecules make a drop. The vapour is then an ideal gas.
    found = boiling(ATOM, 0.4, density=1.06 / GRAM, molecules=50, sweeps=10, seed=seed)
    assert 5e-7 < found.pressure < 3e-6
    assert found.vapour * GRAM == pytest.approx(found.pressure / 0.4, rel=0.001)
    assert 6 < found.heat < 7.2


def test_what_does_not_boil():
    with pytest.raises(ValueError, match="does not boil"):
        boiling(ATOM, 3.0, molecules=50, sweeps=10, seed=1)
    with pytest.raises(ValueError, match="without attraction"):
        boiling(Molecule(["A"], [[0.0, 0, 0]], [1.0], [0.0], [0.0], [1.0]), 1.0)


@pytest.mark.parametrize(
    ("name", "kelvin", "measured"),
    [("methane", 111.7, 0.4223), ("ethane", 184.6, 0.5438), ("ethylene", 169.4, 0.5676)],
)
def test_first_density(name, kelvin, measured):
    molecule, random = MOLECULES[name], np.random.default_rng(1)
    unit = sum(molecule.masses) / GRAM
    density = unit * montecarlo._guess(molecule, kelvin * BOLTZMANN, random)
    assert density == pytest.approx(1.08 * measured, rel=0.25)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"molecule": "gold"}, "must be one of"),
        ({"molecule": "SPC/E"}, "charges"),
        ({"temperature": 0.0}, "positive"),
        ({"density": -1.0}, "positive"),
        ({"molecules": 10}, "50 molecules"),
        ({"cutoff": 40.0}, "cutoff must be between"),
    ],
)
def test_wrong_arguments(change, message):
    given = {"molecule": "methane", "temperature": 150 * BOLTZMANN, "sweeps": 10}
    with pytest.raises(ValueError, match=message):
        boiling(**(given | change))


def test_groups_of_boxes():
    boxes = Boxes(MOLECULES["ethane"], 200 * BOLTZMANN, 25.0, 60, 16, random=1)
    counts = boxes.run(2).add(boxes.run(1))
    assert counts.total().ways[0].sum() == 3 * 6 * 60 * 16
    assert counts.total(without=3).ways[0].sum() == 3 * 6 * 60 * 14
    assert counts.total(without=3).seen[0].sum() == 3 * 14
