"""The sum of the electric forces against exact values and against the NIST.

1. The constants of Madelung of four crystals and of a crystal of electrons.
2. The energy of four boxes of SPC/E water, from the NIST. It downloads them.
3. The error of the forces for each tolerance.
4. The time of a step with the number of ions.

https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-10a-cutoff
"""

import io
import tarfile
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

from verletnbody import Coulomb, LennardJones, crystal

IMAGES = Path(__file__).parent.parent / "docs" / "images"

# Energy of each pair of ions over -k q q' / d, with d the distance between them. The last one
# is the energy of each electron over k e^2 / a, with a the radius of the sphere of one electron.
MADELUNG = {
    "rock salt": 1.747564594633,
    "cesium chloride": 1.762674773071,
    "zinc blende": 1.638055053389,
}
# Fluorite has the charges of four crystals of zinc blende minus one of rock salt.
MADELUNG["fluorite"] = 4 * MADELUNG["zinc blende"] - np.sqrt(3) / 2 * MADELUNG["rock salt"]
WIGNER = -0.895929255682

WATER = "https://www.nist.gov/document/spcesampleconfigurations-targz"
# Constants of the NIST, for energies in kelvin and lengths in angstroms.
CHARGE = 1.602176565e-19**2 / (4 * np.pi * 8.854187817e-12) / 1e-10 / 1.3806488e-23
EPSILON, SIGMA = 78.19743111, 3.16555789
# Lennard-Jones, its tail, the near pairs of charges, and all the charges.
NIST = [
    (9.95387e4, -8.23715e2, -5.58889e5, -5.58889e5 + 6.27009e3 - 2.84469e6 + 2.80999e6),
    (1.93712e5, -3.29486e3, -1.19295e6, -1.19295e6 + 6.03495e3 - 5.68938e6 + 5.61998e6),
    (3.54344e5, -7.41343e3, -1.96297e6, -1.96297e6 + 5.24461e3 - 8.53407e6 + 8.42998e6),
    (4.48593e5, -1.37286e4, -3.57226e6, -3.57226e6 + 7.58785e3 - 1.42235e7 + 1.41483e7),
]


def madelung():
    print("Constants of Madelung")
    for name, exact in MADELUNG.items():
        solid = crystal(name, 3, 1.0)
        charges = np.array([1.0, -1.0])[solid.kinds]
        pairs = np.sum(solid.kinds == 0)
        distance = {"rock salt": 1 / 2, "cesium chloride": np.sqrt(3) / 2}.get(name, np.sqrt(3) / 4)
        if name == "fluorite":
            charges[solid.kinds == 0] = 2.0
        force = Coulomb(charges, tolerance=1e-12)
        energy = force.evaluate(solid.positions, np.ones(len(charges)), solid.box).energy
        print(f"  {name:16s} {-energy * distance / pairs:.10f}, exact {exact:.10f}")
    solid = crystal("bcc", 3, 1.0)
    count = len(solid.positions)
    force = Coulomb(np.ones(count), tolerance=1e-12)
    energy = force.evaluate(solid.positions, np.ones(count), solid.box).energy
    radius = (3 / (8 * np.pi)) ** (1 / 3)
    print(f"  {'electrons, bcc':16s} {energy * radius / count:.10f}, exact {WIGNER:.10f}")


def boxes():
    """Read the four boxes: the positions, the oxygen atoms and the length of each one."""
    request = urllib.request.Request(WATER, headers={"User-Agent": "verletnbody-benchmark"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        data = io.BytesIO(answer.read())
    with tarfile.open(fileobj=data) as archive:
        names = [f"./spce_sample_config_periodic{number}.txt" for number in range(1, 5)]
        files = [archive.extractfile(name).read().decode() for name in names]
    for file in files:
        lines = file.splitlines()
        atoms = [line.split() for line in lines[2 : 2 + 3 * int(lines[1].split()[0])]]
        positions = np.array([atom[1:4] for atom in atoms], dtype=float)
        oxygen = np.array([atom[4] == "O" for atom in atoms])
        yield positions, oxygen, np.array(lines[0].split()[:3], dtype=float)


def nearest(separation, box):
    return separation - box * np.rint(separation / box)


def missing(positions, charges, box):
    """Part that the NIST leaves out, because it cuts the near pairs at 10 angstroms."""
    screening, energy = 5.6 / box[0], 0.0
    for i in range(0, len(positions), 300):
        apart = nearest(positions[i : i + 300, None] - positions, box)
        r = np.sqrt(np.sum(apart**2, axis=2))
        out = r > 10
        product = charges[i : i + 300, None] * charges
        energy += np.sum(product[out] * erfc(screening * r[out]) / r[out]) / 2
    return CHARGE * energy


def water():
    print("Energy of SPC/E water, in units of 1000 K")
    print("  molecules  Lennard-Jones  NIST       charges    NIST       NIST without its cut")
    for (positions, oxygen, box), (plain, tail, _, charged) in zip(boxes(), NIST, strict=True):
        molecules, masses = len(positions) // 3, np.ones(len(positions))
        charges = np.where(oxygen, -2, 1) * 0.4238
        force = LennardJones(
            np.where(oxygen, EPSILON, 0), np.where(oxygen, SIGMA, 0), cutoff=10.0, smooth=False
        )
        # Take out the constant that moves each pair to zero at the cutoff.
        result = force.evaluate(positions, masses, box)
        apart = nearest(positions[oxygen][:, None] - positions[oxygen], box)
        near = (np.sum(np.sum(apart**2, axis=2) < 100) - molecules) / 2
        sixth = (SIGMA / 10) ** 6
        level = 4 * EPSILON * sixth * (sixth - 1)
        mean = 2 / 3 * np.pi * molecules**2 / np.prod(box) * 10**3
        beyond = 3 * molecules * force.tail(3 * molecules / np.prod(box))[0]
        atoms = result.energy + beyond + (near - mean) * level
        # The atoms of a molecule do not act on each other.
        energy = Coulomb(charges, CHARGE, tolerance=1e-8).evaluate(positions, masses, box).energy
        groups, parts = positions.reshape(-1, 3, 3), charges.reshape(-1, 3)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            r = np.linalg.norm(nearest(groups[:, a] - groups[:, b], box), axis=1)
            energy -= CHARGE * np.sum(parts[:, a] * parts[:, b] / r)
        whole = charged + missing(positions, charges, box)
        numbers = atoms, plain + tail, energy, charged, whole
        print(f"  {molecules:9d}  " + "  ".join(f"{value / 1000:9.3f}" for value in numbers))


def hot_salt(cells):
    """Ions of a crystal of common salt, moved at random as if it was very hot."""
    solid = crystal("rock salt", cells, 5.8)
    noise = np.random.default_rng(3).normal(0, 0.4, solid.positions.shape)
    return solid.positions + noise, 1.0 - 2 * solid.kinds, solid.box


def error():
    tolerances = 10.0 ** -np.arange(2, 9)
    positions, charges, box = hot_salt(4)
    masses = np.ones(len(charges))
    exact = Coulomb(charges, tolerance=1e-12).evaluate(positions, masses, box).forces
    result = []
    for tolerance in tolerances:
        forces = Coulomb(charges, tolerance=tolerance).evaluate(positions, masses, box).forces
        result.append(np.linalg.norm(forces - exact) / np.linalg.norm(exact))
    return tolerances, np.array(result)


def draw(tolerances, errors):
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    ends = [5e-9, 2e-2]
    ax.loglog(ends, ends, color="0.7", lw=1.5, label="Equal")
    ax.loglog(tolerances, errors, "o", ms=8, color="#2a78d6", label="Measured")
    ax.set(xlabel="Tolerance", ylabel="Error of the forces")
    ax.grid(color="0.92")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(IMAGES / "tolerance.png", dpi=150)


def times():
    print("Time of the electric forces, with a tolerance of 1e-4")
    for cells in (4, 8, 12, 16, 20):
        positions, charges, box = hot_salt(cells)
        force, masses = Coulomb(charges), np.ones(len(charges))
        force.evaluate(positions, masses, box)
        start = time.perf_counter()
        for _ in range(5):
            force.evaluate(positions, masses, box)
        print(f"  {len(charges):6d} ions: {(time.perf_counter() - start) / 5 * 1000:.0f} ms")


def main():
    madelung()
    water()
    print("Error of the forces")
    tolerances, errors = error()
    draw(tolerances, errors)
    for tolerance, value in zip(tolerances, errors, strict=True):
        print(f"  tolerance {tolerance:.0e}: {value:.1e}")
    times()


if __name__ == "__main__":
    main()
