"""Molten common salt at 1550 K: where the ions are, and how fast they move.

The first peaks are compared with a published simulation with the same potential,
https://arxiv.org/abs/2505.20418 (table I). For the density and the conductivity of four salts
against measurements, see ``benchmarks/molten_salts.py``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nbodynamics import (
    BOLTZMANN,
    COULOMB,
    FEMTOSECOND,
    Coulomb,
    Langevin,
    Simulation,
    TosiFumi,
    crystal,
    mean_square_displacement,
    radial_distribution,
)

IMAGES = Path(__file__).parent.parent / "docs" / "images"
TEMPERATURE = 1550  # K
SPACING = 6.555  # side of a cube of four pairs of ions, in angstroms: 1.379 g / cm^3
STEP = 4 * FEMTOSECOND


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    solid = crystal("rock salt", cells=3, spacing=SPACING)
    charges = 1 - 2 * solid.kinds
    ions = TosiFumi("NaCl", charges, cutoff=9.0)
    forces = [ions, Coulomb(charges, COULOMB, cutoff=9.0)]
    x = solid.positions
    # A hot bath melts the crystal, and the next one takes it to its temperature.
    salt = Simulation(
        x,
        0 * x,
        ions.masses,
        forces,
        box=solid.box,
        bath=Langevin(2500 * BOLTZMANN, friction=0.1),
        seed=1,
    )
    salt.run(STEP / 2, 1500, 1500)
    salt.bath = Langevin(TEMPERATURE * BOLTZMANN, friction=0.1)
    salt.run(STEP, 1500, 1500)
    # Without a bath, to measure the diffusion.
    salt.bath = None
    run = salt.run(STEP, 5000, 10)
    print(f"temperature {run.temperature.mean() / BOLTZMANN:.0f} K")

    sodium, chlorine = run.relative[:, charges > 0], run.relative[:, charges < 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    near = {"bins": 90, "reach": 9.0}
    r, opposite = radial_distribution(sodium[::5], salt.box, others=chlorine[::5], **near)
    r, same = radial_distribution(chlorine[::5], salt.box, **near)
    peak = np.argmax(opposite)
    print(f"first peak of Na-Cl: {opposite[peak]:.1f} at {r[peak]:.1f} A, published 3.5 at 2.6 A")
    left.plot(r, opposite, color="#2a78d6", lw=2, label="Na around Cl")
    left.plot(r, same, color="#eb6834", lw=2, label="Cl around Cl")
    left.plot([2.6, 4.1], [3.5, 1.7], "o", ms=8, mfc="none", color="0.2", label="Published peaks")
    left.axhline(1, color="0.7", lw=1)
    left.set(xlabel="Distance (Å)", ylabel="Density over the mean, $g(r)$", xlim=(0, 9))

    time = (run.times - run.times[0]) / FEMTOSECOND / 1000
    line, short = (time > 1) & (time < 5), time <= 5
    for name, path, color in (("Na", sodium, "#2a78d6"), ("Cl", chlorine, "#eb6834")):
        moved = mean_square_displacement(path)
        slope = np.polyfit(time[line], moved[line], 1)[0]
        print(f"diffusion of {name}: {slope / 6 * 10:.0f}e-5 cm^2 / s")
        right.plot(time[short], moved[short], color=color, lw=2, label=name)
    right.set(xlabel="Time (ps)", ylabel="Mean square displacement (Å$^2$)")
    right.set(xlim=(0, 5), ylim=(0, None))
    for ax in (left, right):
        ax.legend(frameon=False)
        ax.grid(color="0.92")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylim(0, None)
    fig.savefig(IMAGES / "molten_salt.png", dpi=150)


if __name__ == "__main__":
    main()
