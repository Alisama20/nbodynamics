"""A small crystal of common salt melts in empty space as its temperature rises.

There is no box, so the electric forces are added over all the pairs of ions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb

from verletnbody import (
    BOLTZMANN,
    COULOMB,
    FEMTOSECOND,
    Coulomb,
    Langevin,
    Simulation,
    TosiFumi,
    crystal,
)

IMAGES = Path(__file__).parent.parent / "docs" / "images"
STEP = 4 * FEMTOSECOND
FRAMES = 90
TEMPERATURES = np.linspace(300, 1500, FRAMES)  # K


def straighten(positions, crystal):
    """Undo the turn of the whole crystal."""
    left, _, right = np.linalg.svd(positions.T @ crystal)
    return positions @ left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right


def look(positions):
    """Look at the ions a little from the side and from above."""
    x, y, z = positions.T
    x, y = np.cos(0.3) * x - np.sin(0.3) * y, np.sin(0.3) * x + np.cos(0.3) * y
    return x, np.cos(0.25) * z + np.sin(0.25) * y, np.cos(0.25) * y - np.sin(0.25) * z


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    solid = crystal("rock salt", cells=3, spacing=5.64)
    charges = 1 - 2 * solid.kinds
    ions = TosiFumi("NaCl", charges, cutoff=np.inf)
    x = solid.positions - solid.positions.mean(axis=0)
    salt = Simulation(
        x,
        0 * x,
        ions.masses,
        [ions, Coulomb(charges, COULOMB)],
        bath=Langevin(TEMPERATURES[0] * BOLTZMANN, friction=0.05),
        seed=4,
    )
    paths, energies = [], []
    for temperature in TEMPERATURES:
        salt.bath = Langevin(temperature * BOLTZMANN, friction=0.05)
        run = salt.run(STEP, 400, 20)
        paths.append(straighten(run.relative[-1], x))
        energies.append(run.potential.mean() / len(x) * 2)

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.9), layout="constrained")
    left.set(xlim=(-16, 16), ylim=(-16, 16), aspect="equal")
    left.axis("off")
    dots = left.scatter(x[:, 0], x[:, 1], edgecolors="white", linewidths=0.4)
    size = np.where(charges > 0, 70, 220)
    colour = np.where(charges[:, None] > 0, to_rgb("#2a78d6"), to_rgb("#eb6834"))
    right.set(xlabel="Temperature (K)", ylabel="Energy of each pair of ions (eV)")
    right.set(xlim=(TEMPERATURES[0], TEMPERATURES[-1]))
    right.set(ylim=(min(energies) - 0.03, max(energies) + 0.03))
    right.grid(color="0.92")
    right.spines[["top", "right"]].set_visible(False)
    (line,) = right.plot([], [], color="#444444", lw=2)

    def draw(frame):
        across, up, depth = look(paths[frame])
        order = np.argsort(-depth)
        dots.set_offsets(np.column_stack([across, up])[order])
        dots.set_sizes(size[order])
        # The ions at the back are lighter.
        fog = 0.6 * np.clip((depth + 9) / 18, 0, 1)[:, None]
        dots.set_facecolors((colour + (1 - colour) * fog)[order])
        line.set_data(TEMPERATURES[: frame + 1], energies[: frame + 1])

    video = FuncAnimation(fig, draw, FRAMES)
    video.save(IMAGES / "salt_crystal.gif", PillowWriter(fps=12), dpi=80)


if __name__ == "__main__":
    main()
