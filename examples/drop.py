"""A bar of water at 340 K in an empty box becomes a drop, because of the surface tension."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from verletnbody import BOLTZMANN, FEMTOSECOND, Langevin, Simulation, liquid

IMAGE = Path(__file__).parent.parent / "docs" / "images" / "drop.gif"

TEMPERATURE = 340 * BOLTZMANN
STEP = 2 * FEMTOSECOND


def simulate(liquid, positions, velocities, box, friction):
    bath = Langevin(TEMPERATURE, friction)
    masses, forces, rigid = liquid.masses, liquid.forces, liquid.rigid
    return Simulation(
        positions, velocities, masses, forces, box=box, rigid=rigid, bath=bath, seed=1
    )


# A small cube of water in equilibrium, with whole molecules.
cube = liquid({"SPC/E": 100}, density=0.98, seed=1)
side = cube.box[0]
warm = simulate(cube, cube.positions, 0 * cube.positions, cube.box, friction=0.05)
warm.run(STEP, 3000, 3000)
first = warm.positions[cube.atoms == "O"]
whole = warm.positions - side * np.floor(first / side)[cube.molecules]

# The bar is three times the same cube.
water = liquid({"SPC/E": 300}, density=0.98, seed=1)
bar = np.concatenate([whole + np.array([k * side, 0, 0]) for k in range(3)])
speeds = np.tile(warm.velocities, (3, 1))
drop = simulate(water, bar, speeds, [4.5 * side, 3 * side, 3 * side], friction=0.005)
run = drop.run(STEP, steps=15000, every=250)

oxygen = water.atoms == "O"
centres = run.positions[:, oxygen]
x2, y2, z2 = np.var(centres, axis=1).T
print("Mean of x^2 over the one of y^2 and z^2 (1 in a sphere)")
print(f"  at the start {x2[0] / (y2 + z2)[0] * 2:.1f}, at the end {x2[-1] / (y2 + z2)[-1] * 2:.1f}")

fig, ax = plt.subplots(figsize=(5.4, 3.4))
fig.subplots_adjust(0, 0, 1, 1)
sizes = np.where(oxygen, 85, 26)
colors = np.where(oxygen[:, None], [0.89, 0.29, 0.28], [0.95, 0.94, 0.92])
dots = ax.scatter([], [], edgecolor="0.25", lw=0.3)
label = ax.text(0.02, 0.93, "", transform=ax.transAxes)
ax.set(xlim=(-1.8 * side, 1.8 * side), ylim=(-1.13 * side, 1.13 * side), aspect="equal")
ax.axis("off")


def draw(frame):
    x, y, depth = (run.positions[frame] - run.positions[frame, oxygen].mean(axis=0)).T
    order = np.argsort(depth)
    # The atoms at the back are paler.
    pale = np.round(np.clip(0.35 - 0.8 * depth[order] / side, 0, 0.7), 1)[:, None]
    dots.set_offsets(np.stack([x, y], axis=1)[order])
    dots.set_sizes(sizes[order])
    dots.set_facecolor(colors[order] * (1 - pale) + pale)
    label.set_text(f"{(run.times[frame] - run.times[0]) / FEMTOSECOND / 1000:.1f} ps")


FuncAnimation(fig, draw, frames=len(run.times)).save(IMAGE, PillowWriter(fps=12), dpi=80)
