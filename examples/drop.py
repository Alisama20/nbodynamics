"""A cube of water in an empty box becomes a drop, because of the surface tension."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from verletnbody import BOLTZMANN, FEMTOSECOND, Langevin, Simulation, liquid

IMAGE = Path(__file__).parent.parent / "docs" / "images" / "drop.gif"

water = liquid({"SPC/E": 343}, density=0.997, seed=1)
side = water.box[0]
# Bring each molecule whole inside the cube.
oxygen = water.atoms == "O"
start = water.positions - side * np.floor(water.positions[oxygen] / side)[water.molecules]
drop = Simulation(
    start,
    0 * water.positions,
    water.masses,
    water.forces,
    box=3 * side,
    rigid=water.rigid,
    bath=Langevin(300 * BOLTZMANN, friction=0.02),
    seed=1,
)
run = drop.run(step=2 * FEMTOSECOND, steps=8000, every=100)

# How long it is along the axes of the cube, and along its diagonals.
centres = run.positions[:, oxygen]
centres = centres - centres.mean(axis=1, keepdims=True)
corners = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]) / np.sqrt(3)
diagonal = np.mean(np.sum((centres @ corners.T) ** 4, axis=2), axis=1) / 4
axis = np.mean(np.sum(centres**4, axis=2), axis=1) / 3
print("Mean of x^4 along the diagonals over the one along the axes (1 in a sphere)")
print(
    f"  at the start {diagonal[0] / axis[0]:.2f}, at the end {np.mean((diagonal / axis)[-20:]):.2f}"
)

fig, ax = plt.subplots(figsize=(3.6, 3.6))
fig.subplots_adjust(0, 0, 1, 1)
sizes = np.where(oxygen, 90, 28)
colors = np.where(oxygen[:, None], [0.89, 0.29, 0.28], [0.95, 0.94, 0.92])
dots = ax.scatter([], [], edgecolor="0.25", lw=0.3)
label = ax.text(0.03, 0.95, "", transform=ax.transAxes)
ax.set(xlim=(-0.85 * side, 0.85 * side), ylim=(-0.85 * side, 0.85 * side), aspect="equal")
ax.axis("off")


def draw(frame):
    x, y, depth = (run.positions[frame] - run.positions[frame, oxygen].mean(axis=0)).T
    order = np.argsort(depth)
    # The atoms at the back are paler.
    pale = np.round(np.clip(0.35 - depth[order] / side, 0, 0.7), 1)[:, None]
    dots.set_offsets(np.stack([x, y], axis=1)[order])
    dots.set_sizes(sizes[order])
    dots.set_facecolor(colors[order] * (1 - pale) + pale)
    label.set_text(f"{(run.times[frame] - run.times[0]) / FEMTOSECOND / 1000:.1f} ps")


FuncAnimation(fig, draw, frames=len(run.times)).save(IMAGE, PillowWriter(fps=12), dpi=80)
