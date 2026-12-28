"""Two galaxies pass close to each other, and the tide pulls out long tails of stars.

Each galaxy is a disc of stars inside a halo of dark matter, which is not drawn. Unit of length:
the scale of the discs. Unit of mass: one disc.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from verletnbody import Gravity, Simulation

IMAGES = Path(__file__).parent.parent / "docs" / "images"
STARS, DARK = 3000, 2200  # in each galaxy
HALO, CORE, EDGE = 5.0, 3.0, 12.0  # mass, scale and end of a halo
SOFTENING = 0.15
STEP, FRAMES, EVERY = 0.144, 90, 5


def halo_mass(radius):
    """Mass of the halo inside a radius, for a sphere of Plummer."""
    return HALO * (radius**2 / (radius**2 + CORE**2)) ** 1.5


def galaxy(rng):
    """Positions, velocities and masses of a galaxy at rest, with its disc in the plane xy."""
    # The halo: speeds from the distribution of a sphere of Plummer in equilibrium, a bit faster
    # because the disc also attracts it.
    share = halo_mass(EDGE) / HALO
    radius = CORE / np.sqrt(rng.uniform(0, share, DARK) ** (-2 / 3) - 1)
    inside = halo_mass(radius) + 1 - (1 + radius) * np.exp(-radius)
    escape = np.sqrt(2 * HALO) * (radius**2 + CORE**2) ** -0.25
    speed = escape * np.sqrt(rng.beta(1.5, 4.5, DARK) * inside / halo_mass(radius))
    directions = rng.standard_normal((2, DARK, 3))
    directions /= np.linalg.norm(directions, axis=2)[:, :, None]
    # The disc: circles with a small random motion.
    r = np.minimum(rng.gamma(2, 1, STARS), 6)
    angle = rng.uniform(0, 2 * np.pi, STARS)
    out = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
    along = np.stack([-np.sin(angle), np.cos(angle), 0 * angle], axis=1)
    circular = np.sqrt((halo_mass(r) + 1 - (1 + r) * np.exp(-r)) * r / (r**2 + SOFTENING**2))
    stars = r[:, None] * out + 0.08 * rng.standard_normal((STARS, 3)) * [0, 0, 1]
    motion = circular[:, None] * along
    motion += 0.22 * np.exp(-r / 3)[:, None] * rng.standard_normal((STARS, 3)) * [1, 1, 0.4]
    x = np.concatenate([stars, radius[:, None] * directions[0]])
    v = np.concatenate([motion, speed[:, None] * directions[1]])
    masses = np.repeat([1 / STARS, HALO * share / DARK], [STARS, DARK])
    return x, v - masses @ v / masses.sum(), masses


def meeting(rng):
    """Both galaxies on a parabola. The first one turns in the sense of the orbit."""
    one, other = galaxy(rng), galaxy(rng)
    turn = np.deg2rad(40)
    tilt = np.array([[1, 0, 0], [0, np.cos(turn), np.sin(turn)], [0, -np.sin(turn), np.cos(turn)]])
    other = other[0] @ tilt, other[1] @ tilt, other[2]
    total = one[2].sum() + other[2].sum()
    closest, start = 4.0, 16.0
    away = np.arccos(2 * closest / start - 1)  # angle from the closest point
    place = -start * np.array([np.cos(away), -np.sin(away), 0])
    speed = np.sqrt(total / (2 * closest)) * np.array([-np.sin(-away), 1 + np.cos(-away), 0])
    x = np.concatenate([one[0] - place / 2, other[0] + place / 2])
    v = np.concatenate([one[1] + speed / 2, other[1] - speed / 2])
    return x, v, np.concatenate([one[2], other[2]])


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    x, v, masses = meeting(np.random.default_rng(5))
    galaxies = Simulation(x, v, masses, Gravity(softening=SOFTENING, tolerance=1e-2))
    run = galaxies.run(STEP, EVERY * (FRAMES - 1), EVERY)
    print(f"Change of the energy: {np.ptp(run.energy) / abs(run.energy[0]):.0e}")

    count = STARS + DARK
    first, second = run.positions[:, :STARS], run.positions[:, count : count + STARS]
    fig, axes = plt.subplots(figsize=(4.6, 4.6), facecolor="#0b0e17")
    fig.subplots_adjust(0, 0, 1, 1)
    axes.set(xlim=(-19, 19), ylim=(-19, 19), aspect="equal")
    axes.axis("off")
    style = {"s": 2.0, "linewidths": 0, "alpha": 0.75}
    dots = [
        axes.scatter(*first[0, :, :2].T, color="#8ec5ff", **style),
        axes.scatter(*second[0, :, :2].T, color="#ffb27a", **style),
    ]

    def show(frame):
        for group, stars in zip(dots, (first, second), strict=True):
            group.set_offsets(stars[frame, :, :2])

    video = FuncAnimation(fig, show, FRAMES)
    video.save(IMAGES / "galaxies.gif", PillowWriter(fps=12), dpi=80)


if __name__ == "__main__":
    main()
