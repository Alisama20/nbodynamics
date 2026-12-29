"""Gravity of many bodies: time and error of the groups, and two exact solutions.

It takes a few minutes and makes the figure of the method page.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from nbodynamics import Gravity, Simulation

IMAGES = Path(__file__).parent.parent / "docs" / "images"
COUNTS = [1000, 3000, 10_000, 30_000, 100_000, 300_000]
TOLERANCES = {1e-2: "#2a78d6", 1e-3: "#eb6834", 1e-4: "#1baf7a"}


def directions(count, rng):
    points = rng.standard_normal((count, 3))
    return points / np.linalg.norm(points, axis=1)[:, None]


def cluster(count, rng):
    """Positions and velocities of a sphere of Plummer in equilibrium, without the last 1 %."""
    radius = 1 / np.sqrt(rng.uniform(0, 0.99, count) ** (-2 / 3) - 1)
    escape = np.sqrt(2) * (1 + radius**2) ** -0.25
    speed = escape * np.sqrt(rng.beta(1.5, 4.5, count))
    return radius[:, None] * directions(count, rng), speed[:, None] * directions(count, rng)


def exact_on_some(x, masses, softening, rng):
    """Acceleration of 1000 bodies from all the others."""
    some = np.sort(rng.choice(len(x), min(1000, len(x)), replace=False))
    force = Gravity(softening=softening)
    parts = [force.add_rows(x, masses, block).forces for block in np.array_split(some, 100)]
    return some, np.concatenate(parts) / masses[some, None]


def measure():
    """Time and error for several numbers of bodies."""
    rng = np.random.default_rng(1)
    times, errors = {None: []}, {}
    for count in COUNTS:
        x, _ = cluster(count, rng)
        masses, softening = np.full(count, 1 / count), 0.05
        if count <= 30_000:
            start = perf_counter()
            Gravity(softening=softening).evaluate(x, masses, None)
            times[None].append(perf_counter() - start)
        some, exact = exact_on_some(x, masses, softening, rng)
        for tolerance in TOLERANCES:
            force = Gravity(softening=softening, tolerance=tolerance)
            force.evaluate(x, masses, None)
            start = perf_counter()
            result = force.evaluate(x, masses, None)
            times.setdefault(tolerance, []).append(perf_counter() - start)
            error = np.linalg.norm(result.forces[some] / masses[some, None] - exact)
            errors.setdefault(tolerance, []).append(error / np.linalg.norm(exact))
    print("bodies   " + "".join(f"{count:>10,}" for count in COUNTS))
    for tolerance, row in times.items():
        name = "all pairs" if tolerance is None else f"{tolerance:9.0e}"
        print(f"{name}" + "".join(f"{time:8.3f} s" for time in row))
        if tolerance is not None:
            print("   error " + "".join(f"{error:10.1e}" for error in errors[tolerance]))
    return times


def collapse():
    """Let a cold uniform sphere fall on itself. Its radius follows a cycloid."""
    count = 20_000
    rng = np.random.default_rng(2)
    x = np.cbrt(rng.uniform(0, 1, count))[:, None] * directions(count, rng)
    stars = Simulation(x, 0 * x, 1 / count, Gravity(softening=0.01, tolerance=5e-3))
    end = np.pi / np.sqrt(8)  # of the collapse, for a mass and a radius of one
    run = stars.run(end / 200, 180, 20)
    size = np.sqrt(np.mean(np.sum(run.positions**2, axis=2), axis=1))
    angle = np.linspace(0, np.pi, 10_001)
    exact = np.interp(run.times, (angle + np.sin(angle)) / np.pi * end, (1 + np.cos(angle)) / 2)
    print("\nCollapse of a sphere: time over the one of the collapse, radius and exact radius")
    for time, one, other in zip(run.times / end, size / size[0], exact, strict=True):
        print(f"  {time:.2f}  {one:.4f}  {other:.4f}")


def equilibrium():
    """Check that a sphere of Plummer stays as it is."""
    x, v = cluster(20_000, np.random.default_rng(3))
    stars = Simulation(x, v, 1 / len(x), Gravity(softening=0.02, tolerance=5e-3))
    run = stars.run(0.05, 400, 100)
    radii = np.linalg.norm(run.positions - np.median(run.positions, axis=1)[:, None], axis=2)
    print("\nSphere of Plummer: time, and radius with 10, 50 and 80 % of the mass")
    for time, row in zip(run.times, np.quantile(radii, [0.1, 0.5, 0.8], axis=1).T, strict=True):
        print(f"  {time:4.0f} " + "".join(f"{radius:8.3f}" for radius in row))
    print(f"  Change of the energy: {np.ptp(run.energy) / abs(run.energy[0]):.0e}")


def draw(times):
    """Draw the time against the number of bodies."""
    fig, axes = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    exact = times[None]
    axes.plot(COUNTS[: len(exact)], exact, "o-", color="0.35", label="all the pairs")
    longer = np.array(COUNTS[len(exact) - 1 :])
    axes.plot(longer, exact[-1] * (longer / longer[0]) ** 2, "--", color="0.35")
    for tolerance, colour in TOLERANCES.items():
        axes.plot(COUNTS, times[tolerance], "o-", color=colour, label=f"tolerance {tolerance:g}")
    axes.set(xscale="log", yscale="log", xlabel="Bodies", ylabel="Time of the forces (s)")
    axes.grid(color="0.92")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "tree.png", dpi=150)


if __name__ == "__main__":
    draw(measure())
    collapse()
    equilibrium()
