"""Molten salts with the potential of Tosi and Fumi, against measurements and other programs.

1. The density without pressure and the conductivity of four molten chlorides.
2. The density of molten NaCl at its melting point.
3. The structure and the diffusion of molten NaCl at 1550 K.

The boxes have 512 ions. With 216 the pressure is 330 bar too low, and the density 1.4 % too high;
with 1000 it is the same as with 512. The last part has 216 ions, because the published simulation
has 250 and the diffusion depends on the size.

It uses all the cores of the computer but two, and takes some 40 minutes with 14 of them. The
results are saved in ``molten_salts.json``.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from verletnbody import (
    BAR,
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

RESULTS = Path(__file__).with_suffix(".json")
IMAGES = Path(__file__).parent.parent / "docs" / "images"
GRAM = 6.02214076e23 * 1e-24  # g / cm^3, in atomic masses over angstrom^3
SIEMENS = 1.602176634e4 * FEMTOSECOND  # e^2 / (eV angstrom time), in S / cm
SPREAD = 0.1 * FEMTOSECOND  # angstrom^2 over time, in cm^2 / s
STEP = 4 * FEMTOSECOND
REPLICAS = 14
# Densities near the ones without pressure, to start from.
GUESS = {
    ("NaCl", 1082): 1.465,
    ("LiCl", 1000): 1.37,
    ("NaCl", 1150): 1.43,
    ("KCl", 1150): 1.33,
    ("RbCl", 1150): 1.93,
}
CUTOFF = 9.3

# Temperature, and measured density (g / cm^3) and conductivity (S / cm). Janz et al. (1968),
# NSRDS-NBS 15, tables 19 to 22.
MEASURED = {
    "LiCl": (1000, 1.8842 - 0.4328, -2.0647 + 12.1271 - 3.7641),
    "NaCl": (1150, 2.1393 - 0.5430 * 1.15, -2.4975 + 8.0431 * 1.15 - 2.2227 * 1.15**2),
    "KCl": (1150, 2.1359 - 0.5831 * 1.15, -3.99005 + 9.0222 * 1.15 - 3.0 * 1.15**2),
    "RbCl": (1150, 3.1210 - 0.8832 * 1.15, -3.6290 + 7.3405 * 1.15 - 2.1918 * 1.15**2),
}


def melt(salt, temperature, density, seed, cells=4):
    """Melt a crystal, and bring it to a temperature (K) and a density (g / cm^3)."""
    pair = TosiFumi(salt, [1, -1]).masses.sum()
    solid = crystal("rock salt", cells, (4 * pair / (density * GRAM)) ** (1 / 3))
    charges = 1 - 2 * solid.kinds
    ions = TosiFumi(salt, charges, CUTOFF, smooth=False)
    forces = [ions, Coulomb(charges, COULOMB, CUTOFF)]
    start = solid.positions
    hot = Langevin(2500 * BOLTZMANN, friction=0.1)
    liquid = Simulation(start, 0 * start, ions.masses, forces, box=solid.box, bath=hot, seed=seed)
    liquid.run(STEP / 2, 4000, 4000)
    liquid.bath = Langevin(temperature * BOLTZMANN, friction=0.1)
    liquid.run(STEP, 4000, 4000)
    return liquid, ions, charges


def pressure(case):
    """Mean pressure (bar) with a heat bath, in 40 ps."""
    liquid, ions, charges = melt(*case)
    run = liquid.run(STEP, 10000, 10)
    return (run.pressure.mean() + ions.tail(len(charges) / np.prod(liquid.box))[1]) / BAR


def motion(case):
    """Slopes of the displacements of both ions and of the total dipole, without a bath."""
    liquid, _, charges = melt(*case)
    liquid.bath = None
    run = liquid.run(STEP, 25000, 10)
    paths = run.relative
    dipole = np.einsum("p,fpk->fk", charges, paths)[:, None]
    parts = paths[:, charges > 0], paths[:, charges < 0], dipole
    time = run.times - run.times[0]
    line = (time > 1000 * FEMTOSECOND) & (time < 4000 * FEMTOSECOND)
    slopes = [np.polyfit(time[line], mean_square_displacement(part)[line], 1)[0] for part in parts]
    heat = 6 * np.prod(liquid.box) * run.temperature.mean()
    return slopes[0] / 6 * SPREAD, slopes[1] / 6 * SPREAD, slopes[2] / heat * SIEMENS


def structure(case):
    """Radial distribution of the three pairs of ions, in 40 ps."""
    liquid, _, charges = melt(*case)
    run = liquid.run(STEP, 10000, 50)
    plus, minus = run.positions[:, charges > 0], run.positions[:, charges < 0]
    distance, opposite = radial_distribution(plus, liquid.box, 90, 9.0, others=minus)
    first = radial_distribution(plus, liquid.box, 90, 9.0)[1]
    second = radial_distribution(minus, liquid.box, 90, 9.0)[1]
    return distance, opposite, first, second


def mean(values):
    """Mean of the replicas and its standard error."""
    values = np.asarray(values)
    return values.mean(axis=0).tolist(), (values.std(axis=0, ddof=1) / len(values) ** 0.5).tolist()


def zero_pressure(cases, pressures):
    """Density without pressure and its error, from a parabola through all the pressures."""
    densities = [case[2] for case in cases]
    curve, covariance = np.polyfit(pressures, densities, 2, cov=True)
    return float(curve[-1]), float(covariance[-1, -1] ** 0.5)


def draw(results):
    """Density and conductivity of the four chlorides, simulated and measured."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    labels = {"density": "Density (g / cm$^3$)", "conductivity": "Conductivity (S / cm)"}
    place = np.arange(len(MEASURED))
    for ax, (name, label) in zip(axes, labels.items(), strict=True):
        value, error, measured = np.transpose([results[salt][name] for salt in MEASURED])
        ax.bar(place - 0.19, measured, 0.36, color="#c9c8c2", label="Measured")
        ax.bar(place + 0.19, value, 0.36, color="#2a78d6", label="Simulation")
        ax.errorbar(place + 0.19, value, 2 * error, fmt="none", ecolor="0.2", capsize=3)
        ax.set_xticks(place, [f"{salt}\n{results[salt]['temperature']} K" for salt in MEASURED])
        ax.set_ylabel(label)
        ax.grid(axis="y", color="0.92")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False)
    fig.savefig(IMAGES / "chlorides.png", dpi=150)


def main():
    results = {}
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        # Nine pressures for each state, around the density that I expect.
        cases = {
            state: [(*state, GUESS[state] * (0.98 + 0.02 * (k % 3)), k) for k in range(9)]
            for state in GUESS
        }
        jobs = {state: [pool.submit(pressure, case) for case in cases[state]] for state in cases}
        found = {
            state: zero_pressure(cases[state], [job.result() for job in jobs[state]])
            for state in cases
        }
        density, width = results["melting"] = found.pop(("NaCl", 1082))
        print({state: [round(x, 4) for x in value] for state, value in found.items()}, flush=True)
        print(f"NaCl at 1082 K: density {density:.3f} +- {width:.3f} g / cm^3, published 1.465")
        fluids = [(*state, density) for state, (density, _) in found.items()]
        jobs = {f: [pool.submit(motion, (*f, seed)) for seed in range(REPLICAS)] for f in fluids}
        hot = [("NaCl", 1550, 1.3793, seed, 3) for seed in range(REPLICAS)]
        moves, shapes = ([pool.submit(job, case) for case in hot] for job in (motion, structure))
        for (salt, temperature), (density, width) in found.items():
            _, dense, conductivity = MEASURED[salt]
            fluid = salt, temperature, density
            value, error = mean([job.result() for job in jobs[fluid]])
            results[salt] = {
                "temperature": temperature,
                "density": [density, width, dense],
                "conductivity": [value[2], error[2], conductivity],
                "diffusion": [value[:2], error[:2]],
            }
            print(
                f"{salt} at {temperature} K: density {density:.3f} +- {width:.3f}, measured "
                f"{dense:.3f}; conductivity {value[2]:.2f} +- {error[2]:.2f} S / cm, measured "
                f"{conductivity:.2f}",
                flush=True,
            )
        value, error = mean([job.result() for job in moves])
        results["hot"] = {"diffusion": [value[:2], error[:2]]}
        print("NaCl at 1550 K: diffusion (cm^2 / s)", value[:2], "+-", error[:2])
        results["structure"] = np.mean([job.result() for job in shapes], axis=0).tolist()
    RESULTS.write_text(json.dumps(results))
    draw(results)


if __name__ == "__main__":
    main()
