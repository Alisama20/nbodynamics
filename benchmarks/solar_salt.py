"""Molten nitrates and solar salt, against measurements.

1. The density without pressure of NaNO3, KNO3 and solar salt.
2. The diffusion of their ions at 673 K, and the conductivity.

The potential is the one of Anagnostopoulos, Alexiadis and Ding (2019). It takes some 90 minutes
on 14 cores. The results are saved in ``solar_salt.json``.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nbodynamics import (
    BAR,
    BOLTZMANN,
    FEMTOSECOND,
    Langevin,
    Simulation,
    liquid,
    mean_square_displacement,
)

RESULTS = Path(__file__).with_suffix(".json")
IMAGES = Path(__file__).parent.parent / "docs" / "images"
SIEMENS = 1.602176634e4 * FEMTOSECOND  # e^2 / (eV angstrom time), in S / cm
STEP = FEMTOSECOND
REPLICAS = 14
MIXTURES = {
    "NaNO3": {"nitrate": 120, "sodium": 120},
    "KNO3": {"nitrate": 120, "potassium": 120},
    "solar salt": {"nitrate": 120, "sodium": 77, "potassium": 43},  # 60 % of NaNO3 by weight
}
# Density that I expect, to start from.
GUESS = {
    ("NaNO3", 673): 1.75,
    ("KNO3", 673): 1.70,
    ("solar salt", 573): 1.77,
    ("solar salt", 673): 1.71,
    ("solar salt", 823): 1.62,
}


def measured_density(salt, kelvin):
    """Density in g / cm^3. Janz et al. (1968) and, for solar salt, Zavoico (2001)."""
    if salt == "solar salt":
        return 2.090 - 0.636e-3 * (kelvin - 273.15)
    return {"NaNO3": 2.320 - 0.715e-3 * kelvin, "KNO3": 2.315 - 0.729e-3 * kelvin}[salt]


def measured_conductivity(salt, kelvin):
    """Conductivity in S / cm. Janz et al. (1968)."""
    terms = {"NaNO3": (0, 4.3835e-3, -1.5713), "KNO3": (-0.5779e-6, 3.7376e-3, -1.4347)}
    return float(np.polyval(terms[salt], kelvin))


def melt(salt, temperature, density, seed):
    """Make the liquid, and bring it to a temperature (K)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    salt = liquid(MIXTURES[salt], density, cutoff=10.0, seed=seed)
    hot = Langevin(1200 * BOLTZMANN, friction=0.1)
    fluid = Simulation(
        salt.positions,
        0 * salt.positions,
        salt.masses,
        salt.forces,
        box=salt.box,
        bath=hot,
        seed=seed,
    )
    fluid.run(STEP, 4000, 4000)
    fluid.bath = Langevin(temperature * BOLTZMANN, friction=0.1)
    fluid.run(STEP, 6000, 6000)
    return fluid, salt


def pressure(case):
    """Mean pressure (bar) with a heat bath, in 20 ps."""
    fluid, salt = melt(*case)
    run = fluid.run(STEP, 20000, 10)
    beyond = salt.forces[0].tail(len(salt.masses) / np.prod(salt.box))[1]
    return (run.pressure.mean() + beyond) / BAR


def motion(case):
    """Conductivity (S / cm) and diffusion (1e-5 cm^2 / s) of the ions, in 60 ps without a bath."""
    fluid, salt = melt(*case)
    fluid.bath = None
    run = fluid.run(STEP, 60000, 20)
    time = (run.times - run.times[0]) / FEMTOSECOND / 1000  # ps

    def slope(points, start, end):
        """Slope of the mean square displacement between two times, in angstrom^2 / ps."""
        line = (time > start) & (time < end)
        return np.polyfit(time[line], mean_square_displacement(points)[line], 1)[0]

    # The dipole of the box has a lot of noise at long times. An ion needs some 5 ps to leave the
    # ones around it.
    dipole = np.einsum("p,fpk->fk", salt.charges, run.relative)[:, None]
    current = slope(dipole, 1, 5) / (1000 * FEMTOSECOND)
    conductivity = current / (6 * np.prod(salt.box) * run.temperature.mean()) * SIEMENS
    nitrate = slope(run.relative[:, salt.atoms == "N"], 5, 20) / 6 * 10
    metal = slope(run.relative[:, np.isin(salt.atoms, ["Na", "K"])], 5, 20) / 6 * 10
    return conductivity, nitrate, metal


def draw(densities):
    """Density of the three liquids with the temperature, simulated and measured."""
    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    ranges = {"solar salt": (533, 873), "NaNO3": (590, 730), "KNO3": (620, 870)}
    colors = {"solar salt": "#eb6834", "NaNO3": "#2a78d6", "KNO3": "#1baf7a"}
    names = {"solar salt": "Solar salt", "NaNO3": "NaNO$_3$", "KNO3": "KNO$_3$"}
    for salt, color in colors.items():
        kelvin = np.array(ranges[salt])
        points = np.array([line[1:4] for line in densities if line[0] == salt])
        ax.plot(kelvin, measured_density(salt, kelvin), color=color, lw=2)
        ax.errorbar(*points.T[:2], 2 * points[:, 2], fmt="o", ms=8, color=color, label=names[salt])
    ax.text(700, 1.90, "Measured (lines)", color="0.35")
    ax.text(560, 1.66, "Simulation (points)", color="0.35")
    ax.set(xlabel="Temperature (K)", ylabel="Density (g / cm$^3$)")
    ax.grid(color="0.92")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(IMAGES / "nitrates.png", dpi=150)


def main(parts=("density", "motion")):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    with ProcessPoolExecutor(min(REPLICAS, max(1, os.cpu_count() - 2))) as pool:
        if "density" in parts:
            results["density"] = []
            cases = {
                state: [(*state, guess * (0.98 + 0.02 * (k % 3)), k) for k in range(9)]
                for state, guess in GUESS.items()
            }
            jobs = {state: [pool.submit(pressure, one) for one in cases[state]] for state in cases}
            for state in GUESS:
                pressures = [job.result() for job in jobs[state]]
                densities = [case[2] for case in cases[state]]
                curve, spread = np.polyfit(pressures, densities, 1, cov=True)
                line = [*state, curve[1], spread[1, 1] ** 0.5, measured_density(*state)]
                results["density"].append(line)
                print("{} at {} K: {:.3f} +- {:.3f} g / cm^3, measured {:.3f}".format(*line))
            RESULTS.write_text(json.dumps(results))
        if "motion" in parts:
            results["motion"] = {}
            for salt, temperature, density, *_ in results["density"]:
                if temperature != 673:
                    continue
                cases = [(salt, temperature, density, k) for k in range(REPLICAS)]
                values = np.array(list(pool.map(motion, cases)))
                errors = values.std(axis=0, ddof=1) / REPLICAS**0.5
                results["motion"][salt] = np.stack([values.mean(axis=0), errors], axis=1).tolist()
                print(salt, "at 673 K: conductivity, and diffusion of the nitrate and the metal")
                print(results["motion"][salt], flush=True)
                if salt != "solar salt":
                    print(f"  measured conductivity {measured_conductivity(salt, 673):.2f}")
                RESULTS.write_text(json.dumps(results))
    draw(results["density"])


if __name__ == "__main__":
    main()
