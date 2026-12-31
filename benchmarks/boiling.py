"""Where liquids boil, against the reference data of the NIST and against measurements.

1. The liquid of Lennard-Jones, against the NIST.
2. Ethane, against the NIST with the same potential, and against its measured properties.
3. Methane and ethylene, against their measured properties.
4. The critical point of the four, from the densities.

It uses all the cores of the computer but two, and takes some 25 minutes with 14 of them. Each run
is saved in ``boiling.json``.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import CubicSpline, PchipInterpolator

from nbodynamics import BAR, BOLTZMANN, GRAM, Molecule, boiling

RESULTS = Path(__file__).with_suffix(".json")
IMAGES = Path(__file__).parent.parent / "docs" / "images"
KILOJOULE = 96.485332  # eV, in kJ / mol
SEEDS = 3
COLORS = {"methane": "#2a78d6", "ethylene": "#1baf7a", "ethane": "#eb6834"}

# Temperature, and then the vapour pressure, the densities of the vapour and the liquid, and the
# heat of vaporization. https://mmlapps.nist.gov/srs/LJ_PURE/sattmmc.htm, in units of the potential.
NIST = {
    0.70: (1.36959e-3, 1.99600e-3, 0.843739, 6.7621),
    0.75: (2.63525e-3, 3.62958e-3, 0.821911, 6.5883),
    0.80: (4.64539e-3, 6.09962e-3, 0.799867, 6.4043),
    0.85: (7.63583e-3, 9.64024e-3, 0.776854, 6.1988),
    0.90: (1.18493e-2, 1.45128e-2, 0.752806, 5.9698),
    1.00: (2.49576e-2, 2.95686e-2, 0.701018, 5.4236),
    1.10: (4.60204e-2, 5.50768e-2, 0.640799, 4.7010),
    1.15: (6.02112e-2, 7.41176e-2, 0.605204, 4.2343),
    1.20: (7.72251e-2, 1.00339e-1, 0.563158, 3.6486),
}
# https://mmlapps.nist.gov/srs/ETHANE/ethane_sat.htm, in K, bar, g / cm^3 and kJ / mol.
NIST_ETHANE = {
    160: (0.361, 0.000827, 0.5730, 14.19),
    180: (1.185, 0.002463, 0.5483, 13.56),
    200: (3.012, 0.005828, 0.5225, 12.83),
    220: (6.411, 0.011845, 0.4936, 11.93),
    240: (11.997, 0.02181, 0.4626, 10.86),
    260: (20.40, 0.03785, 0.4260, 9.46),
    280: (32.36, 0.06550, 0.3789, 7.46),
    300: (48.89, 0.1237, 0.3042, 4.11),
}
# The equations of state of Setzmann and Wagner (1991), Bucker and Wagner (2006) and Smukala et al.
# (2000), in the same units.
MEASURED = {
    "methane": {
        100: (0.34376, 0.0006746, 0.4389, 8.510),
        111.67: (1.0135, 0.001817, 0.4224, 8.195),
        125: (2.6876, 0.004467, 0.4021, 7.761),
        140: (6.4118, 0.01015, 0.3769, 7.141),
        150: (10.400, 0.01633, 0.3579, 6.619),
        160: (15.921, 0.02538, 0.3363, 5.972),
        170: (23.283, 0.03897, 0.3105, 5.138),
        180: (32.852, 0.06138, 0.2762, 3.961),
    },
    "ethylene": {
        140: (0.1185, 0.0002876, 0.6080, 14.65),
        169.38: (1.0134, 0.002088, 0.5677, 13.53),
        190: (2.9542, 0.005644, 0.5371, 12.63),
        210: (6.7232, 0.01234, 0.5045, 11.58),
        230: (13.196, 0.02418, 0.4674, 10.28),
        250: (23.296, 0.04497, 0.4220, 8.537),
        265: (33.898, 0.07262, 0.3765, 6.676),
    },
    "ethane": {
        160: (0.21405, 0.000489, 0.5736, 15.61),
        180: (0.78638, 0.001625, 0.5495, 14.89),
        200: (2.1723, 0.00417, 0.5240, 14.07),
        220: (4.9205, 0.009017, 0.4963, 13.09),
        240: (9.6679, 0.01743, 0.4653, 11.90),
        260: (17.118, 0.03158, 0.4291, 10.38),
        280: (28.067, 0.05637, 0.3827, 8.282),
    },
}
# Temperature and density of the critical point.
CRITICAL = {
    "Lennard-Jones": (1.312, 0.316),  # Potoff and Panagiotopoulos (1998)
    "methane": (190.56, 0.1627),
    "ethylene": (282.35, 0.2142),
    "ethane": (305.32, 0.2062),
}


def boil(case):
    """Pressure, densities and heat at one temperature, and their errors."""
    name, temperature, seed = case
    if name == "Lennard-Jones":
        atom = Molecule(["A"], [[0.0, 0, 0]], [GRAM], [0.0], [1.0], [1.0])
        found, units = boiling(atom, temperature, seed=seed), np.ones(4)
    else:
        found = boiling(name, temperature * BOLTZMANN, seed=seed)
        units = np.array([1 / BAR, 1, 1, KILOJOULE])
    both = [[a.pressure, a.vapour, a.liquid, a.heat] for a in (found, found.error)]
    return units * both


def critical(temperatures, values, errors):
    """Critical point, from the densities of the liquid and the vapour above 0.75 times it.

    Their difference goes to zero as the power 0.326 of the distance to it, and their mean is a
    straight line.
    """
    random = np.random.default_rng(1)
    found = []
    for _ in range(400):
        some = values[:, 1:3] + errors[:, 1:3] * random.standard_normal(errors[:, 1:3].shape)
        wide = np.ptp(some, axis=1) ** (1 / 0.326)
        near = temperatures > 0.75 * temperatures.max()
        slope, start = np.polyfit(temperatures[near], wide[near], 1)
        top = -start / slope
        middle = np.polyfit(temperatures[near], some[near].mean(axis=1), 1)
        found.append((top, np.polyval(middle, top)))
    return np.mean(found, axis=0), np.std(found, axis=0)


def measured(name):
    """Smooth curves through the measured values: densities, their temperatures, and pressure."""
    temperatures = np.array(list(MEASURED[name]), dtype=float)
    values = np.array(list(MEASURED[name].values()))
    top, middle = CRITICAL[name]
    # In this variable the densities are smooth up to the critical point.
    near = np.append((1 - temperatures / top) ** 0.326, 0)
    fine = np.linspace(0, near[0], 100)
    vapour, fluid = (
        PchipInterpolator(near[::-1], np.append(values[:, k], middle)[::-1])(fine) for k in (1, 2)
    )
    heights = top * (1 - fine ** (1 / 0.326))
    warm = np.linspace(temperatures[0], temperatures[-1], 100)
    line = CubicSpline(-1 / temperatures, np.log(values[:, 0]))
    densities = np.concatenate([vapour[::-1], fluid])
    return densities, np.concatenate([heights[::-1], heights]), warm, np.exp(line(-1 / warm))


def draw(results):
    """Densities and vapour pressure of the three gases, simulated and measured."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.9), layout="constrained")
    points = {"fmt": "o", "ms": 5.5, "mec": "white", "mew": 0.8}
    places = {"methane": (0, 9), "ethylene": (-6, 9), "ethane": (6, -28)}
    for name, color in COLORS.items():
        temperatures, values, errors = results[name]
        densities, heights, warm, pressures = measured(name)
        left.plot(densities, heights, color=color, lw=1.6)
        right.semilogy(warm, pressures, color=color, lw=1.6)
        for k in (1, 2):
            left.errorbar(values[:, k], temperatures, xerr=2 * errors[:, k], color=color, **points)
        right.errorbar(temperatures, values[:, 0], 2 * errors[:, 0], color=color, **points)
        text = {"textcoords": "offset points", "ha": "center", "color": "0.2"}
        # Ethylene is below its curve, because the one of ethane is just above.
        away = (0, -14) if name == "ethylene" else (0, 5)
        top, middle = CRITICAL[name]
        left.annotate(name.capitalize(), (middle, top), away, **text)
        right.annotate(name.capitalize(), (warm[-1], values[-1, 0]), places[name], **text)
    left.set(xlabel="Density (g / cm$^3$)", ylabel="Temperature (K)", ylim=(90, 330))
    right.set(xlabel="Temperature (K)", ylabel="Vapour pressure (bar)", ylim=(0.08, 90))
    right.set_xlim(90, 300)
    right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    line = left.plot([], [], color="0.4", lw=1.6, label="Measured")
    point = left.plot([], [], "o", ms=5.5, color="0.4", label="Simulation")
    right.legend(handles=[*line, *point], frameon=False, loc="lower right")
    for ax in (left, right):
        ax.grid(color="0.92")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(IMAGES / "boiling.png", dpi=150)


def analyse(runs):
    """Mean of the runs of each case, against the published values, and the critical points."""
    published = {"Lennard-Jones": NIST, **MEASURED}
    results = {}
    for name, table in published.items():
        values, errors = [], []
        for temperature in table:
            found = np.array([run for *case, run in runs if case[:2] == [name, temperature]])
            own = np.sqrt(np.mean(found[:, 1] ** 2, axis=0))
            spread = found[:, 0].std(axis=0, ddof=1)
            values.append(found[:, 0].mean(axis=0))
            errors.append(np.maximum(own, spread) / len(found) ** 0.5)
            others = {"published": table[temperature]}
            if name == "ethane":
                others = {"measured": table[temperature], "NIST": NIST_ETHANE[temperature]}
            both = zip(values[-1], errors[-1], strict=True)
            line = f"{name} at {temperature}: " + "  ".join(f"{a:.4g} +- {b:.1g}" for a, b in both)
            for title, other in others.items():
                away = 100 * (values[-1] / np.array(other) - 1)
                line += f"   {title}: " + " ".join(f"{x:+.1f} %" for x in away)
            print(line)
        point, error = critical(np.array(list(table)), np.array(values), np.array(errors))
        print(f"{name}: critical point {point} +- {error}, published {CRITICAL[name]}")
        results[name] = np.array(list(table)), np.array(values), np.array(errors)
    return results


def main():
    published = {"Lennard-Jones": NIST, **MEASURED}
    # The molecules of two atoms first, because they take longer.
    cases = [(n, t, s) for n in reversed(published) for t in published[n] for s in range(SEEDS)]
    runs = []
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        jobs = {pool.submit(boil, case): case for case in cases}
        for job in as_completed(jobs):
            runs.append([*jobs[job], job.result().tolist()])
            RESULTS.write_text(json.dumps(sorted(runs)))
            print(f"{len(runs)} of {len(cases)}:", *jobs[job], flush=True)
    draw(analyse(runs))


if __name__ == "__main__":
    main()
