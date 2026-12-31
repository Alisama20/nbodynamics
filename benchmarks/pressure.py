"""Density of three liquids at constant pressure, against other programs.

1. Water at 298 K and 1 bar, and how much it shrinks with the pressure.
2. Solar salt at 673 K.
3. Molten NaCl at its melting point, 1082 K.

The other two scripts, ``solar_salt.py`` and ``molten_salts.py``, look for the density without
pressure in boxes of constant volume. It takes some 50 minutes on 14 cores. The results are saved
in ``pressure.json``.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import molten_salts
import numpy as np
import solar_salt

from nbodynamics import BAR, BOLTZMANN, FEMTOSECOND, GRAM, Langevin, Simulation, liquid

RESULTS = Path(__file__).with_suffix(".json")
REPLICAS = 14
KELVIN = {"water": 298.15, "solar salt": 673, "NaCl": 1082}
STEPS = {"water": 2, "solar salt": 1, "NaCl": 4}  # fs
# OpenMM with the same potential, my runs, and J. L. Aragones et al. (2012) for the NaCl.
OTHERS = {"water": 0.9985, "solar salt": 1.739, "NaCl": 1.465}


def settle(name, seed):
    """Make a liquid with a volume that does not change yet."""
    if name == "solar salt":
        return solar_salt.melt(name, KELVIN[name], 1.70, seed)[0]
    if name == "NaCl":
        return molten_salts.melt(name, KELVIN[name], 1.42, seed)[0]
    water = liquid({"SPC/E": 216}, 0.98, seed=seed)
    fluid = Simulation(
        water.positions,
        0 * water.positions,
        water.masses,
        water.forces,
        box=water.box,
        rigid=water.rigid,
        bath=Langevin(KELVIN[name] * BOLTZMANN, friction=0.05),
        seed=seed,
    )
    fluid.run(2 * FEMTOSECOND, 2000, 2000)
    return fluid


def simulate(case):
    """Volume of a box at 1 bar, in 40 ps, after 10 ps that do not count."""
    name, seed = case
    os.environ["OMP_NUM_THREADS"] = "1"
    fluid = settle(name, seed)
    fluid.pressure = BAR
    step, every = STEPS[name] * FEMTOSECOND, 100 // STEPS[name]
    fluid.run(step, 100 * every, 100 * every)
    run = fluid.run(step, 400 * every, every)
    return run.volume.tolist(), float(run.masses.sum()) / GRAM


def main():
    results = {}
    with ProcessPoolExecutor(min(REPLICAS, max(1, os.cpu_count() - 2))) as pool:
        jobs = {name: [pool.submit(simulate, (name, s)) for s in range(REPLICAS)] for name in STEPS}
        for name, runs in jobs.items():
            volumes = np.array([job.result()[0] for job in runs])
            density = runs[0].result()[1] / volumes
            heat = KELVIN[name] * BOLTZMANN / BAR
            # From how much the volume changes, in 1e-6 / bar.
            spread = np.mean((volumes - volumes.mean()) ** 2, axis=1)
            soft = 1e6 * spread / (volumes.mean() * heat)
            results[name] = {
                key: [float(x.mean()), float(x.std(ddof=1) / REPLICAS**0.5)]
                for key, x in {"density": density.mean(axis=1), "compressibility": soft}.items()
            }
            print(name, results[name], "other program", OTHERS[name], flush=True)
            RESULTS.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
