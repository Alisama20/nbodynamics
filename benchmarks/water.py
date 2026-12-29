"""Water at 298 K, rigid and with bonds that move, against published simulations and X-rays.

1. The energy, the diffusion and the dielectric constant.
2. The density of oxygen atoms around another one.
3. SPC/Fw once more, but with the temperature that the velocities show at 298 K. With a step of
   1 fs the bonds show 268 K, so the water has to be at 307 K. This is what a thermostat does if
   it uses these velocities.

It takes some 3 hours on 14 cores.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nbodynamics import (
    BOLTZMANN,
    COULOMB,
    FEMTOSECOND,
    Langevin,
    Simulation,
    liquid,
    mean_square_displacement,
    radial_distribution,
)

RESULTS = Path(__file__).with_suffix(".json")

# Model and temperature (K) of each case.
CASES = {"SPC/E": ("SPC/E", 298.15), "SPC/Fw": ("SPC/Fw", 298.15), "hotter": ("SPC/Fw", 307.0)}
DENSITY = 0.997
MOLECULES = 216
# Step (fs) of each model.
STEPS = {"SPC/E": 2, "SPC/Fw": 1}
REPLICAS = 14
BLOCKS, FRAMES = 20, 100  # 20 blocks of 10 ps, with a frame every 0.1 ps
# Viscosity (Pa s) of each model. Piskulich and Thompson (2021).
VISCOSITY = {"SPC/E": 0.713e-3, "SPC/Fw": 0.825e-3}
KJ = 96.48533212  # kJ / mol in one eV


def simulate(case):
    """Energy, square of the dipole, diffusion and structure in 200 ps without a bath."""
    name, seed = case
    model, temperature = CASES[name]
    os.environ["OMP_NUM_THREADS"] = "1"
    water = liquid({model: MOLECULES}, DENSITY, seed=seed)
    fluid = Simulation(
        water.positions,
        0 * water.positions,
        water.masses,
        water.forces,
        box=water.box,
        rigid=water.rigid,
        bath=Langevin(temperature * BOLTZMANN, friction=0.05),
        seed=seed,
    )
    step, every = STEPS[model] * FEMTOSECOND, 100 // STEPS[model]
    fluid.run(step, 200 * every, 200 * every)
    warm = fluid.run(step, 200 * every, every // 5)
    fluid.bath = None
    # Without a bath, the water must stay in its place, and with the mean energy of the bath.
    fluid.velocities -= water.masses @ fluid.velocities / water.masses.sum()
    kinetic = np.sum(water.masses * np.sum(fluid.velocities**2, axis=1)) / 2
    fluid.velocities *= np.sqrt((warm.energy.mean() - warm.potential[-1]) / kinetic)
    oxygen = water.atoms == "O"
    centres, dipoles, energy, heat, near = [], [], [], [], []
    for _ in range(BLOCKS):
        run = fluid.run(step, FRAMES * every, every)
        centres.append(run.positions[1:, oxygen])
        dipoles.append(np.einsum("a,fak->fk", water.charges, run.positions[1:]))
        energy.append(run.potential[1:].mean())
        heat.append(run.temperature.mean())
        near.append(radial_distribution(run.positions[1::2, oxygen], water.box, 180, 9.0)[1])
    tail = len(water.masses) * water.forces[0].tail(len(water.masses) / np.prod(water.box))[0]
    moved = mean_square_displacement(np.concatenate(centres))
    time = np.arange(len(moved)) * 0.1  # ps
    fit = (time > 2) & (time < 20)
    diffusion = np.polyfit(time[fit], moved[fit], 1)[0] / 6 * 10  # 1e-5 cm^2 / s
    # In a periodic box the diffusion is slower. This is the correction of Yeh and Hummer (2004).
    drag = 6 * np.pi * VISCOSITY[model] * water.box[0] * 1e-10
    diffusion += 1e9 * 2.837297 * 1.380649e-23 * temperature / drag
    return {
        "energy": (np.mean(energy) + tail) / MOLECULES * KJ,
        "temperature": np.mean(heat) / BOLTZMANN,
        "diffusion": diffusion,
        "dipole": np.concatenate(dipoles).tolist(),
        "structure": np.mean(near, axis=0).tolist(),
    }


def dielectric(dipoles, temperature):
    """Dielectric constant, from how much the total dipole changes."""
    volume = MOLECULES * 18.015 / (DENSITY * 0.602214076)
    square = np.mean(np.sum(np.square(dipoles), axis=-1))
    return 1 + 4 * np.pi * COULOMB * square / (3 * volume * temperature * BOLTZMANN)


def mean(values):
    return [float(np.mean(values)), float(np.std(values, ddof=1) / len(values) ** 0.5)]


def main(names=tuple(CASES)):
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    with ProcessPoolExecutor(min(REPLICAS, max(1, os.cpu_count() - 2))) as pool:
        for name in names:
            runs = list(pool.map(simulate, [(name, seed) for seed in range(REPLICAS)]))
            kelvin = CASES[name][1]
            results[name] = {
                key: mean([run[key] for run in runs])
                for key in ("energy", "temperature", "diffusion")
            }
            results[name]["dielectric"] = mean([dielectric(run["dipole"], kelvin) for run in runs])
            results[name]["structure"] = np.mean(
                [run["structure"] for run in runs], axis=0
            ).tolist()
            print(name, {k: v for k, v in results[name].items() if k != "structure"}, flush=True)
            RESULTS.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
