"""How many ions a density needs: the pressure of molten NaCl in boxes of 216, 512 and 1000.

The published density at 1082 K, 1.465 g / cm^3, is the one without pressure
(https://doi.org/10.1063/1.4745205). It takes some 35 minutes with 14 cores.
"""

import os
from concurrent.futures import ProcessPoolExecutor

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
)

GRAM = 6.02214076e23 * 1e-24  # g / cm^3, in atomic masses over angstrom^3
# Cubes along each side, cutoff (angstroms), step (fs), time (ps) and seeds.
CASES = [
    (5, 14, 4, 25, range(300, 308)),
    (4, 12.53, 4, 40, range(200, 208)),
    (4, 9.3, 4, 40, range(100, 108)),
    (3, 9.3, 4, 60, range(14)),
    (3, 9.3, 2, 40, range(50, 64)),
]


def pressure(case):
    """Mean pressure in bar, with the part beyond the cutoff."""
    cells, cutoff, step, time, seed = case
    pair = TosiFumi("NaCl", [1, -1]).masses.sum()
    solid = crystal("rock salt", cells, (4 * pair / (1.465 * GRAM)) ** (1 / 3))
    charges = 1 - 2 * solid.kinds
    ions = TosiFumi("NaCl", charges, cutoff, smooth=False)
    forces = [ions, Coulomb(charges, COULOMB, min(cutoff, 10.5))]
    x = solid.positions
    bath = Langevin(2500 * BOLTZMANN, friction=0.1)
    liquid = Simulation(x, 0 * x, ions.masses, forces, box=solid.box, bath=bath, seed=seed)
    liquid.run(2 * FEMTOSECOND, 4000, 4000)
    liquid.bath = Langevin(1082 * BOLTZMANN, friction=0.1)
    liquid.run(4 * FEMTOSECOND, 3000, 3000)
    run = liquid.run(step * FEMTOSECOND, round(1000 * time / step), 40 // step)
    return (run.pressure.mean() + ions.tail(len(x) / np.prod(solid.box))[1]) / BAR


def main():
    with ProcessPoolExecutor(max(1, os.cpu_count() - 2)) as pool:
        jobs = [[pool.submit(pressure, (*case[:4], seed)) for seed in case[4]] for case in CASES]
        for (cells, cutoff, step, _, seeds), job in zip(CASES, jobs, strict=True):
            values = np.array([one.result() for one in job])
            error = values.std(ddof=1) / len(seeds) ** 0.5
            print(
                f"{8 * cells**3:5d} ions, cutoff {cutoff:5.2f} A, step {step} fs: "
                f"{values.mean():5.0f} +- {error:.0f} bar",
                flush=True,
            )


if __name__ == "__main__":
    main()
