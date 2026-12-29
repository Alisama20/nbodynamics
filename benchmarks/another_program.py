"""Forces of water and of molten salts, against the ones of OpenMM.

Both programs get the same positions. It needs OpenMM, that is not a dependency:

    uv run --with openmm python benchmarks/another_program.py
"""

import numpy as np
import openmm

from nbodynamics import MOLECULES, liquid

EV = 96.48533212  # kJ / mol
CASES = {
    "SPC/E": ({"SPC/E": 216}, 0.997),
    "SPC/Fw": ({"SPC/Fw": 216}, 0.997),
    "NaNO3": ({"nitrate": 120, "sodium": 120}, 1.757),
    "solar salt": ({"nitrate": 120, "sodium": 77, "potassium": 43}, 1.739),
}


def same_system(contents, fluid):
    """Make the box in OpenMM, that uses nanometres and kJ / mol."""
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*np.diag(fluid.box / 10))
    pairs, bonds = openmm.NonbondedForce(), openmm.HarmonicBondForce()
    angles, torsions = openmm.HarmonicAngleForce(), openmm.CustomTorsionForce("a + b * cos(theta)")
    torsions.addPerTorsionParameter("a")
    torsions.addPerTorsionParameter("b")
    pairs.setNonbondedMethod(openmm.NonbondedForce.PME)
    pairs.setCutoffDistance(fluid.forces[0].cutoff / 10)
    pairs.setEwaldErrorTolerance(1e-5)
    first = 0
    for name, number in contents.items():
        kind = MOLECULES[name]
        for _ in range(number):
            for i, mass in enumerate(kind.masses):
                system.addParticle(mass)
                pairs.addParticle(kind.charges[i], kind.sigma[i] / 10, kind.epsilon[i] * EV)
                for j in range(i):
                    pairs.addException(first + i, first + j, 0, 1, 0)
            for i, j, stiffness, length in kind.bonds:
                bonds.addBond(first + i, first + j, length / 10, stiffness * EV * 100)
            for *atoms, stiffness, angle in kind.angles:
                angles.addAngle(*np.add(atoms, first).tolist(), angle, stiffness * EV)
            for *atoms, terms in kind.torsions:
                torsions.addTorsion(*np.add(atoms, first).tolist(), np.multiply(terms, EV))
            first += len(kind.masses)
    for force in (pairs, bonds, angles, torsions):
        system.addForce(force)
    return system


def main():
    print("typical force, and typical difference (eV / angstrom)")
    for name, (contents, density) in CASES.items():
        fluid = liquid(contents, density, cutoff=10.0, seed=0)
        # Move the atoms a bit, so that the springs also pull.
        push = 0 if len(fluid.rigid) else 0.03
        positions = np.random.default_rng(0).normal(fluid.positions, push)
        mine = sum(f.evaluate(positions, fluid.masses, fluid.box).forces for f in fluid.forces)
        context = openmm.Context(
            same_system(contents, fluid),
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatform("Reference"),
        )
        context.setPositions(positions / 10)
        other = context.getState(getForces=True).getForces(asNumpy=True)._value / EV / 10
        size, wrong = np.sqrt(np.mean(other**2)), np.sqrt(np.mean((mine - other) ** 2))
        print(f"{name:10s} {size:.3f}  {wrong:.1e}  ({1e6 * wrong / size:.0f} in a million)")
        assert wrong < 2e-4 * size


if __name__ == "__main__":
    main()
