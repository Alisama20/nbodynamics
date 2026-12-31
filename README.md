# nbodynamics

[![CI](https://github.com/Alisama20/nbodynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/nbodynamics/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/nbodynamics)](https://pypi.org/project/nbodynamics/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<img align="right" width="260" alt="A crystal of 451 atoms melts and evaporates as its temperature rises" src="docs/images/melting.gif">

A small Python library that moves many particles, from molecules to galaxies:

```math
m_i\,\ddot{\mathbf r}_i = -\nabla_i V(\mathbf r_1, \dots, \mathbf r_N)
```

- **Forces:** gravity, Lennard-Jones, electric charges, springs, angles, torsions, any function of the distance, and forces from outside. They can be added, and each kind of atom can have its own.
- **Symplectic integrators** of order 2, 4, 6 and 8. The error of the energy stays bounded in long simulations.
- **Molecular dynamics:** periodic boxes, crystals, a heat bath, constant volume or constant pressure, radial distribution, diffusion and conductivity.
- **Molecules:** boxes of water or solar salt in one line, or of your own molecules, rigid or with bonds that move.
- **Boiling:** the vapour pressure, the densities of the liquid and the vapour, and the heat of vaporization, with Monte Carlo. Methane, ethane and ethylene are ready to use.
- **Molten salts:** 16 alkali halides, ready to use, with the potential of Tosi and Fumi.
- **Gravity of many bodies:** 30,000 bodies take 0.6 s and not 9 s, with the error that you ask for.
- **Orbits:** the Solar System from the ephemeris of the Jet Propulsion Laboratory, orbital elements, the advance of the perihelion in general relativity, and bodies that collide and join.

It only needs NumPy and SciPy. The tests and the [benchmarks](#comparison-with-published-values) compare it with closed forms, with measurements, with the ephemeris of the planets and with the reference data of the NIST.

<br clear="right">

## Installation

```bash
pip install nbodynamics
```

Until version 0.2 its name was `verletnbody`.

## Quick start

The Solar System for 20 years, with steps of two days:

```python
import numpy as np
from nbodynamics import GRAVITY, Gravity, Simulation, solar_system

system = solar_system()  # the Sun and eight planets on 1 January 2000
simulation = Simulation(
    system.positions, system.velocities, system.masses, Gravity(GRAVITY), order=8
)
run = simulation.run(step=2.0, steps=3650, every=10)

run.positions[:, 3]  # the path of the Earth, in astronomical units
np.ptp(run.energy) / abs(run.energy[0])  # 1e-13, the change of the energy
```

A liquid of 256 atoms in a periodic box, in contact with a heat bath:

```python
from nbodynamics import Langevin, LennardJones, crystal, radial_distribution

start = crystal("fcc", cells=4, spacing=1.7)
bath = Langevin(0.85, friction=1.0)
x = start.positions
liquid = Simulation(x, 0 * x, 1.0, LennardJones(), box=start.box, bath=bath, seed=1)
liquid.run(step=0.005, steps=2000)
run = liquid.run(step=0.005, steps=4000, every=20)

run.temperature.mean()  # 0.85
run.pressure.mean()  # 1.7
distance, density = radial_distribution(run.positions, liquid.box)
```

Molten common salt at 1200 K, in electronvolts and ångströms. Ions need two forces: the one between their charges, and the repulsion when they touch.

```python
from nbodynamics import BOLTZMANN, COULOMB, FEMTOSECOND, Coulomb, TosiFumi

solid = crystal("rock salt", cells=3, spacing=6.4)
charges = np.where(solid.kinds == 0, 1, -1)
ions = TosiFumi("NaCl", charges, cutoff=9.0)
forces = [ions, Coulomb(charges, COULOMB, cutoff=9.0)]
bath = Langevin(1200 * BOLTZMANN, friction=0.1)
x = solid.positions
salt = Simulation(x, 0 * x, ions.masses, forces, box=solid.box, bath=bath, seed=1)
run = salt.run(step=4 * FEMTOSECOND, steps=2000, every=10)
```

`Coulomb` works in a periodic box, where it adds all the images, and also in empty space. Its only parameter is the tolerance: with the default, the error of the forces is 1 part in 10,000.

`liquid` makes a box with molecules and their forces. Here, water at 298 K:

```python
from nbodynamics import liquid

water = liquid({"SPC/E": 216}, density=0.997, seed=1)  # g/cm³
bath = Langevin(298 * BOLTZMANN, friction=0.05)
x = water.positions
box = Simulation(
    x, 0 * x, water.masses, water.forces, box=water.box, rigid=water.rigid, bath=bath, seed=1
)
run = box.run(step=2 * FEMTOSECOND, steps=1000, every=10)
```

`{"nitrate": 100, "sodium": 64, "potassium": 36}` is solar salt, the liquid that stores the heat of solar plants. A `Molecule` with your own atoms, charges and springs also works. `rigid` has the distances that do not change.

With a pressure, the box finds its own density:

```python
from nbodynamics import BAR, GRAM

box.pressure = 1 * BAR
run = box.run(step=2 * FEMTOSECOND, steps=10_000, every=50)

run.density[50:].mean() / GRAM  # 1.0, in g/cm³
```

`boiling` says when a liquid boils. Methane at its boiling point, where the measured pressure is 1.0 bar, takes one or two minutes:

```python
from nbodynamics import boiling

methane = boiling("methane", 111.7 * BOLTZMANN, seed=1)

methane.pressure / BAR  # 1.1
methane.liquid, methane.vapour  # 0.42 and 0.0020, in g/cm³
methane.error.liquid  # 0.0005
```

It also takes a `Molecule` of your own, if it is rigid and has no charges.

For many bodies, give `Gravity` a tolerance too. The ones that are far away then act in groups, and the error of the forces is the one that you ask for:

```python
rng = np.random.default_rng(1)
x = rng.standard_normal((10_000, 3))
stars = Simulation(x, 0 * x, 1e-4, Gravity(softening=0.05, tolerance=1e-2))
run = stars.run(step=0.02, steps=10)
```

The force can be any function of the distance. It returns the energy and the force of each pair, which is positive if they repel each other. Here, a molecule of two atoms joined by a spring:

```python
from nbodynamics import Pair

spring = Pair(lambda r: (50 * (r - 1) ** 2, -100 * (r - 1)))
molecule = Simulation([[0.0, 0.0], [1.2, 0.0]], np.zeros((2, 2)), 1.0, spring)
run = molecule.run(step=0.01, steps=100)
```

With `kinds`, the function also gets the kind of both particles, for a mixture. `External` is a force that depends only on the position, such as a trap or gravity at the surface of the Earth.

## Examples

**The orbit of Mercury** ([`mercury.py`](examples/mercury.py)). It turns because the other planets pull it, but Newton is 43 seconds of arc short after a century. With general relativity, the simulation gives 565.7 and the ephemeris 565.9.

<img width="520" alt="Turn of the orbit of Mercury from 2000 to 2100: the simulation with relativity follows the points of the ephemeris, and the one of Newton falls behind" src="docs/images/mercury.png">

**A bar of water that becomes a drop** ([`drop.py`](examples/drop.py)), because of the surface tension. They are 300 molecules at 340 K, and it takes 30 ps.

<img width="432" alt="A bar of molecules of water in empty space becomes shorter and rounder, until it is a drop" src="docs/images/drop.gif">

**A crystal of salt that melts** ([`salt_crystal.py`](examples/salt_crystal.py)) in empty space. The energy jumps when the cube breaks, and then some ions leave in chains. It is heated by 1200 K in 0.14 ns, so it melts above the real melting point.

<img width="608" alt="A cube of 216 ions of sodium and chlorine keeps its shape until some 1150 K, and then melts, while the energy of each pair of ions jumps" src="docs/images/salt_crystal.gif">

**Molten salt** ([`molten_salt.py`](examples/molten_salt.py)) at 1550 K. Each ion has the ones of the other sign around it, and then the ones of its own sign.

<img width="720" alt="Density of sodium and chlorine around an ion of chlorine, with the published peaks, and the mean square displacement of both ions" src="docs/images/molten_salt.png">

**A liquid** ([`liquid.py`](examples/liquid.py)), near its triple point. The energy, the pressure and the diffusion agree with the ones of the NIST:

| | nbodynamics | NIST |
|---|---|---|
| Energy per atom ($`\varepsilon`$) | -5.794 | -5.795 |
| Pressure ($`\varepsilon/\sigma^3`$) | 0.57 ± 0.03 | 0.55 |
| Diffusion ($`\sigma\sqrt{\varepsilon/m}`$) | 0.049 | 0.048 |

<img width="720" alt="Radial distribution of the liquid, with peaks at each layer of neighbours, and its mean square displacement, which grows as a straight line" src="docs/images/liquid.png">

**Three bodies in a figure of eight** ([`figure_of_eight.py`](examples/figure_of_eight.py)), and the error of each integrator on that orbit:

<img width="330" alt="Three bodies that follow each other along a figure of eight" src="docs/images/figure_of_eight.gif"> <img width="400" alt="Error of the energy with the number of forces computed, for the orders 2, 4, 6 and 8" src="docs/images/orders.png">

**Two galaxies that meet** ([`galaxies.py`](examples/galaxies.py)). The tide makes a bridge between them and two long tails, as in the [Antennae](https://en.wikipedia.org/wiki/Antennae_Galaxies), and they start to join. They are 10,400 bodies, with the halos of dark matter, which are not drawn.

<img width="368" alt="Two discs of stars pass close to each other, pull out long tails and fall back on each other" src="docs/images/galaxies.gif">

**The growth of planets** ([`planets.py`](examples/planets.py)). A thousand bodies around the Sun attract each other, collide and join until six planets and some small bodies are left:

<img width="820" alt="A disc of a thousand bodies at 0, 10, 100 and 2000 years" src="docs/images/planets.png">

**A crystal that melts** ([`melting.py`](examples/melting.py)) is the animation at the top.

## Comparison with published values

The scripts are in [`benchmarks`](benchmarks). The potential of the salts comes from crystals at room temperature, so nothing was adjusted to the liquids.

| | nbodynamics | Published | |
|---|---|---|---|
| Constant of Madelung of the rock salt | 1.7475645946 | 1.7475645946 | exact |
| The same for a crystal of electrons (bcc) | -0.8959292557 | -0.8959292557 | exact |
| Electric energy of 300 molecules of water, $`E/k_B`$ (10⁵ K) | -20.6179 | -20.6182 | simulation [1] |
| Diffusion of water, SPC/E at 298 K (10⁻⁵ cm²/s) | 2.81 ± 0.03 | 2.85 | simulation [7] |
| Dielectric constant of the same water | 74 ± 4 | 71.5 | simulation [8] |
| Side of the cube of 16 crystals | 0.4 to 1.7 % shorter | | measured [2] |
| Density of water, SPC/E at 298 K and 1 bar (g/cm³) | 0.9994 ± 0.0006 | 0.9985 ± 0.0005 | OpenMM, my run |
| Density of molten NaCl at 1082 K and 1 bar (g/cm³) | 1.464 ± 0.001 | 1.465 | simulation [3] |
| First peak of Na-Cl at 1550 K: distance (Å) and height | 2.55 and 3.45 | 2.6 and 3.5 | simulation [4] |
| Diffusion of Na and Cl at 1550 K (10⁻⁵ cm²/s) | 16.2 ± 0.2 and 14.8 ± 0.2 | 16 and 14 | simulation [4] |
| Density of molten NaNO₃ at 673 K (g/cm³) | 1.757 ± 0.003 | 1.759 ± 0.003 | OpenMM, my run |
| Density of solar salt at 673 K and 1 bar (g/cm³) | 1.739 ± 0.002 | 1.739 ± 0.002 | OpenMM, my run |
| The same | 1.739 ± 0.002 | 1.836 | measured [9] |
| Diffusion of the nitrate and the sodium in the same NaNO₃ (10⁻⁵ cm²/s) | 0.62 ± 0.02 and 0.94 ± 0.03 | 0.60 ± 0.02 and 0.91 ± 0.03 | OpenMM, my run |
| Forces in water and in molten nitrates | | different by less than 1 in 10,000 | [OpenMM](benchmarks/another_program.py) |
| Vapour pressure of ethane at 240 K, with the same potential (bar) | 12.01 ± 0.04 | 12.00 | simulation [10] |
| Density of that liquid (g/cm³) | 0.462 ± 0.001 | 0.463 | simulation [10] |
| Critical temperature of methane, ethylene and ethane (K) | 192.0 ± 0.6, 283 ± 1 and 302 ± 1 | 190.6, 282.4 and 305.3 | measured [11, 12, 13] |

Density and conductivity of four molten chlorides, against measurements [5]:

<img width="640" alt="Bars with the simulated and the measured density and conductivity of LiCl, NaCl, KCl and RbCl" src="docs/images/chlorides.png">

The black lines are two standard errors. The conductivity of the four salts agrees with the measurements within them. The density is 5 to 9 % too low. That comes from the potential: another group found the same densities with it, within 1 % [6].

Three gases that boil, against measurements [11, 12, 13]:

<img width="840" alt="Densities of the liquid and the vapour of methane, ethylene and ethane at each temperature, and their vapour pressure: the densities are on the measured curves, and the pressure of ethylene and ethane is above them" src="docs/images/boiling.png">

The points are the simulation, and the lines the measured values. On the left, each gas has the density of its vapour and the one of its liquid, which meet at the critical point. The densities agree. The vapour pressure of methane is up to 10 % too high, and the ones of ethylene and ethane from 10 to 70 %. That comes from the potential: with the same one, the NIST has the same pressures of ethane [10].

In molten nitrates the density is 4 to 7 % too low, and the conductivity 2 to 3 times lower than the measured one. That is also the potential, because OpenMM gives the same with it. So use it for the structure and not for the conductivity. [More about it](docs/method.md#molecules).

1. NIST, [*SPC/E water reference calculations*](https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-10a-cutoff).
2. [*Lattice constant*](https://en.wikipedia.org/wiki/Lattice_constant), with the measurements of each crystal.
3. J. L. Aragones, E. Sanz, C. Valeriani and C. Vega, *Calculation of the melting point of alkali halides by means of computer simulations*, [J. Chem. Phys. **137**, 104507 (2012)](https://doi.org/10.1063/1.4745205).
4. F. Troni, D. Grassano, J. Narayan, B. Roux and S. Bonella, *Mass-zero constrained molecular dynamics for electrostatic interactions*, [J. Chem. Phys. **163** (2025)](https://doi.org/10.1063/5.0283356).
5. G. J. Janz et al., *Molten salts: volume 1*, [NSRDS-NBS 15 (1968)](https://doi.org/10.6028/NBS.NSRDS.15).
6. H. Wang et al., *Comparison of fixed charge and polarizable models for predicting the structural, thermodynamic, and transport properties of molten alkali chlorides*, [J. Chem. Phys. **153**, 214502 (2020)](https://doi.org/10.1063/5.0023225), figure 2.
7. Z. A. Piskulich and W. H. Thompson, *Examining the role of different molecular interactions on activation energies and activation volumes in liquid water*, [J. Chem. Theory Comput. **17**, 2659 (2021)](https://doi.org/10.1021/acs.jctc.0c01217).
8. O. Gereben and L. Pusztai, *On the accurate calculation of the dielectric constant from molecular dynamics simulations: the case of SPC/E and SWM4-DP water*, [Chem. Phys. Lett. **507**, 80 (2011)](https://doi.org/10.1016/j.cplett.2011.02.064).
9. A. B. Zavoico, *Solar power tower design basis document*, [SAND2001-2100 (2001)](https://doi.org/10.2172/786629).
10. NIST, [*United-atom ethane saturation properties*](https://mmlapps.nist.gov/srs/ETHANE/ethane_sat.htm).
11. U. Setzmann and W. Wagner, *A new equation of state and tables of thermodynamic properties for methane*, [J. Phys. Chem. Ref. Data **20**, 1061 (1991)](https://doi.org/10.1063/1.555898).
12. J. Smukala, R. Span and W. Wagner, *New equation of state for ethylene*, [J. Phys. Chem. Ref. Data **29**, 1053 (2000)](https://doi.org/10.1063/1.1329318).
13. D. Bücker and W. Wagner, *A reference equation of state for the thermodynamic properties of ethane*, [J. Phys. Chem. Ref. Data **35**, 205 (2006)](https://doi.org/10.1063/1.1859286).

## Choosing the step

- With order 2, use a step below 1/50 of the fastest period. For Lennard-Jones, 0.005 in units of $`\sigma\sqrt{m/\varepsilon}`$ is usual. For a molten salt, 4 fs. For molecules, 2 fs with fixed distances and 1 fs or less with springs.
- For orbits without close encounters, order 8 is the fastest if the error has to be below 1e-5.
- If the energy of a simulation without a heat bath drifts, the step is too long.

## Limits

- The step is fixed. Two bodies that pass very close to each other need a shorter one, or a softened gravity.
- It is all in NumPy, without a compiler. A step of a liquid with 864 atoms takes 2 ms, one of 216 molecules of water 16 ms, one of a salt with 4000 ions 70 ms, and one of 30,000 stars 0.6 s. Compiled programs are much faster for large systems, such as LAMMPS or OpenMM for molecules, and [pytreegrav](https://github.com/mikegrudic/pytreegrav) for gravity.
- At constant pressure the box changes its size, not its shape. That is right for a liquid.
- `boiling` is for rigid molecules without charges, so not for water yet, and below some 0.95 times the critical temperature.
- Each molecule needs its own parameters. Water and solar salt have them. The ions of solar salt are for the molten salt, and not for solutions in water, and they move too slowly.
- The ions of `TosiFumi` do not deform, as real ones do.
- The relativistic term gives the right turn of an orbit, but not the small change of its period.

[How it works](docs/method.md) explains the integrators, the forces and the measurements.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). The original coursework is in the tag [`coursework`](https://github.com/Alisama20/nbodynamics/tree/coursework).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Physics* — Bachelor's Degree in Physics, University of Granada, Spain.

## License

[MIT](LICENSE)
