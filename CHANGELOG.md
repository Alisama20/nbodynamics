# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.5.0] - 2026-12-31

### Added

- `boiling`: the pressure at which a liquid boils, the densities of the liquid and the vapour, and the heat of vaporization, with their errors (#19). It is hybrid Monte Carlo with molecules that enter and leave. It is for rigid molecules without charges.
- `MOLECULES` has methane, ethane and ethylene, with the potential TraPPE (#19).
- `Simulation(pressure=...)`: the box changes its volume to keep a pressure, with the heat bath (#18). It counts the molecules, that keep their shape.
- `Trajectory.volume`, `Trajectory.density` and `Trajectory.boxes`, with the box of each frame, and `GRAM`, one g/cm³ (#18). `radial_distribution` also takes one box per frame.
- `LennardJones` and `TosiFumi` have `tail=True`: the energy and the pressure of the box count the pairs beyond the cutoff (#18). `liquid` uses it.
- Benchmarks: where Lennard-Jones, methane, ethane and ethylene boil, and the density of water, solar salt and molten NaCl at 1 bar.

### Changed

- The temperature and the pressure of a trajectory come from the velocities in the middle of the steps (#14). Before, the bonds of water with springs looked 30 K colder than the bath with a step of 1 fs.
- The energy and the pressure of a box made with `liquid` have the tail inside. If you added `LennardJones.tail` by hand, do not do it any more.

## [0.4.0] - 2026-12-29

### Added

- `Gravity(tolerance=...)`: the bodies that are far away act in groups, with a tree of cells (#6). The time grows almost as the number of bodies, and the error is measured and kept below the tolerance.
- `Bonds`, `Angles` and `Torsions`: springs that keep the shape of a molecule (#12).
- `Simulation(rigid=...)`: distances that do not change, with the algorithm RATTLE (#12). They work with all the integrators and with the heat bath, and the temperature and the pressure count them.
- `LennardJones`, `Pair` and `Coulomb` can leave out some pairs of particles, with `exclude` (#12).
- `liquid`: a box with molecules at some density, with their forces. `MOLECULES` has water (SPC/E, TIP3P and SPC/Fw) and the ions of solar salt, and `Molecule` is for any other (#13).
- `Simulation.relax`: moves the particles downhill before a simulation.
- Benchmarks: gravity (time, error, the collapse of a sphere and a cluster in equilibrium), water (diffusion, dielectric constant and structure), molten nitrates (density and motion of the ions), and the forces of OpenMM, that the CI also checks.
- Examples: two galaxies that meet, and a bar of water that becomes a drop.

### Changed

- **The library is now `nbodynamics` (#16).** Until 0.2 it was `verletnbody`. Only the name changes: `import nbodynamics` instead of `import verletnbody`.
- The pairs with a cutoff are added in blocks that fit in the cache. The step is some 1.5 times faster, and 3 times if many simulations run at the same time.
- In a small box, the list of neighbours uses the margin that fits, and is not made again at each step.

## [0.2.0] - 2026-12-28

### Added

- `Coulomb`: the force between charges (#7). In a periodic box it adds all the images with a mesh, and the error of the forces is the tolerance that the user asks for.
- Mixtures (#8). `LennardJones` takes a depth and a size for each particle, the function of `Pair` can use the kinds of both particles, and `radial_distribution` measures the density of one kind around another.
- `TosiFumi`: the potential of 16 alkali halides, with their masses (#9).
- `crystal`: the positions of eight crystals, from fcc to rock salt and fluorite.
- `COULOMB`, `BOLTZMANN`, `FEMTOSECOND` and `BAR`, for electronvolts, ångströms and atomic masses.
- `Trajectory.relative`: the positions from the centre of mass, to measure the diffusion.
- Benchmarks against published values: constants of Madelung, water of the NIST, 16 crystals and four molten salts.
- Examples: a crystal of salt that melts, and molten salt.

### Changed

- Several forces with a cutoff share the list of neighbours and the distances.

## [0.1.0] - 2026-12-23

### Added

- A package with both simulations of the coursework (#4): `Simulation`, with the forces `Gravity`, `LennardJones`, `Pair` and `External`.
- Symplectic integrators of order 4, 6 and 8, apart from velocity Verlet.
- Periodic boxes in any number of dimensions, with a list of neighbours.
- `Langevin`: a heat bath.
- `Trajectory`: the frames of a simulation, with the energy, the momentum, the temperature and the pressure.
- `radial_distribution` and `mean_square_displacement`.
- `orbit_of` and `state_of`: from positions and velocities to the elements of an orbit, and back.
- The advance of the perihelion in general relativity, with the option `light` of `Gravity`.
- Examples: the orbit of Mercury, a liquid, a crystal that melts, three bodies in a figure of eight, and the growth of planets.

### Fixed

- The planets start on their real orbits (#1). The periods had errors of up to 5 %.
- The growth of planets uses a step that is stable for the inner orbits, the right density, and the gravity between the bodies (#2).
- The force of Lennard-Jones is zero at the cutoff (#3), so the energy does not drift.

### Changed

- The license is MIT. It was GPL-2.0.
- NumPy and SciPy are the only dependencies. Numba is not needed.

### Removed

- The programs of the coursework. They are in the tag [`coursework`](https://github.com/Alisama20/nbodynamics/tree/coursework).

[0.4.0]: https://github.com/Alisama20/nbodynamics/releases/tag/v0.4.0
[0.2.0]: https://github.com/Alisama20/nbodynamics/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/nbodynamics/releases/tag/v0.1.0
