# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `Gravity(tolerance=...)`: the bodies that are far away act in groups, with a tree of cells (#6). The time grows almost as the number of bodies, and the error is measured and kept below the tolerance.
- Benchmark of gravity: time, error, the collapse of a sphere and a cluster in equilibrium.
- Example: two galaxies that meet.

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

- The programs of the coursework. They are in the tag [`coursework`](https://github.com/Alisama20/verletnbody/tree/coursework).

[0.2.0]: https://github.com/Alisama20/verletnbody/releases/tag/v0.2.0
[0.1.0]: https://github.com/Alisama20/verletnbody/releases/tag/v0.1.0
