# Method

## Integrators

The basic step is the one of velocity Verlet. With $`\mathbf a = \mathbf F/m`$,

```math
\mathbf v \mathrel{+}= \tfrac{h}{2}\,\mathbf a(\mathbf r), \qquad
\mathbf r \mathrel{+}= h\,\mathbf v, \qquad
\mathbf v \mathrel{+}= \tfrac{h}{2}\,\mathbf a(\mathbf r).
```

Each line is the exact motion of a simpler system: one with only the potential energy, or one with only the kinetic energy. The step is then *symplectic*. It follows exactly the motion of a system whose energy differs from the real one by $`O(h^2)`$, so the error of the energy goes up and down but does not grow. A step back also undoes a step forward.

It is stable for an oscillation of angular frequency $`\omega`$ only if $`\omega h < 2`$.

The integrators of higher order are symmetric sequences of the same step with lengths $`w_1h, w_2h, \dots`$, where $`\sum w_i = 1`$. The fractions make the errors of lower order cancel. Some are negative.

| Order | Forces per step | Fractions |
|---|---|---|
| 2 | 1 | velocity Verlet |
| 4 | 5 | Suzuki [1] |
| 6 | 9 | Kahan and Li [2] |
| 8 | 17 | Kahan and Li [2] |

## Forces between pairs

For a potential $`V(r)`$, the force on the particle $`i`$ is $`-V'(r)\,\mathbf r_{ij}/r`$. In a periodic box, $`\mathbf r_{ij}`$ goes to the closest image of the other particle, so the cutoff cannot be longer than half of the box.

With a cutoff, a list has the pairs that are closer than the cutoff plus a margin of 10 %. The list comes from a k-d tree, in a time proportional to $`N\log N`$. It is valid until a particle has moved half of the margin, some 8 steps in a liquid.

**Lennard-Jones.** With a cutoff $`r_c`$, by default the potential is

```math
V(r) = U(r) - U(r_c) - (r - r_c)\,U'(r_c), \qquad
U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right],
```

whose value and force are zero at $`r_c`$. With `smooth=False` the last term is not there. With `tail=True` as well, the box has the mean effect of the pairs beyond the cutoff on the energy and the pressure, for a uniform fluid:

```math
\frac{\Delta E}{N} = 2\pi\rho\int_{r_c}^\infty U\,r^2dr + \frac{2\pi}{3}\rho\,r_c^3\,U(r_c), \qquad
\Delta p = -\frac{2\pi}{3}\rho^2\int_{r_c}^\infty U'\,r^3dr.
```

For two different atoms, $`\varepsilon`$ is the geometric mean and $`\sigma`$ the mean of the ones of each atom, the rule of Lorentz and Berthelot. Several forces with a cutoff use the same list and the same distances. The pairs are added some 8000 at a time, so that they stay in the cache of the processor.

**Gravity.** The main effect of general relativity on an orbit is that it turns. The energy

```math
V = -\frac{G m_1 m_2}{r}\left[1 + \frac{3G(m_1 + m_2)}{c^2\,r}\right]
```

gives the right angle in each period [3],

```math
\Delta\varpi = \frac{6\pi G(m_1 + m_2)}{c^2\,a(1 - e^2)}.
```

It is not the whole effect. The period has a relative error of the order of $`GM/(c^2a)`$, some 2e-7 for Mercury.

## Gravity of many bodies

With `tolerance`, the bodies that are far away act in groups (Dehnen [11, 12]). The bodies are divided in two halves along the longest side, and then again, until the groups have 10 bodies or less. Two groups are far away if

```math
\frac{R_A}{\theta_A} + \frac{R_B}{\theta_B} \lt |\mathbf{r}_A - \mathbf{r}_B|,
```

with $`R`$ the radius of a group around its centre of mass. The gravity between them is then a Taylor series of order 4 to 6 on both sides. The bodies of near groups are added one by one. Both sides use the same numbers, so the total momentum does not change. The time grows almost as the number of bodies.

**Parameters.** The opening $`\theta`$ is larger for the light groups, as in [11]. The user gives only the tolerance. The program adds the exact force on 200 bodies, compares, and changes $`\theta`$ until the error is between 1/4 and 3/4 of the tolerance. It repeats this every 200 times. The error is the root mean square over the one of the force, per unit of mass. The bodies far outside, where the force is small, have a larger error than the others in proportion.

<img width="430" alt="Time of the forces against the number of bodies: with all the pairs it grows as the square, and with a tolerance almost as a straight line" src="images/tree.png">

| Bodies | All the pairs | Tolerance 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|
| 3,000 | 0.07 s | 0.09 s | 0.11 s | 0.16 s |
| 30,000 | 8.9 s | 0.56 s | 1.5 s | 3.2 s |
| 300,000 | 15 minutes (extrapolated) | 3.8 s | 8.4 s | 27 s |

These are for a cluster with a dense centre. A disc is some 4 times faster.

**Two exact solutions**, with 20,000 bodies ([`gravity.py`](../benchmarks/gravity.py)). A cold and uniform sphere falls on itself in a time $`\pi\sqrt{R^3/8GM}`$, and its radius follows a cycloid. A sphere of Plummer in equilibrium stays as it is: after 20 units of time, the radius with half of the mass changes by 1 %.

| Time, over the one of the collapse | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| Radius | 0.975 | 0.898 | 0.759 | 0.530 | 0.357 |
| Exact | 0.975 | 0.898 | 0.758 | 0.528 | 0.351 |

## Charges

The energy of two charges, $`k\,q_iq_j/r`$, falls so slowly that the sum over the images of a periodic box depends on the order of the terms. Ewald [7] put around each charge a cloud with the shape of a Gaussian and the opposite sign, and then took the clouds out. The energy is

```math
\begin{aligned}
E ={}& k \sum_{i \lt j} q_i q_j \frac{\mathrm{erfc}(\alpha r_{ij})}{r_{ij}}
+ \frac{k}{2 \pi V} \sum_{\mathbf{m} \ne 0} \frac{\exp(-\pi^2 m^2 / \alpha^2)}{m^2} \left| \sum_j q_j \exp(2 \pi i \, \mathbf{m} \cdot \mathbf{r}_j) \right|^2 \\
&- \frac{k \alpha}{\sqrt{\pi}} \sum_i q_i^2 - \frac{\pi k}{2 V \alpha^2} \left( \sum_i q_i \right)^2 .
\end{aligned}
```

- **First sum:** the charges with their clouds. It is short, so it has a cutoff $`r_c`$ and uses the list of neighbours.
- **Second sum:** the clouds, which are smooth. The waves $`\mathbf{m}`$ are the ones of the box. The charges go to the points of a mesh with splines, and a Fourier transform does the sum (Essmann et al. [8]). The time grows as $`N \log N`$.
- **The rest:** each charge does not act on its own cloud, and a uniform background cancels the total charge, if there is one.

It is the energy of a crystal inside a conductor. The virial of the second sum has the factor $`1 - 2\pi^2m^2/\alpha^2`$ for each wave, because the clouds do not grow with the box.

**Parameters.** The user gives only the tolerance $`\delta`$. I measured both errors in a hot salt, over the mean force of an ion: the one of the near pairs is $`e^{-\alpha^2r_c^2}`$, and the one of a mesh with step $`h`$ and $`p`$ points for each charge is some $`0.05\,(\alpha h)^p`$. So $`\alpha = \sqrt{-\ln\delta}/r_c`$, and $`h`$ comes from the second one, with $`p`$ from 6 to 12. The error is then the one that was asked for:

<img width="430" alt="Error of the forces against the tolerance, from 1e-2 to 1e-8: the points are on the line where both are equal" src="images/tolerance.png">

**Water of the NIST.** The [reference energies](https://www.nist.gov/mml/csd/chemical-informatics-group/spce-water-reference-calculations-10a-cutoff) are for four boxes. The first three agree to 1 part in 100,000. The fourth one is 2.5 % lower than here. Its box is larger, but the sum of the near pairs still stops at 10 Å, where $`\mathrm{erfc}(\alpha r)`$ is 0.008 and not yet small. With the part that is missing, the NIST also gets the energy of `nbodynamics`. [`charges.py`](../benchmarks/charges.py) has all the numbers.

## Molten salts

`TosiFumi` has the potential of Fumi and Tosi [9] for the alkali halides, without the charges:

```math
V(r) = b\left(1 + \frac{z_i}{n_i} + \frac{z_j}{n_j}\right)e^{(\sigma_i + \sigma_j - r)/\rho} - \frac{C_{ij}}{r^6} - \frac{D_{ij}}{r^8}.
```

The first term is the repulsion between two ions that touch, with their charge $`z`$, the number $`n`$ of electrons of their outer shell and their radius $`\sigma`$. The other two are the attraction of van der Waals. The parameters come from the crystals at room temperature.

The conductivity comes from the motion of the total dipole $`\mathbf{M} = \sum_i q_i \mathbf{r}_i`$, as the diffusion comes from the one of each ion:

```math
\langle |\mathbf{M}(t) - \mathbf{M}(0)|^2 \rangle \to 6 V k_B T \, \sigma t .
```

**Size of the box.** Molten NaCl at 1082 K and 1.465 g/cm³ should have no pressure [10]. I get:

| Ions | Cutoff (Å) | Pressure (bar) |
|---|---|---|
| 216 | 9.3 | -331 ± 31 |
| 512 | 9.3 | 34 ± 32 |
| 512 | 12.5 | 66 ± 24 |
| 1000 | 14.0 | 11 ± 22 |

A density needs some 500 ions: with 216 it is 1.4 % too high ([`box_size.py`](../benchmarks/box_size.py)). The cutoff matters little if `tail` adds the rest, and a step of 2 fs gives the same as one of 4 fs.

**Units.** With electronvolts, ångströms and atomic masses, the unit of time is $`\text{Å}\sqrt{\text{u}/\text{eV}} = 10.18`$ fs. The constants `COULOMB`, `BOLTZMANN`, `FEMTOSECOND` and `BAR` are for these units.

## Molecules

**Springs.** `Bonds` and `Angles` have the energies $`\tfrac{k}{2}(r - r_0)^2`$ and $`\tfrac{k}{2}(\theta - \theta_0)^2`$, and `Torsions` has $`\sum_n c_n \cos^n\varphi`$. The atoms of the same molecule usually do not act on each other with the other forces. `exclude` has the pairs to leave out. The mesh of the charges cannot leave them out, so the part of the clouds is subtracted, $`k\,q_iq_j\,\mathrm{erf}(\alpha r)/r`$ for each pair.

**Fixed distances.** The bond of oxygen and hydrogen vibrates with a period of some 10 fs, so it needs a step of 0.5 or 1 fs. Most models of water keep its distances fixed, and the step can be 2 fs. The algorithm is RATTLE [13], which is velocity Verlet with one more force for each fixed distance, along the line between both atoms:

```math
\mathbf{r}_i(h) = \tilde{\mathbf{r}}_i + \frac{1}{m_i} \sum_j \lambda_{ij} \, \mathbf{r}_{ij}(0), \qquad |\mathbf{r}_i(h) - \mathbf{r}_j(h)| = d_{ij},
```

with $`\tilde{\mathbf{r}}`$ the positions without it. The unknowns $`\lambda`$ of each molecule come from Newton's method, until the relative error of the distances is below 1e-12. It takes some 3 iterations, for all the molecules at the same time. At the end of the step, the velocities lose the part that changes the distances. The step is still symplectic and can go back, so the orders 4, 6 and 8 also work. The heat bath acts in the middle of the step, on velocities that keep the distances [14].

Each fixed distance takes out one degree of freedom from the temperature. The forces that keep them are part of the pressure. At each saved frame they come from the condition that the distance keeps its value, with the velocities in the middle of the step before and of the next one. Then a molecule that only turns makes no pressure. Four atoms in a plane cannot have all their distances fixed, because then the equations do not have one solution. That is why the nitrate ion moves on springs.

**Water at 298 K** and 0.997 g/cm³, with 216 molecules, 14 runs of 200 ps ([`water.py`](../benchmarks/water.py)). SPC/E [15] is rigid, and SPC/Fw [16] has springs:

| | SPC/E | Published | SPC/Fw | Published | Measured |
|---|---|---|---|---|---|
| Diffusion (10⁻⁵ cm²/s) | 2.81 ± 0.03 | 2.85 [19] | 2.37 ± 0.03 | 2.72 [19] | 2.30 [19] |
| The same, with the temperature of [19] | | | 2.78 ± 0.02 | 2.72 [19] | |
| Dielectric constant | 74 ± 4 | 71.5 [20] | 78 ± 4 | | 78.4 |
| First peak between two oxygens: height, and distance (Å) | 3.0 at 2.73 | | 3.2 at 2.73 | | 2.57 at 2.80 [23] |

The diffusion is slower in a small periodic box. It has the correction of Yeh and Hummer [18], and the published one too.

**The temperature of a spring.** Why is the diffusion of SPC/Fw 13 % below the published one? The velocities at the end of a step are not exact. In a spring of frequency $`\omega`$ they have only a part $`1 - h^2\omega^2/4`$ of the kinetic energy [22]. With a step of 1 fs, a bond with a period of 10 fs shows a temperature 10 % too low, and all the water shows 290 K when it is at 298 K. The positions are right, and also the bath of this library, because it does not look at the temperature. But the thermostat of [19] pushes until these velocities show 298 K, with the same step. Then the water is really at 307 K.

How much faster is it there? Three answers, against the published 2.72:

- This library at 307 K: 2.78 ± 0.02.
- OpenMM at 307 K, in 9 ns: 2.85 ± 0.03. At 298 K it gives 2.37 ± 0.06, as this library.
- My value at 298 K, with the activation energy that [19] publishes (3.80 kcal/mol): 2.78 ± 0.04.

So this explains the difference, and what remains is some 2 to 5 % in the other direction.

Since version 0.5, `Trajectory.temperature` and `Trajectory.pressure` do not have this error, because they use the velocities in the middle of the steps. `Trajectory.velocities` are still the ones at the end.

**The same forces as another program.** With the same positions, the forces on the atoms of water and of molten nitrates are the ones of [OpenMM](https://openmm.org), with a difference below 1 in 10,000 ([`another_program.py`](../benchmarks/another_program.py)). The CI checks it.

**Molten nitrates.** The potential of Anagnostopoulos et al. [21, 24] for solar salt has charges, Lennard-Jones, and springs inside the nitrate. I looked for the density without pressure, with boxes of 600 atoms ([`solar_salt.py`](../benchmarks/solar_salt.py)):

| Density (g/cm³) | Simulated | Measured [25, 26] | Difference |
|---|---|---|---|
| NaNO₃ at 673 K | 1.757 ± 0.003 | 1.839 | -4.4 % |
| KNO₃ at 673 K | 1.703 ± 0.002 | 1.824 | -6.6 % |
| Solar salt at 573 K | 1.798 ± 0.004 | 1.899 | -5.3 % |
| Solar salt at 673 K | 1.739 ± 0.005 | 1.836 | -5.3 % |
| Solar salt at 823 K | 1.639 ± 0.006 | 1.740 | -5.8 % |

The authors of the potential find 1.86 in NaNO₃ at 673 K, as the measurements, and I could not repeat it. OpenMM at constant pressure, with 1500 atoms, gives 1.759 ± 0.003 in NaNO₃ and 1.739 ± 0.002 in solar salt, the same as this library. If the sizes of two different atoms are joined with the geometric mean, that is what LAMMPS does if nobody says another thing, it goes up to 1.786 ± 0.003, so this is not all of it.

The ions of this potential are too slow:

| At 673 K | This library | OpenMM | Measured |
|---|---|---|---|
| Conductivity of NaNO₃ (S/cm) | 0.48 ± 0.03 | 0.51 ± 0.03 | 1.38 [25] |
| Conductivity of KNO₃ (S/cm) | 0.46 ± 0.03 | 0.44 ± 0.02 | 0.82 [25] |
| Diffusion in NaNO₃, of the nitrate and the sodium (10⁻⁵ cm²/s) | 0.62 ± 0.02 and 0.94 ± 0.03 | 0.60 ± 0.02 and 0.91 ± 0.03 | |
| Diffusion in KNO₃, of the nitrate and the potassium (10⁻⁵ cm²/s) | 0.82 ± 0.03 and 0.88 ± 0.02 | 0.81 ± 0.03 and 0.89 ± 0.03 | |

So use it for the structure, and not for the conductivity. The authors also find diffusions from two to four times lower than the measured ones [24]. At this temperature they give 0.82 in KNO₃, as here, but 1.76 in NaNO₃, and I do not know why it is so different. The OpenMM runs have the same 600 atoms and last 2 ns. In both, the diffusion is the slope between 5 and 20 ps. From 1 to 5 ps it looks 8 to 19 % faster, because the ions still move among the same neighbours.

## Heat bath

The velocities follow the equation of Langevin, with friction $`\gamma`$ and random kicks. In the middle of each step, they change by the exact solution of that part:

```math
\mathbf v \leftarrow e^{-\gamma h}\,\mathbf v + \sqrt{(1 - e^{-2\gamma h})\,\frac{k_BT}{m}}\;\boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal N(0, 1).
```

This order of the parts has very small errors in the averages that depend on the positions [4]. The friction does not change the averages of the equilibrium, but it does change the diffusion. To measure it, turn the bath off once the system is at its temperature. The bath also pushes the whole system, so use the positions from the centre of mass, `Trajectory.relative`.

## Constant pressure

With `pressure`, the volume of the box changes until the liquid has that pressure. Every 25 steps, the program multiplies the volume by a random factor, takes the centre of each molecule to its new place, and keeps the change with the probability [27]

```math
\min\left[1,\ \left(\frac{V'}{V}\right)^{M+1} \exp\left(-\frac{\Delta E + P\,\Delta V}{k_BT}\right)\right],
```

with $`M`$ the number of molecules and $`E`$ the potential energy. The molecules keep their shape. The largest factor adapts, so that it keeps between a quarter and three quarters of the changes. This only needs energies, so the volumes have the exact distribution whatever the error of the measured pressure is. The box changes its size and not its shape.

Three liquids at 1 bar, with 14 runs of 40 ps ([`pressure.py`](../benchmarks/pressure.py)):

| | This library | The same potential, other programs | Measured |
|---|---|---|---|
| Density of water, SPC/E at 298 K (g/cm³) | 0.9994 ± 0.0006 | 0.9985 ± 0.0005 | 0.9970 [40] |
| How much it shrinks (10⁻⁶ per bar) | 42 ± 3 | 45 ± 2 | 45.2 [40] |
| Density of solar salt at 673 K (g/cm³) | 1.739 ± 0.002 | 1.739 ± 0.002 | 1.836 [26] |
| Density of molten NaCl at 1082 K (g/cm³) | 1.464 ± 0.001 | 1.465 [10] | 1.552 [25] |

The other programs are OpenMM for the first three, in my runs, and the published value for NaCl. In the last two, the densities at constant volume are 1.739 ± 0.005 and 1.457 ± 0.003.

How soft a liquid is comes from how much its volume changes, $`\kappa = \langle\delta V^2\rangle/(\langle V\rangle k_BT)`$.

## Boiling

`boiling` finds the pressure at which a liquid boils, the densities of the liquid and the vapour, and the heat of vaporization. A drop next to its vapour would need a very large box, because the surface between them takes most of it. Without a surface it is enough to know how likely each number of molecules is in a box of fixed volume.

It has 64 boxes of the same size at the same time. Each one has some numbers of molecules, from an empty box to one a bit denser than the liquid. There are two kinds of moves:

- **All the molecules of a box move,** with 20 steps of molecular dynamics from random velocities. The box keeps the new places with the probability $`\min(1, e^{-\Delta H/k_BT})`$, where $`\Delta H`$ is the change of its total energy, which is only the error of the steps. This is hybrid Monte Carlo [28, 29], and the result does not depend on the length of the steps. Each box finds the longest ones that it keeps 7 of 10 times.
- **A molecule enters** at a random place, **or one leaves.** There are 6 of these per molecule of the full box and sweep. Their energies say how likely each number of molecules is.

In contact with a gas of activity $`z`$, the likelihood $`\Pi_N`$ of $`N`$ molecules has

```math
\ln\Pi_N = N \ln z - \sum_{n \lt N} \ell_n,
```

where $`\ell_n`$ is the logarithm of the activity that makes $`n`$ and $`n + 1`$ equally likely. It comes from the energies of the ones that enter in a box with $`n`$ molecules and of the ones that leave a box with $`n + 1`$, with the method of Bennett [30, 31]: the logistic curve that tells one group from the other best. All the $`\ell_n`$ are fitted at the same time, as a smooth curve.

At low temperature, $`\ell_n`$ goes up, then down, and then up again. The first part is the vapour, and the last one the liquid. The pressure of the vapour is

```math
\frac{PV}{k_BT} = \ln \sum_{N\ \mathrm{of\ the\ vapour}} \frac{\Pi_N}{\Pi_0},
```

and at the vapour pressure the liquid has the same total likelihood as the vapour. The density of the liquid comes from its forces: from the full box down, it is the first one with that pressure. The heat comes from the energies of both.

**Errors.** The boxes make 8 groups, and the errors come from leaving out each group in turn. The groups share only the $`\ell_n`$ that they find on the way, and each box has the numbers of its neighbours too, and not more. With wider ranges, the runs of a cold liquid differed 1.3 times more than their errors, because of what they share. Now 28 runs of Lennard-Jones at 0.75 differ 0.9 times their errors, and 28 runs of ethane at 160 K, 1.1 times.

**The first density.** The full box has to be denser than the liquid, by some 8 %. At the critical point, the second virial coefficient is some $`-6`$ times the volume of a molecule [32], and the densities of simple liquids follow the same law [33]. For methane, ethane and ethylene, with 200 seeds each, that is within 20 % of the density of the full box, and then the first boxes correct it. If the whole run still finds that the liquid does not fit, it starts again with a box 10 % denser.

**Against the same potential.** The NIST has these values for Lennard-Jones and for ethane, from its own program [36]. In units of $`\varepsilon`$ and $`\sigma`$, with three runs per temperature:

| $`k_BT`$ | Pressure (10⁻³) | NIST | Density of the liquid | NIST | Heat per atom | NIST |
|---|---|---|---|---|---|---|
| 0.70 | 1.37 ± 0.01 | 1.370 | 0.839 ± 0.001 | 0.844 | 6.73 ± 0.01 | 6.76 |
| 0.80 | 4.70 ± 0.03 | 4.65 | 0.796 ± 0.001 | 0.800 | 6.36 ± 0.01 | 6.40 |
| 0.90 | 11.92 ± 0.05 | 11.85 | 0.751 ± 0.001 | 0.753 | 5.96 ± 0.01 | 5.97 |
| 1.00 | 24.95 ± 0.09 | 24.96 | 0.699 ± 0.003 | 0.701 | 5.41 ± 0.03 | 5.42 |
| 1.10 | 45.9 ± 0.1 | 46.0 | 0.647 ± 0.003 | 0.641 | 4.75 ± 0.02 | 4.70 |
| 1.20 | 77.2 ± 0.2 | 77.2 | 0.566 ± 0.002 | 0.563 | 3.74 ± 0.04 | 3.65 |

And ethane, where the pressures are in bar and the densities in g/cm³:

| K | Pressure | NIST | Measured | Density of the liquid | NIST | Measured | Heat (kJ/mol) | NIST | Measured |
|---|---|---|---|---|---|---|---|---|---|
| 160 | 0.369 ± 0.006 | 0.361 | 0.214 | 0.574 ± 0.001 | 0.573 | 0.574 | 14.19 ± 0.04 | 14.19 | 15.6 |
| 180 | 1.199 ± 0.007 | 1.185 | 0.786 | 0.548 ± 0.001 | 0.548 | 0.549 | 13.49 ± 0.03 | 13.56 | 14.9 |
| 200 | 3.03 ± 0.02 | 3.01 | 2.17 | 0.522 ± 0.001 | 0.523 | 0.524 | 12.82 ± 0.05 | 12.83 | 14.1 |
| 220 | 6.40 ± 0.03 | 6.41 | 4.92 | 0.494 ± 0.002 | 0.494 | 0.496 | 11.94 ± 0.04 | 11.93 | 13.1 |
| 240 | 11.94 ± 0.06 | 12.00 | 9.67 | 0.464 ± 0.001 | 0.463 | 0.465 | 10.91 ± 0.03 | 10.86 | 11.9 |
| 260 | 20.38 ± 0.06 | 20.40 | 17.1 | 0.428 ± 0.002 | 0.426 | 0.429 | 9.50 ± 0.04 | 9.46 | 10.4 |
| 280 | 32.4 ± 0.1 | 32.4 | 28.1 | 0.385 ± 0.004 | 0.379 | 0.383 | 7.7 ± 0.1 | 7.46 | 8.3 |

The first pressure has the largest error, because the coldest liquid is the slowest one. With other 28 runs it is 0.365 ± 0.002, and with 14 runs four times longer 0.362 ± 0.001.

**Against measurements** [37, 38, 39]. The potentials of the three gases [34, 35] were made to give the density of the liquid and the critical temperature:

| | Critical temperature (K) | Measured | Critical density (g/cm³) | Measured |
|---|---|---|---|---|
| Methane | 191.9 ± 0.7 | 190.6 | 0.161 ± 0.001 | 0.163 |
| Ethylene | 283 ± 1 | 282.4 | 0.220 ± 0.002 | 0.214 |
| Ethane | 304 ± 1 | 305.3 | 0.212 ± 0.002 | 0.206 |

They come from the densities at the highest temperatures, with the laws that they follow close to the critical point: $`\rho_l - \rho_v \propto (T_c - T)^{0.326}`$, and a mean that is a straight line.

The density of the liquid is within 1 % of the measured one, except close to the critical point. The vapour pressure is worse. In methane it is 14 % too high at 100 K, 8 % at its boiling point and 1 % at 170 K. In ethylene and ethane, it goes from 9 % too high near the critical point to 72 % too high at the lowest temperatures. That is the potential, because the NIST finds the same in ethane.

The last temperature of each fluid is the least exact one. There the vapour is 2 to 3 % lighter than the one of the NIST, and the heat 3 % higher. In methane at 180 K, the vapour is 11 % lighter than the measured one.

**Size of the box.** At $`k_BT = 0.75\,\varepsilon`$, the density of the liquid is 0.25 ± 0.06 % below the one of the NIST with the usual 240 molecules, and 0.02 ± 0.06 % with 300. Close to the critical temperature, a drop and the vapour differ so little that the boxes do not tell them apart. `boiling` then raises an error, above some 0.95 times the critical temperature.

## Measurements

- **Temperature:** $`k_BT = 2K/N_f`$, with $`N_f`$ the number of degrees of freedom. In a periodic box the motion of the centre of mass is taken out, and each fixed distance takes out one. $`K`$ is the mean of the kinetic energies in the middle of the step before the frame and of the one after it, $`\tfrac12\sum m v^2 + \tfrac{h^2}{8}\sum m a^2`$. For a harmonic spring in the heat bath, it is exact.
- **Pressure:** $`p = \left(N k_BT + \tfrac{1}{d}\sum_{i<j}\mathbf r_{ij}\cdot\mathbf F_{ij}\right)/V`$ in $`d`$ dimensions.
- **Diffusion:** the slope of the mean square displacement, $`\langle|\mathbf r(t) - \mathbf r(0)|^2\rangle \to 2dDt`$. The average is over all the pairs of frames with the same separation, with a Fourier transform.

## Solar System

The positions, the velocities and the masses are the ones of the Jet Propulsion Laboratory on 1 January 2000 at noon [5]. The Earth and the Moon are one body at their centre of mass.

With them and Newton's gravity, the directions of the planets as seen from the Sun differ from the ephemeris by this angle, in seconds of arc:

| | Mercury | Venus | Earth | Mars | Jupiter to Neptune |
|---|---|---|---|---|---|
| after 20 years | 2.1 | 3.5 | 1.6 | 0.7 | below 0.1 |
| after 100 years | 20 | 17 | 8 | 4 | below 0.2 |

The rest is relativity, the asteroids and the Moon.

## References

1. M. Suzuki, *Fractal decomposition of exponential operators with applications to many-body theories and Monte Carlo simulations*, Phys. Lett. A **146**, 319 (1990).
2. W. Kahan and R.-C. Li, *Composition constants for raising the orders of unconventional schemes for ordinary differential equations*, Math. Comput. **66**, 1089 (1997).
3. A. M. Nobili and I. W. Roxburgh, *Simulation of general relativistic corrections in long term numerical integrations of planetary orbits*, in Relativity in Celestial Mechanics and Astrometry, IAU Symposium 114, 105 (1986).
4. B. Leimkuhler and C. Matthews, *Robust and efficient configurational molecular sampling via Langevin dynamics*, J. Chem. Phys. **138**, 174102 (2013).
5. JPL Horizons, https://ssd.jpl.nasa.gov/horizons/, with the ephemeris DE441.
6. NIST Standard Reference Simulation Website, *Lennard-Jones fluid properties*, https://mmlapps.nist.gov/srs/LJ_PURE/.
7. P. P. Ewald, *Die Berechnung optischer und elektrostatischer Gitterpotentiale*, Ann. Phys. **369**, 253 (1921).
8. U. Essmann, L. Perera, M. L. Berkowitz, T. Darden, H. Lee and L. G. Pedersen, *A smooth particle mesh Ewald method*, J. Chem. Phys. **103**, 8577 (1995).
9. F. G. Fumi and M. P. Tosi, *Ionic sizes and Born repulsive parameters in the NaCl-type alkali halides*, J. Phys. Chem. Solids **25**, 31 and 45 (1964).
10. J. L. Aragones, E. Sanz, C. Valeriani and C. Vega, *Calculation of the melting point of alkali halides by means of computer simulations*, J. Chem. Phys. **137**, 104507 (2012).
11. W. Dehnen, *A hierarchical O(N) force calculation algorithm*, J. Comput. Phys. **179**, 27 (2002).
12. W. Dehnen, *A fast multipole method for stellar dynamics*, Comput. Astrophys. Cosmol. **1**, 1 (2014).
13. H. C. Andersen, *Rattle: a "velocity" version of the Shake algorithm for molecular dynamics calculations*, J. Comput. Phys. **52**, 24 (1983).
14. B. Leimkuhler and C. Matthews, *Efficient molecular dynamics using geodesic integration and solvent-solute splitting*, Proc. R. Soc. A **472**, 20160138 (2016).
15. H. J. C. Berendsen, J. R. Grigera and T. P. Straatsma, *The missing term in effective pair potentials*, J. Phys. Chem. **91**, 6269 (1987).
16. Y. Wu, H. L. Tepper and G. A. Voth, *Flexible simple point-charge water model with improved liquid-state properties*, J. Chem. Phys. **124**, 024503 (2006).
17. W. L. Jorgensen et al., *Comparison of simple potential functions for simulating liquid water*, J. Chem. Phys. **79**, 926 (1983).
18. I.-C. Yeh and G. Hummer, *System-size dependence of diffusion coefficients and viscosities from molecular dynamics simulations with periodic boundary conditions*, J. Phys. Chem. B **108**, 15873 (2004).
19. Z. A. Piskulich and W. H. Thompson, *Examining the role of different molecular interactions on activation energies and activation volumes in liquid water*, J. Chem. Theory Comput. **17**, 2659 (2021).
20. O. Gereben and L. Pusztai, *On the accurate calculation of the dielectric constant from molecular dynamics simulations: the case of SPC/E and SWM4-DP water*, Chem. Phys. Lett. **507**, 80 (2011).
21. A. Anagnostopoulos, A. Alexiadis and Y. Ding, *Molecular dynamics simulation of solar salt (NaNO3-KNO3) mixtures*, Sol. Energy Mater. Sol. Cells **200**, 109897 (2019).
22. R. L. Davidchack, *Discretization errors in molecular dynamics simulations with deterministic and stochastic thermostats*, J. Comput. Phys. **229**, 9323 (2010).
23. L. B. Skinner et al., *Benchmark oxygen-oxygen pair-distribution function of ambient water from x-ray diffraction measurements with a wide Q-range*, J. Chem. Phys. **138**, 074506 (2013).
24. A. Anagnostopoulos, *Fundamental understanding of the interfacial behavior of molten salt based nanosuspensions*, [PhD thesis, University of Birmingham (2020)](https://etheses.bham.ac.uk/id/eprint/10635/), tables 5.1 and 5.3 and figure 5.7.
25. G. J. Janz et al., *Molten salts: volume 1*, [NSRDS-NBS 15 (1968)](https://doi.org/10.6028/NBS.NSRDS.15), for the pure salts.
26. A. B. Zavoico, *Solar power tower design basis document*, [SAND2001-2100 (2001)](https://doi.org/10.2172/786629), for solar salt.
27. K.-H. Chow and D. M. Ferguson, *Isothermal-isobaric molecular dynamics simulations with Monte Carlo volume sampling*, Comput. Phys. Commun. **91**, 283 (1995).
28. S. Duane, A. D. Kennedy, B. J. Pendleton and D. Roweth, *Hybrid Monte Carlo*, Phys. Lett. B **195**, 216 (1987).
29. B. Mehlig, D. W. Heermann and B. M. Forrest, *Hybrid Monte Carlo method for condensed-matter systems*, Phys. Rev. B **45**, 679 (1992).
30. C. H. Bennett, *Efficient estimation of free energy differences from Monte Carlo data*, J. Comput. Phys. **22**, 245 (1976).
31. M. R. Shirts, E. Bair, G. Hooker and V. S. Pande, *Equilibrium free energies from nonequilibrium measurements using maximum-likelihood methods*, Phys. Rev. Lett. **91**, 140601 (2003).
32. G. A. Vliegenthart and H. N. W. Lekkerkerker, *Predicting the gas-liquid critical point from the second virial coefficient*, J. Chem. Phys. **112**, 5364 (2000).
33. E. A. Guggenheim, *The principle of corresponding states*, J. Chem. Phys. **13**, 253 (1945).
34. M. G. Martin and J. I. Siepmann, *Transferable potentials for phase equilibria. 1. United-atom description of n-alkanes*, J. Phys. Chem. B **102**, 2569 (1998).
35. C. D. Wick, M. G. Martin and J. I. Siepmann, *Transferable potentials for phase equilibria. 4. United-atom description of linear and branched alkenes and alkylbenzenes*, J. Phys. Chem. B **104**, 8008 (2000).
36. NIST Standard Reference Simulation Website, *SAT-TMMC: liquid-vapor coexistence properties*, for [Lennard-Jones](https://mmlapps.nist.gov/srs/LJ_PURE/sattmmc.htm) and [ethane](https://mmlapps.nist.gov/srs/ETHANE/ethane_sat.htm).
37. U. Setzmann and W. Wagner, *A new equation of state and tables of thermodynamic properties for methane*, J. Phys. Chem. Ref. Data **20**, 1061 (1991).
38. D. Bücker and W. Wagner, *A reference equation of state for the thermodynamic properties of ethane*, J. Phys. Chem. Ref. Data **35**, 205 (2006).
39. J. Smukala, R. Span and W. Wagner, *New equation of state for ethylene*, J. Phys. Chem. Ref. Data **29**, 1053 (2000).
40. G. S. Kell, *Density, thermal expansivity, and compressibility of liquid water from 0 to 150 °C*, J. Chem. Eng. Data **20**, 97 (1975).
