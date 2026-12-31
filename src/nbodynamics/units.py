"""Constants for the units of atoms: electronvolts, ångströms and atomic masses.

The unit of time is then some 10.18 fs, so multiply a time in femtoseconds by
:data:`FEMTOSECOND`. The values are the ones of CODATA 2018.
"""

__all__ = ["BAR", "BOLTZMANN", "COULOMB", "FEMTOSECOND", "GRAM"]

#: Constant of Coulomb for charges of the electron, in eV Å.
COULOMB = 14.3996454784
#: Constant of Boltzmann, in eV / K.
BOLTZMANN = 8.617333262e-5
#: One femtosecond, in units of Å (u / eV)^(1/2).
FEMTOSECOND = 0.09822694750
#: One bar, in eV / Å^3.
BAR = 6.241509074e-7
#: One g/cm³, in u / Å^3.
GRAM = 0.602214076
