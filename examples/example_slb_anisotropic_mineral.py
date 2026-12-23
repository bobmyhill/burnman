# This file is part of BurnMan - a thermoelastic and thermodynamic toolkit for
# the Earth and Planetary Sciences
# Copyright (C) 2012 - 2026 by the BurnMan team, released under the GNU
# GPL v2 or later.

"""
Compare the scalar and tensor responses in the Stixrude–Lithgow-Bertelloni EoS.
The example uses SLB_2011 forsterite thermodynamics with illustrative elastic
anisotropy to expose the mismatch under hydrostatic stress.
"""

import numpy as np

from burnman import SLBAnisotropicMineral
from burnman.minerals import SLB_2011
from burnman.tools.eos import check_anisotropic_eos_consistency, check_eos_consistency


def isotropic_stiffness(bulk, shear):
    stiffness = np.diag([2.0 * shear] * 3 + [shear] * 3)
    stiffness[:3, :3] += bulk - 2.0 * shear / 3.0
    return stiffness


if __name__ == "__main__":
    scalar = SLB_2011.forsterite()
    params = scalar.params
    lengths = np.array([4.7646, 10.2296, 5.9942])
    lengths *= np.cbrt(params["V_0"] / np.prod(lengths))
    cell = [*lengths, 90.0, 90.0, 90.0]

    # The zero-sum perturbations introduce anisotropy while preserving the
    # Voigt bulk modulus and its pressure derivative at the reference state.
    stiffness_0 = isotropic_stiffness(params["K_0"], params["G_0"])
    stiffness_0 += np.diag([75.0, -20.0, -55.0, 0.0, 0.0, 0.0]) * 1.0e9
    stiffness_prime_0 = isotropic_stiffness(params["Kprime_0"], params["Gprime_0"])
    stiffness_prime_0 += np.diag([0.6, 0.0, -0.6, 0.0, 0.0, 0.0])
    mineral = SLBAnisotropicMineral(scalar, cell, stiffness_0, stiffness_prime_0)

    pressure, temperature = 10.0e9, 1200.0
    scalar_ok = check_eos_consistency(scalar, P=pressure, T=temperature)
    anisotropic_ok = check_anisotropic_eos_consistency(
        mineral, P=pressure, T=temperature
    )
    assert scalar_ok and not anisotropic_ok

    mineral.set_state(pressure, temperature)
    scalar_bulk = scalar.isothermal_bulk_modulus_reuss
    voigt_bulk = mineral.isothermal_bulk_modulus_voigt
    reuss_bulk = 1.0 / mineral.isothermal_compliance_tensor[:3, :3].sum()
    assert np.isclose(scalar_bulk, voigt_bulk)
    assert reuss_bulk < voigt_bulk

    print(f"Forsterite at {pressure / 1.0e9:.0f} GPa and {temperature:.0f} K")
    print(f"Scalar EoS consistency check passed? {scalar_ok}")
    print(f"Anisotropic EoS consistency check passed? {anisotropic_ok}")
    print(
        f"Isothermal bulk modulus from the scalar EoS = {scalar_bulk / 1.0e9:.2f} GPa"
    )
    print(f"Voigt contraction of the stiffness tensor   = {voigt_bulk / 1.0e9:.2f} GPa")
    print(f"Reuss response under hydrostatic stress     = {reuss_bulk / 1.0e9:.2f} GPa")
