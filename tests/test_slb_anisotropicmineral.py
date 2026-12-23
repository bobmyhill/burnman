import unittest

import numpy as np
from numpy.testing import assert_allclose

from burnman import SLBAnisotropicMineral
from burnman.minerals.SLB_2011 import forsterite
from burnman.tools.eos import check_anisotropic_eos_consistency


class TestSLBAnisotropicMineral(unittest.TestCase):
    def setUp(self):
        self.scalar = forsterite()
        p = self.scalar.params
        self.cell = [np.cbrt(p["V_0"])] * 3 + [90.0] * 3
        self.stiffness = self.isotropic_stiffness(p["K_0"], p["G_0"])
        self.stiffness_prime = self.isotropic_stiffness(p["Kprime_0"], p["Gprime_0"])

    @staticmethod
    def isotropic_stiffness(bulk, shear):
        stiffness = np.diag([2.0 * shear] * 3 + [shear] * 3)
        stiffness[:3, :3] += bulk - 2.0 * shear / 3.0
        return stiffness

    def test_isotropic_limit(self):
        mineral = SLBAnisotropicMineral(
            self.scalar, self.cell, self.stiffness, self.stiffness_prime
        )
        pressure, temperature = 20.0e9, 1500.0
        mineral.set_state(pressure, temperature)
        assert_allclose(
            mineral.isothermal_stiffness_tensor,
            self.isotropic_stiffness(self.scalar.K_T, self.scalar.G),
        )
        assert_allclose(
            mineral.isentropic_stiffness_tensor,
            self.isotropic_stiffness(self.scalar.K_S, self.scalar.G),
        )
        self.assertTrue(
            check_anisotropic_eos_consistency(mineral, pressure, temperature)
        )

    def test_anisotropic_reference_stiffness_and_pressure_derivative(self):
        self.stiffness += np.diag([70.0e9, -20.0e9, -50.0e9, 0.0, 0.0, 0.0])
        self.stiffness_prime += np.diag([0.6, 0.0, -0.6, 0.0, 0.0, 0.0])
        mineral = SLBAnisotropicMineral(
            self.scalar, self.cell, self.stiffness, self.stiffness_prime
        )
        T_0 = self.scalar.params["T_0"]
        mineral.set_state(0.0, T_0)
        assert_allclose(mineral.isothermal_stiffness_tensor, self.stiffness)

        pressure_step = 1.0e6
        mineral.set_state(pressure_step, T_0)
        upper = mineral.isothermal_stiffness_tensor
        mineral.set_state(-pressure_step, T_0)
        lower = mineral.isothermal_stiffness_tensor
        assert_allclose((upper - lower) / (2.0 * pressure_step), self.stiffness_prime)

        mineral.set_state(10.0e9, 1200.0)
        assert_allclose(mineral.isothermal_bulk_modulus_voigt, self.scalar.K_T)
        reuss_bulk = 1.0 / mineral.isothermal_compliance_tensor[:3, :3].sum()
        self.assertLess(reuss_bulk, mineral.isothermal_bulk_modulus_voigt)
        self.assertFalse(check_anisotropic_eos_consistency(mineral, 10.0e9, 1200.0))

    def test_anisotropic_grueneisen_tensor(self):
        p = self.scalar.params
        gamma = p["grueneisen_0"]
        gamma_tensor = gamma * np.eye(3)
        gamma_tensor[0, 1] = gamma_tensor[1, 0] = 0.1
        a_2_trace = gamma * (-12.0 + 36.0 * gamma - 18.0 * p["q_0"])
        a_2 = np.zeros((6, 6))
        a_2[:3, :3] = a_2_trace / 9.0
        a_2[0, 5] = a_2[5, 0] = 0.5
        mineral = SLBAnisotropicMineral(
            self.scalar,
            self.cell,
            self.stiffness,
            self.stiffness_prime,
            grueneisen_tensor_0=gamma_tensor,
            a_2=a_2,
        )

        mineral.set_state(0.0, p["T_0"])
        assert_allclose(mineral.grueneisen_tensor, gamma_tensor)
        mineral.set_state(20.0e9, 1500.0)
        assert_allclose(np.trace(mineral.grueneisen_tensor) / 3.0, self.scalar.gr)
        assert_allclose(mineral.isothermal_bulk_modulus_voigt, self.scalar.K_T)
        assert_allclose(
            mineral.isothermal_stiffness_tensor, mineral.isothermal_stiffness_tensor.T
        )
        self.assertGreater(mineral.thermal_expansivity_tensor[0, 1], 0.0)
