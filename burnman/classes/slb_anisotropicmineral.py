# This file is part of BurnMan - a thermoelastic and thermodynamic toolkit for
# the Earth and Planetary Sciences
# Copyright (C) 2012 - 2026 by the BurnMan team, released under the GNU
# GPL v2 or later.

import numpy as np

from .anisotropicmineral import AnisotropicMineral
from .material import material_property
from .mineral import Mineral
from ..eos import debye
from ..eos.birch_murnaghan import pressure_third_order
from ..eos.slb import SLB2, SLB3
from ..utils.anisotropy import (
    contract_stiffnesses,
    contract_stresses,
    expand_strains,
    expand_stresses,
    voigt_notation_to_compliance_tensor,
)

_IDENTITY = np.eye(3)
_IDENTITY_VOIGT = contract_stresses(_IDENTITY)
_VOLUME_HESSIAN = np.outer(_IDENTITY_VOIGT, _IDENTITY_VOIGT) + np.diag(
    [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]
)


def _symmetric_tensor(value, size, name):
    tensor = np.array(value, dtype=float)
    if (
        tensor.shape != (size, size)
        or not np.all(np.isfinite(tensor))
        or not np.allclose(tensor, tensor.T)
    ):
        raise ValueError(f"{name} must be a finite symmetric {size}x{size} array.")
    return 0.5 * (tensor + tensor.T)


class SLBAnisotropicMineral(AnisotropicMineral):
    """
    Endmember elasticity from the third-order Eulerian finite-strain EoS of
    :cite:`Stixrude2005`, used by :cite:`Stixrude2011`. The reference SLB mineral
    supplies the scalar thermodynamics. The elastic tensors describe the
    quasiharmonic lattice at isotropic finite strain. Gibbs property modifiers
    contribute only to the scalar thermodynamics and volume.

    The bulk modulus from the scalar pressure-volume relation corresponds to
    the Voigt contraction of the stiffness tensor for the unmodified lattice.
    The inherited scalar bulk modulus and compressibility retain the usual
    BurnMan property names. In a non-cubic crystal they can differ from the
    hydrostatic (Reuss) values obtained by contracting the compliance tensor.
    Similarly, the cell geometry follows the assumed isotropic finite strain,
    while the expansivity tensor describes the local response at fixed stress.

    :param isotropic_mineral: Reference mineral using ``slb3`` or ``slb2``.
    :param cell_parameters: Reference molar cell lengths in metres and angles
        in degrees, with a cell volume equal to the reference molar volume.
    :param stiffness_0: Reference isothermal stiffness in Voigt notation [Pa].
        The sum of its normal block must equal nine times ``K_0``.
    :param stiffness_prime_0: Reference isothermal pressure derivative of the
        stiffness in Voigt notation [dimensionless]. The sum of its normal
        block must equal nine times ``Kprime_0``.
    :param frame_convention: Axes used to construct the reference cell vectors.
        See :func:`~burnman.utils.unitcell.cell_parameters_to_vectors`.
    :param grueneisen_tensor_0: Optional 3x3 Grüneisen tensor with mean diagonal
        equal to ``grueneisen_0``. Defaults to the isotropic tensor.
    :param a_2: Optional second-order coefficient of the squared frequency
        expansion (Paper I, eq. 40), in stiffness Voigt notation. Its double
        trace must match the scalar coefficient (Paper II, eq. 26). Defaults
        to the isotropic coefficient from ``grueneisen_0``, ``q_0`` and
        ``eta_s_0``.
    """

    def __init__(
        self,
        isotropic_mineral,
        cell_parameters,
        stiffness_0,
        stiffness_prime_0,
        frame_convention=(0, 1, 2),
        *,
        grueneisen_tensor_0=None,
        a_2=None,
    ):
        if not isinstance(isotropic_mineral.method, (SLB2, SLB3)):
            raise ValueError("SLBAnisotropicMineral requires an slb2 or slb3 mineral.")
        self.frame_convention = list(frame_convention)
        self.orthotropic = bool(np.allclose(cell_parameters[3:], 90.0))
        self._initialize_mineral(isotropic_mineral, cell_parameters)
        self.method = isotropic_mineral.method

        self._stiffness_0 = _symmetric_tensor(stiffness_0, 6, "stiffness_0")
        stiffness_prime_0 = _symmetric_tensor(stiffness_prime_0, 6, "stiffness_prime_0")
        K_0 = self.params["K_0"]
        if not np.isclose(self._stiffness_0[:3, :3].sum() / 9.0, K_0):
            raise ValueError("The Voigt bulk modulus of stiffness_0 must equal K_0.")
        if not np.isclose(
            stiffness_prime_0[:3, :3].sum() / 9.0, self.params["Kprime_0"]
        ):
            raise ValueError("The Voigt bulk derivative must equal Kprime_0.")

        # Paper I, eqs. (12) and (26). _VOLUME_HESSIAN is V^-1 d²V/dS².
        self._b_2 = 3.0 * K_0 * (stiffness_prime_0 - _VOLUME_HESSIAN)
        self._b_2 -= 7.0 * self._stiffness_0

        gamma_0 = self.params["grueneisen_0"]
        if grueneisen_tensor_0 is None:
            grueneisen_tensor_0 = gamma_0 * _IDENTITY
        gamma_tensor = _symmetric_tensor(grueneisen_tensor_0, 3, "grueneisen_tensor_0")
        if not np.isclose(np.trace(gamma_tensor) / 3.0, gamma_0):
            raise ValueError(
                "The mean trace of grueneisen_tensor_0 must equal grueneisen_0."
            )
        self._a_1 = 2.0 * contract_stresses(gamma_tensor)

        # Paper II, eq. (26), and Paper I, eq. (47).
        a_2_trace = gamma_0 * (-12.0 + 36.0 * gamma_0 - 18.0 * self.params["q_0"])
        if a_2 is None:
            a_2_shear = -2.0 * (gamma_0 + self.params["eta_s_0"])
            a_2 = a_2_shear * np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
            a_2[:3, :3] += a_2_trace / 9.0 - 2.0 * a_2_shear / 3.0
        self._a_2 = _symmetric_tensor(a_2, 6, "a_2")
        if not np.isclose(self._a_2[:3, :3].sum(), a_2_trace):
            raise ValueError(
                "The double trace of a_2 must match the scalar coefficient."
            )

    def set_state(self, pressure, temperature):
        self.isotropic_mineral.set_state(pressure, temperature)
        Mineral.set_state(self, pressure, temperature)

    @material_property
    def deformation_gradient_tensor(self):
        """Isotropic stretch from the reference cell to the scalar molar volume."""
        return np.cbrt(self.molar_volume / self.params["V_0"]) * _IDENTITY

    @material_property
    def rotation_matrix(self):
        """The reference cell axes retain their orientation under isotropic strain."""
        return _IDENTITY.copy()

    @material_property
    def _eulerian_strain(self):
        return 0.5 * (
            (self.params["V_0"] / self._molar_volume_unmodified) ** (2.0 / 3.0) - 1.0
        )

    @material_property
    def _debye_temperature(self):
        return self.method._debye_temperature(
            self.params["V_0"] / self._molar_volume_unmodified, self.params
        )

    @material_property
    def grueneisen_tensor(self):
        """Grüneisen tensor at isotropic finite strain (Paper I, eq. 42)."""
        f = self._eulerian_strain
        frequency_ratio = (self.params["Debye_0"] / self._debye_temperature) ** 2
        return expand_stresses(
            0.5
            * frequency_ratio
            * (1.0 + 2.0 * f)
            * (self._a_1 + f * (self._a_2 @ _IDENTITY_VOIGT))
        )

    @material_property
    def molar_isometric_heat_capacity(self):
        """Quasiharmonic lattice heat capacity at fixed strain [J/K/mol]."""
        return debye.molar_heat_capacity_v(
            self.temperature, self._debye_temperature, self.params["n"]
        )

    @material_property
    def isothermal_stiffness_tensor(self):
        """Isothermal stiffness [Pa] in Voigt notation (Paper I, eq. 22)."""
        volume = self._molar_volume_unmodified
        f = self._eulerian_strain
        cold_pressure = pressure_third_order(self.params["V_0"] / volume, self.params)
        cold_pressure -= self.params["P_0"]
        cold_stiffness = (1.0 + 2.0 * f) ** 3.5 * (self._stiffness_0 + f * self._b_2)
        cold_stiffness += cold_pressure * _VOLUME_HESSIAN

        # Paper I, eq. (43), symmetrized over the last pair of indices.
        gamma = self.grueneisen_tensor
        gamma_voigt = contract_stresses(gamma)
        gamma_squared = np.outer(gamma_voigt, gamma_voigt)
        geometric = np.einsum("ik,jl->ijkl", gamma, _IDENTITY)
        geometric = geometric + geometric.swapaxes(0, 1)
        geometric = 0.5 * (geometric + geometric.swapaxes(2, 3))
        frequency_ratio = (self.params["Debye_0"] / self._debye_temperature) ** 2
        eta = (
            2.0 * gamma_squared
            - contract_stiffnesses(geometric)
            - 0.5 * frequency_ratio * (1.0 + 2.0 * f) ** 2 * self._a_2
        )

        T, T_0 = self.temperature, self.params["T_0"]
        debye_T, n = self._debye_temperature, self.params["n"]
        delta_energy = debye.thermal_energy(T, debye_T, n) - debye.thermal_energy(
            T_0, debye_T, n
        )
        delta_cv_t = (
            self.molar_isometric_heat_capacity * T
            - debye.molar_heat_capacity_v(T_0, debye_T, n) * T_0
        )
        gamma_identity = np.outer(gamma_voigt, _IDENTITY_VOIGT)
        thermal_coeff = gamma_squared + 0.5 * (gamma_identity + gamma_identity.T) - eta
        return (
            cold_stiffness
            + (thermal_coeff * delta_energy - gamma_squared * delta_cv_t) / volume
        )

    @material_property
    def isothermal_compliance_tensor(self):
        """Isothermal compliance [1/Pa] in Voigt notation."""
        return np.linalg.inv(self.isothermal_stiffness_tensor)

    @material_property
    def thermal_expansivity_tensor(self):
        """Local isostress strain response to heating [1/K]."""
        heat_capacity_density = (
            self.molar_isometric_heat_capacity / self._molar_volume_unmodified
        )
        gamma_voigt = contract_stresses(self.grueneisen_tensor)
        return (
            expand_strains(self.isothermal_compliance_tensor @ gamma_voigt)
            * heat_capacity_density
        )

    @material_property
    def isentropic_stiffness_tensor(self):
        """Isentropic stiffness [Pa] in Voigt notation."""
        gamma = contract_stresses(self.grueneisen_tensor)
        return (
            self.isothermal_stiffness_tensor
            + np.outer(gamma, gamma)
            * self.temperature
            * self.molar_isometric_heat_capacity
            / self._molar_volume_unmodified
        )

    @material_property
    def isentropic_compliance_tensor(self):
        """Isentropic compliance [1/Pa] in Voigt notation."""
        return np.linalg.inv(self.isentropic_stiffness_tensor)

    @material_property
    def full_isentropic_compliance_tensor(self):
        """Fourth-rank isentropic compliance [1/Pa]."""
        return voigt_notation_to_compliance_tensor(self.isentropic_compliance_tensor)
