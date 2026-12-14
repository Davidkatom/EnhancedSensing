"""Compare a switched-parameter driven protocol with naive Ramsey versus time.

The central-spin Hamiltonian is piecewise constant in time,

    H(t) = Omega * sigma_x + J * sigma_z * S_z + omega * S_x,

with ``(Omega, omega, J) = (Omega, omega, J_nominal)`` for ``0 <= t <= t_c``
and ``(Omega_after, omega_after, J_after)`` for ``t > t_c``.  The state is
never reset at ``t_c``: the evolution is

    |psi(t)> = exp[-i H_2 (t - t_c)] exp[-i H_1 t_c] |psi_0>,   t > t_c,

and the central spin may dephase with ``L = sqrt(gamma) * sigma_z`` in both
stages (``S_i = 2 * jmat(N / 2, i)``).

Quantum Fisher information (QFI) is evaluated by a centered finite difference
for the global state, reduced bath, and reduced central spin.  The same
perturbation ``J_nominal -> J_nominal +/- dJ`` is applied to the *physical*
coupling, whose strength after the switch is ``J_after / J_nominal`` times the
first-stage one.  The generator is thus ``(J_stage / J_nominal) sigma_z S_z``,
and setting ``J_after = 0`` makes the state insensitive to ``J`` after ``t_c``
(so ``F_Q`` stays constant and ``F_Q / t`` decays).  The reduced
bath also gives the classical Fisher information available from the means of
``S_x``, ``S_y``, and ``S_z``, plus the additive ``S_z``/``S_y`` information
for independent experimental runs.

The nominal trajectory provides the central-spin Z-basis populations
``|a(t)|^2 = <0|rho_central|0>`` and ``|b(t)|^2 = <1|rho_central|1>``, where
``a`` and ``b`` are the coefficients of ``|0>`` and ``|1>`` (for a pure
reduced state, ``rho_central = |psi><psi|`` with ``psi = a|0> + b|1>``), and
the central-spin Pauli expectations, plus the derivative ``d|a|^2/dJ`` of the
population (``d|b|^2/dJ`` is its negative).  A second figure column shows a naive
Ramsey experiment with the central spin in ``|1>`` and the bath in ``|+>**N``
under zero drives; it is *not* switched and keeps ``J = J_nominal`` throughout.

Setting ``Omega_after = Omega``, ``omega_after = omega``, and
``J_after = J_nominal`` reproduces the unswitched trajectories of
``plot_qfi_and_spin_vs_time.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt

try:
    from CRB.crb_core import (
        build_bath_operators,
        build_hamiltonian,
        build_spin_operators,
        central_spin_state,
        coherent_bath_state,
        observable_moment_fisher,
        qfi_vectorized,
    )
    from CRB.plot_qfi_and_spin_vs_time import (
        density_matrices,
        format_angle,
        format_number,
        sanitize_tag,
    )
    from CRB.smart_save import PlotRecord, save_plot
except ModuleNotFoundError:  # Allow: python CRB/plot_qfi_and_spin_vs_time_switched.py
    from crb_core import (
        build_bath_operators,
        build_hamiltonian,
        build_spin_operators,
        central_spin_state,
        coherent_bath_state,
        observable_moment_fisher,
        qfi_vectorized,
    )
    from plot_qfi_and_spin_vs_time import (
        density_matrices,
        format_angle,
        format_number,
        sanitize_tag,
    )
    from smart_save import PlotRecord, save_plot


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Physics, switching, sampling, and visualization parameters."""

    N: int = 15

    omega: float = 1
    Omega: float = 0.6 * np.sqrt(N*omega)
    J_nominal: float = 1.0
    dJ: float = 1e-3
    gamma: float = 0.0  # Central-spin dephasing: L = sqrt(gamma) * sigma_z.

    # Parameters that replace (Omega, omega, J_nominal) after the switch time.
    t_c: float = np.pi/(6*omega)
    Omega_after: float = 1.0
    omega_after: float = 0.0
    J_after: float = 1.0

    t_min: float = 0.0
    t_max: float = np.pi/(2*omega)
    n_steps: int = 401

    central_theta_rad: float = np.pi / 2.0
    central_phi_rad: float = 0.0
    bath_theta_rad: float = 0
    bath_phi_rad: float = 0.0

    ramsey_Omega: float = 0.0
    ramsey_omega: float = 0.0
    ramsey_central_theta_rad: float = np.pi
    ramsey_central_phi_rad: float = 0.0
    ramsey_bath_theta_rad: float = np.pi / 2.0
    ramsey_bath_phi_rad: float = 0.0

    qfi_tol: float = 1e-12
    classical_fisher_variance_floor: float = 1e-12

    figure_width_in: float = 16.0
    figure_height_in: float = 15.0
    figure_dpi: int = 200
    figure_format: str = "png"
    show_figure: bool = True


@dataclass(frozen=True, slots=True)
class Protocol:
    """Two-stage Hamiltonian parameters and initial-state angles.

    The first stage applies for ``t <= switch_time`` and the second after it.
    An unswitched protocol simply repeats its first-stage values.
    """

    name: str
    Omega: float
    omega: float
    J: float
    Omega_after: float
    omega_after: float
    J_after: float
    switch_time: float
    central_theta_rad: float
    central_phi_rad: float
    bath_theta_rad: float
    bath_phi_rad: float


def validate_config(cfg: SimulationConfig) -> None:
    """Fail early when a configuration cannot produce a meaningful plot."""
    if cfg.N < 1:
        raise ValueError("N must be a positive integer")
    if not all(
        np.isfinite(value)
        for value in (
            cfg.Omega,
            cfg.omega,
            cfg.J_nominal,
            cfg.dJ,
            cfg.gamma,
            cfg.t_c,
            cfg.Omega_after,
            cfg.omega_after,
            cfg.J_after,
            cfg.t_min,
            cfg.t_max,
            cfg.central_theta_rad,
            cfg.central_phi_rad,
            cfg.bath_theta_rad,
            cfg.bath_phi_rad,
            cfg.ramsey_Omega,
            cfg.ramsey_omega,
            cfg.ramsey_central_theta_rad,
            cfg.ramsey_central_phi_rad,
            cfg.ramsey_bath_theta_rad,
            cfg.ramsey_bath_phi_rad,
            cfg.qfi_tol,
            cfg.classical_fisher_variance_floor,
            cfg.figure_width_in,
            cfg.figure_height_in,
        )
    ):
        raise ValueError("all floating-point configuration values must be finite")
    if cfg.dJ <= 0.0:
        raise ValueError("dJ must be positive")
    if cfg.J_nominal == 0.0:
        raise ValueError(
            "J_nominal must be nonzero: it is the reference coupling that "
            "defines the estimated parameter and the stage-2 scaling"
        )
    if cfg.gamma < 0.0:
        raise ValueError("gamma must be non-negative")
    if cfg.t_c < 0.0:
        raise ValueError("t_c must be non-negative")
    if cfg.t_min < 0.0:
        raise ValueError("t_min must be non-negative")
    if cfg.t_max <= cfg.t_min:
        raise ValueError("t_max must be greater than t_min")
    if cfg.n_steps < 2:
        raise ValueError("n_steps must be at least 2")
    if cfg.qfi_tol <= 0.0:
        raise ValueError("qfi_tol must be positive")
    if cfg.classical_fisher_variance_floor <= 0.0:
        raise ValueError("classical_fisher_variance_floor must be positive")
    if cfg.figure_width_in <= 0.0 or cfg.figure_height_in <= 0.0:
        raise ValueError("figure dimensions must be positive")
    if cfg.figure_dpi <= 0:
        raise ValueError("figure_dpi must be positive")
    if not cfg.figure_format or cfg.figure_format.startswith("."):
        raise ValueError("figure_format must be an extension without a leading dot")
    if re.search(r"[^A-Za-z0-9]", cfg.figure_format):
        raise ValueError("figure_format must contain only letters and digits")


def time_grid(cfg: SimulationConfig) -> np.ndarray:
    """Return the uniformly sampled interrogation-time grid."""
    return np.linspace(cfg.t_min, cfg.t_max, cfg.n_steps)


def driven_protocol(cfg: SimulationConfig) -> Protocol:
    """Return the switched driven protocol encoded by ``cfg``."""
    return Protocol(
        name="Switched driven",
        Omega=cfg.Omega,
        omega=cfg.omega,
        J=cfg.J_nominal,
        Omega_after=cfg.Omega_after,
        omega_after=cfg.omega_after,
        J_after=cfg.J_after,
        switch_time=cfg.t_c,
        central_theta_rad=cfg.central_theta_rad,
        central_phi_rad=cfg.central_phi_rad,
        bath_theta_rad=cfg.bath_theta_rad,
        bath_phi_rad=cfg.bath_phi_rad,
    )


def ramsey_protocol(cfg: SimulationConfig) -> Protocol:
    """Return the unswitched naive Ramsey protocol encoded by ``cfg``."""
    return Protocol(
        name="Naive Ramsey",
        Omega=cfg.ramsey_Omega,
        omega=cfg.ramsey_omega,
        J=cfg.J_nominal,
        Omega_after=cfg.ramsey_Omega,
        omega_after=cfg.ramsey_omega,
        J_after=cfg.J_nominal,
        switch_time=cfg.t_c,
        central_theta_rad=cfg.ramsey_central_theta_rad,
        central_phi_rad=cfg.ramsey_central_phi_rad,
        bath_theta_rad=cfg.ramsey_bath_theta_rad,
        bath_phi_rad=cfg.ramsey_bath_phi_rad,
    )


def build_initial_state(cfg: SimulationConfig, protocol: Protocol) -> qt.Qobj:
    """Return one protocol's central/bath spin-coherent product state."""
    central_ket = central_spin_state(
        theta=protocol.central_theta_rad,
        phi=protocol.central_phi_rad,
    )
    bath_vector = coherent_bath_state(
        cfg.N,
        theta=protocol.bath_theta_rad,
        phi=protocol.bath_phi_rad,
    )
    bath_ket = qt.Qobj(bath_vector, dims=[[cfg.N + 1], [1]])
    return qt.tensor(central_ket, bath_ket)


def stage_hamiltonians(
    cfg: SimulationConfig,
    protocol: Protocol,
    J_offset: float,
) -> tuple[qt.Qobj, qt.Qobj]:
    """Return the before/after-``t_c`` Hamiltonians for a perturbed coupling.

    The unknown is the physical coupling ``J``, which the protocol applies with
    a stage-dependent strength: ``J`` itself before ``t_c`` and
    ``J * J_after / J_nominal`` after.  Shifting the first-stage coupling by
    ``J_offset`` therefore rescales both stages by ``1 + J_offset / J_nominal``,
    so ``dH/dJ = (J_stage / J_nominal) * sigma_z S_z``.  Switching the coupling
    off (``J_after = 0``) removes all sensitivity to ``J`` after ``t_c``.
    """
    scale = 1.0 + J_offset / protocol.J
    first = build_hamiltonian(
        Omega_0=protocol.Omega,
        omega=protocol.omega,
        J=protocol.J * scale,
        N=cfg.N,
    )
    second = build_hamiltonian(
        Omega_0=protocol.Omega_after,
        omega=protocol.omega_after,
        J=protocol.J_after * scale,
        N=cfg.N,
    )
    return first, second


def spectral_propagate(
    hamiltonian: np.ndarray,
    state: np.ndarray,
    durations: np.ndarray,
) -> np.ndarray:
    """Return ``exp(-i H d)|state>`` for every duration ``d``, one per row."""
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    amplitudes = eigenvectors.conj().T @ state
    phases = np.exp(-1j * np.outer(eigenvalues, durations))
    return (eigenvectors @ (amplitudes[:, None] * phases)).T


# The QFI differentiates solver output over a small ``dJ``, which amplifies ODE
# error roughly by ``1 / dJ``; QuTiP's default tolerances are too loose for it.
MESOLVE_OPTIONS = {"atol": 1e-12, "rtol": 1e-10}


def lindblad_propagate(
    hamiltonian: qt.Qobj,
    initial_state: qt.Qobj,
    durations: np.ndarray,
    collapse_operators: list[qt.Qobj],
) -> list[qt.Qobj]:
    """Return density matrices after each non-negative, increasing duration."""
    if len(durations) == 0:
        return []
    initial_state = qt.ket2dm(initial_state) if initial_state.isket else initial_state
    grid = np.unique(np.concatenate(([0.0], durations)))
    if len(grid) == 1:
        return [initial_state] * len(durations)
    result = qt.mesolve(
        hamiltonian,
        initial_state,
        grid,
        c_ops=collapse_operators,
        e_ops=[],
        options=MESOLVE_OPTIONS,
    )
    return [result.states[index] for index in np.searchsorted(grid, durations)]


def evolve_states(
    cfg: SimulationConfig,
    J_offset: float,
    times: np.ndarray,
    protocol: Protocol,
) -> np.ndarray:
    """Return pure-state vectors at zero gamma, otherwise density matrices.

    Samples with ``t <= t_c`` evolve under the first-stage Hamiltonian from the
    initial state; later samples evolve under the second-stage Hamiltonian from
    the exact state at ``t_c``.
    """
    first_hamiltonian, second_hamiltonian = stage_hamiltonians(
        cfg,
        protocol,
        J_offset,
    )
    initial_state = build_initial_state(cfg, protocol)
    is_first_stage = times <= protocol.switch_time
    n_first = int(np.count_nonzero(is_first_stage))
    second_durations = times[~is_first_stage] - protocol.switch_time
    # Propagate to t_c only when samples follow it; a switch beyond the last
    # sample would otherwise integrate the master equation out to t_c for nothing.
    first_durations = times[is_first_stage]
    if len(second_durations):
        first_durations = np.append(first_durations, protocol.switch_time)

    if cfg.gamma == 0.0:
        first = spectral_propagate(
            first_hamiltonian.full(),
            initial_state.full().ravel(),
            first_durations,
        )
        if not len(second_durations):
            return first
        second = spectral_propagate(
            second_hamiltonian.full(),
            first[-1],
            second_durations,
        )
        return np.concatenate((first[:n_first], second))

    collapse_operators = [
        np.sqrt(cfg.gamma) * build_spin_operators(cfg.N)["sz_s"]
    ]
    first = lindblad_propagate(
        first_hamiltonian,
        initial_state,
        first_durations,
        collapse_operators,
    )
    if not len(second_durations):
        return np.asarray([state.full() for state in first])
    second = lindblad_propagate(
        second_hamiltonian,
        first[-1],
        second_durations,
        collapse_operators,
    )
    return np.asarray([state.full() for state in first[:n_first] + second])


def protocol_fisher_information_trajectories(
    cfg: SimulationConfig,
    times: np.ndarray,
    protocol: Protocol,
    classical_components: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute one protocol's quantum and moment-based classical FI."""
    states_plus = evolve_states(cfg, cfg.dJ, times, protocol)
    states_minus = evolve_states(cfg, -cfg.dJ, times, protocol)
    qfi = {
        subsystem: np.empty(len(times), dtype=float)
        for subsystem in ("global", "bath", "central")
    }
    density_attributes = {
        "global": "global_state",
        "bath": "bath",
        "central": "central",
    }
    bath_operators = build_bath_operators(cfg.N)
    available_observables = {
        "Sx": bath_operators["Jx"],
        "Sy": bath_operators["Jy"],
        "Sz": bath_operators["Jz"],
    }
    unknown_components = set(classical_components) - set(available_observables)
    if unknown_components:
        names = ", ".join(sorted(unknown_components))
        raise ValueError(f"unknown classical observable components: {names}")
    classical_observables = {
        component: available_observables[component]
        for component in classical_components
    }
    classical_fisher = {
        component: np.empty(len(times), dtype=float)
        for component in classical_observables
    }

    for index, (state_plus, state_minus) in enumerate(
        zip(states_plus, states_minus)
    ):
        plus = density_matrices(state_plus, cfg.N)
        minus = density_matrices(state_minus, cfg.N)
        for subsystem in qfi:
            density_attribute = density_attributes[subsystem]
            rho_plus = getattr(plus, density_attribute)
            rho_minus = getattr(minus, density_attribute)
            rho = 0.5 * (rho_plus + rho_minus)
            drho = (rho_plus - rho_minus) / (2.0 * cfg.dJ)
            qfi[subsystem][index] = qfi_vectorized(
                rho,
                drho,
                tol=cfg.qfi_tol,
            )
        rho_bath = 0.5 * (plus.bath + minus.bath)
        drho_bath = (plus.bath - minus.bath) / (2.0 * cfg.dJ)
        for component, observable in classical_observables.items():
            classical_fisher[component][index] = observable_moment_fisher(
                rho_bath,
                drho_bath,
                observable,
                var_floor=cfg.classical_fisher_variance_floor,
            )
    return qfi, classical_fisher


def fisher_information_trajectories(
    cfg: SimulationConfig,
    times: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute switched-protocol QFI and spin-observable classical FI."""
    qfi, classical_fisher = protocol_fisher_information_trajectories(
        cfg,
        times,
        driven_protocol(cfg),
        ("Sx", "Sz", "Sy"),
    )
    classical_fisher["Sz+Sy"] = (
        classical_fisher["Sz"] + classical_fisher["Sy"]
    )
    return qfi, classical_fisher


def central_population_trajectories(
    cfg: SimulationConfig,
    times: np.ndarray,
    protocol: Protocol,
) -> dict[str, np.ndarray]:
    """Compute nominal central-spin Z-basis populations ``|a|^2``, ``|b|^2``.

    ``a`` and ``b`` multiply ``|0>`` and ``|1>``.  The populations are the
    diagonal of the reduced central-spin density matrix, so they remain
    well defined when the central spin is entangled with the bath or dephased.
    """
    states = evolve_states(cfg, 0.0, times, protocol)
    populations = {
        "|a|^2": np.empty(len(times), dtype=float),
        "|b|^2": np.empty(len(times), dtype=float),
    }
    for index, state in enumerate(states):
        rho_central = density_matrices(state, cfg.N).central
        populations["|a|^2"][index] = float(np.real(rho_central[0, 0]))
        populations["|b|^2"][index] = float(np.real(rho_central[1, 1]))
    return populations


def central_population_derivative_trajectory(
    cfg: SimulationConfig,
    times: np.ndarray,
    protocol: Protocol,
) -> np.ndarray:
    """Compute ``d|a|^2/dJ`` by the same centered difference used for the QFI.

    Normalization gives ``d|b|^2/dJ = -d|a|^2/dJ``.  The squared derivative
    divided by ``|a|^2 |b|^2`` is the classical Fisher information of a
    central-spin Z-basis measurement.
    """
    states_plus = evolve_states(cfg, cfg.dJ, times, protocol)
    states_minus = evolve_states(cfg, -cfg.dJ, times, protocol)
    derivative = np.empty(len(times), dtype=float)
    for index, (state_plus, state_minus) in enumerate(
        zip(states_plus, states_minus)
    ):
        population_plus = density_matrices(state_plus, cfg.N).central[0, 0]
        population_minus = density_matrices(state_minus, cfg.N).central[0, 0]
        derivative[index] = float(
            np.real(population_plus - population_minus) / (2.0 * cfg.dJ)
        )
    return derivative


def central_spin_expectation_trajectories(
    cfg: SimulationConfig,
    times: np.ndarray,
    protocol: Protocol,
) -> dict[str, np.ndarray]:
    """Compute nominal central-spin Pauli expectations <X>, <Y>, <Z>."""
    states = evolve_states(cfg, 0.0, times, protocol)
    paulis = {
        "X": qt.sigmax().full(),
        "Y": qt.sigmay().full(),
        "Z": qt.sigmaz().full(),
    }
    expectations = {
        name: np.empty(len(times), dtype=float) for name in paulis
    }
    for index, state in enumerate(states):
        rho_central = density_matrices(state, cfg.N).central
        for name, operator in paulis.items():
            expectations[name][index] = float(
                np.real(np.trace(rho_central @ operator))
            )
    return expectations


def parameter_tags(cfg: SimulationConfig) -> str:
    """Encode every configuration field in compact, stable filename tags."""
    encoded_fields = {
        "N",
        "Omega",
        "omega",
        "J_nominal",
        "dJ",
        "gamma",
        "t_c",
        "Omega_after",
        "omega_after",
        "J_after",
        "t_min",
        "t_max",
        "n_steps",
        "central_theta_rad",
        "central_phi_rad",
        "bath_theta_rad",
        "bath_phi_rad",
        "ramsey_Omega",
        "ramsey_omega",
        "ramsey_central_theta_rad",
        "ramsey_central_phi_rad",
        "ramsey_bath_theta_rad",
        "ramsey_bath_phi_rad",
        "qfi_tol",
        "classical_fisher_variance_floor",
        "figure_width_in",
        "figure_height_in",
        "figure_dpi",
        "figure_format",
        "show_figure",
    }
    config_fields = {field.name for field in fields(cfg)}
    if encoded_fields != config_fields:
        missing = sorted(config_fields - encoded_fields)
        extra = sorted(encoded_fields - config_fields)
        raise RuntimeError(
            f"filename-tag field mismatch; missing={missing}, extra={extra}"
        )

    tags = (
        f"N={cfg.N}",
        f"gamma={format_number(cfg.gamma)}",
        (
            f"D1=Om{format_number(cfg.Omega)}-om{format_number(cfg.omega)}-"
            f"J{format_number(cfg.J_nominal)}"
        ),
        f"tsw={format_number(cfg.t_c)}",
        (
            f"D2=Om{format_number(cfg.Omega_after)}-"
            f"om{format_number(cfg.omega_after)}-"
            f"J{format_number(cfg.J_after)}"
        ),
        (
            f"S=tc{format_angle(cfg.central_theta_rad)}-"
            f"pc{format_angle(cfg.central_phi_rad)}-"
            f"tb{format_angle(cfg.bath_theta_rad)}-"
            f"pb{format_angle(cfg.bath_phi_rad)}"
        ),
        (
            f"R=Om{format_number(cfg.ramsey_Omega)}-"
            f"om{format_number(cfg.ramsey_omega)}-"
            f"tc{format_angle(cfg.ramsey_central_theta_rad)}-"
            f"pc{format_angle(cfg.ramsey_central_phi_rad)}-"
            f"tb{format_angle(cfg.ramsey_bath_theta_rad)}-"
            f"pb{format_angle(cfg.ramsey_bath_phi_rad)}"
        ),
        f"dJ{format_number(cfg.dJ)}",
        (
            f"t={format_number(cfg.t_min)}-"
            f"{format_number(cfg.t_max)}-n{cfg.n_steps}"
        ),
        (
            f"tol={format_number(cfg.qfi_tol)}-"
            f"vf{format_number(cfg.classical_fisher_variance_floor)}"
        ),
        (
            f"fig={format_number(cfg.figure_width_in)}x"
            f"{format_number(cfg.figure_height_in)}-dpi{cfg.figure_dpi}-"
            f"{cfg.figure_format}-show{int(cfg.show_figure)}"
        ),
    )
    return "__".join(sanitize_tag(tag) for tag in tags)


def output_path(cfg: SimulationConfig) -> Path:
    """Return the parameter-rich filename passed to the shared plot saver."""
    return Path(
        f"switched-vs-ramsey__{parameter_tags(cfg)}.{cfg.figure_format.lower()}"
    )


def plot_trajectories(
    times: np.ndarray,
    qfi: dict[str, np.ndarray],
    classical_fisher: dict[str, np.ndarray],
    populations: dict[str, np.ndarray],
    population_derivative: np.ndarray,
    ramsey_qfi: dict[str, np.ndarray],
    ramsey_classical_fisher: dict[str, np.ndarray],
    ramsey_populations: dict[str, np.ndarray],
    ramsey_population_derivative: np.ndarray,
    central_expectations: dict[str, np.ndarray],
    ramsey_central_expectations: dict[str, np.ndarray],
    cfg: SimulationConfig,
) -> PlotRecord:
    """Plot switched trajectories beside the naive Ramsey comparison."""
    figure = plt.figure(figsize=(cfg.figure_width_in, cfg.figure_height_in))
    grid = figure.add_gridspec(5, 2, hspace=0.22, wspace=0.28)
    rate_axis = figure.add_subplot(grid[0, 0])
    classical_axis = figure.add_subplot(grid[1, 0], sharex=rate_axis)
    spin_axis = figure.add_subplot(grid[2, 0], sharex=rate_axis)
    derivative_axis = figure.add_subplot(grid[3, 0], sharex=rate_axis)
    central_axis = figure.add_subplot(grid[4, 0], sharex=rate_axis)
    ramsey_information_axis = figure.add_subplot(grid[:2, 1])
    ramsey_spin_axis = figure.add_subplot(
        grid[2, 1],
        sharex=ramsey_information_axis,
    )
    # Share y with the switched panel: the Ramsey derivative is exactly zero
    # (H commutes with sigma_z), and an autoscaled axis would blow up rounding
    # noise (~1e-46) into an apparent signal.
    ramsey_derivative_axis = figure.add_subplot(
        grid[3, 1],
        sharex=ramsey_information_axis,
        sharey=derivative_axis,
    )
    ramsey_central_axis = figure.add_subplot(
        grid[4, 1],
        sharex=ramsey_information_axis,
    )

    subsystem_labels = {
        "global": r"$F_Q^{\mathrm{global}}$",
        "bath": r"$F_Q^{\mathrm{bath}}$",
        "central": r"$F_Q^{\mathrm{central}}$",
    }
    for subsystem, label in subsystem_labels.items():
        qfi_per_time = np.divide(
            qfi[subsystem],
            times,
            out=np.full_like(qfi[subsystem], np.nan),
            where=times > 0.0,
        )
        rate_axis.plot(
            times,
            qfi_per_time,
            linewidth=2.0,
            label=rf"{label[:-1]}/t$",
        )

    rate_axis.set_title(
        rf"Switched at $t_c={cfg.t_c:g}$: "
        rf"$(\Omega,\omega,J)=({cfg.Omega:g},{cfg.omega:g},{cfg.J_nominal:g})"
        rf"\to({cfg.Omega_after:g},{cfg.omega_after:g},{cfg.J_after:g})$"
    )
    rate_axis.set_ylabel(r"QFI rate $F_Q(t)/t$")
    rate_axis.grid(True, linestyle=":", alpha=0.8)
    rate_axis.legend()

    classical_axis.plot(
        times,
        classical_fisher["Sx"],
        linewidth=2.0,
        label=r"$F_C[\langle S_x\rangle]$",
    )
    classical_axis.plot(
        times,
        classical_fisher["Sz"],
        linewidth=2.0,
        label=r"$F_C[\langle S_z\rangle]$",
    )
    classical_axis.plot(
        times,
        classical_fisher["Sy"],
        linewidth=2.0,
        label=r"$F_C[\langle S_y\rangle]$",
    )
    classical_axis.plot(
        times,
        classical_fisher["Sz+Sy"],
        linewidth=2.0,
        label=(
            r"$F_C[\langle S_z\rangle]+F_C[\langle S_y\rangle]$"
            " (separate runs)"
        ),
    )
    classical_axis.set_ylabel("Classical Fisher information")
    classical_axis.grid(True, linestyle=":", alpha=0.8)
    classical_axis.legend()

    for name, values in populations.items():
        spin_axis.plot(
            times,
            values,
            linewidth=1.8,
            label=rf"${name}$",
        )
    spin_axis.set_ylabel("Central-spin population")
    spin_axis.grid(True, linestyle=":", alpha=0.8)
    spin_axis.legend()

    derivative_axis.plot(
        times,
        population_derivative,
        linewidth=1.8,
        color="tab:purple",
        label=r"$\partial_J |a|^2 = -\partial_J |b|^2$",
    )
    derivative_axis.set_ylabel(r"Population derivative $\partial_J|a|^2$")
    derivative_axis.grid(True, linestyle=":", alpha=0.8)
    derivative_axis.legend()

    for name, values in central_expectations.items():
        central_axis.plot(
            times,
            values,
            linewidth=1.8,
            label=rf"$\langle {name}\rangle$",
        )
    central_axis.set_xlabel(r"Interrogation time $t$")
    central_axis.set_ylabel("Central-spin expectation")
    central_axis.grid(True, linestyle=":", alpha=0.8)
    central_axis.legend()

    for axis in (
        rate_axis,
        classical_axis,
        spin_axis,
        derivative_axis,
        central_axis,
    ):
        axis.axvline(
            cfg.t_c,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.6,
        )

    def per_time(values: np.ndarray) -> np.ndarray:
        return np.divide(
            values,
            times,
            out=np.full_like(values, np.nan),
            where=times > 0.0,
        )

    ramsey_information_axis.plot(
        times,
        per_time(ramsey_qfi["bath"]),
        linewidth=2.0,
        label=r"$F_Q^{\mathrm{bath}}/t$",
    )
    ramsey_information_axis.plot(
        times,
        per_time(ramsey_classical_fisher["Sx"]),
        linewidth=2.0,
        label=r"$F_C[\langle S_x\rangle]/t$",
    )
    ramsey_information_axis.plot(
        times,
        per_time(ramsey_classical_fisher["Sy"]),
        linewidth=2.0,
        label=r"$F_C[\langle S_y\rangle]/t$",
    )
    ramsey_information_axis.set_ylabel(r"Fisher information rate $F(t)/t$")
    ramsey_information_axis.set_title(
        "Naive Ramsey (no switch): "
        rf"$\Omega={cfg.ramsey_Omega:g}$, $\omega={cfg.ramsey_omega:g}$, "
        r"$|1\rangle_c|+\rangle_b^{\otimes N}$"
    )
    ramsey_information_axis.grid(True, linestyle=":", alpha=0.8)
    ramsey_information_axis.legend()

    for name, values in ramsey_populations.items():
        ramsey_spin_axis.plot(
            times,
            values,
            linewidth=2.0,
            label=rf"${name}$",
        )
    ramsey_spin_axis.set_ylabel("Central-spin population")
    ramsey_spin_axis.grid(True, linestyle=":", alpha=0.8)
    ramsey_spin_axis.legend()

    ramsey_derivative_axis.plot(
        times,
        ramsey_population_derivative,
        linewidth=2.0,
        color="tab:purple",
        label=r"$\partial_J |a|^2 = -\partial_J |b|^2$",
    )
    ramsey_derivative_axis.set_ylabel(r"Population derivative $\partial_J|a|^2$")
    ramsey_derivative_axis.grid(True, linestyle=":", alpha=0.8)
    ramsey_derivative_axis.legend()

    for name, values in ramsey_central_expectations.items():
        ramsey_central_axis.plot(
            times,
            values,
            linewidth=2.0,
            label=rf"$\langle {name}\rangle$",
        )
    ramsey_central_axis.set_xlabel(r"Interrogation time $t$")
    ramsey_central_axis.set_ylabel("Central-spin expectation")
    ramsey_central_axis.grid(True, linestyle=":", alpha=0.8)
    ramsey_central_axis.legend()

    figure.suptitle(
        rf"$N={cfg.N}$, $\gamma={cfg.gamma:g}$, "
        rf"$\theta_c={cfg.central_theta_rad:.3g}$, "
        rf"$\theta_b={cfg.bath_theta_rad:.3g}$"
    )
    figure.subplots_adjust(top=0.93, bottom=0.07, left=0.07, right=0.98)

    path = output_path(cfg)
    # Every panel trace becomes its own explorer series, prefixed by the
    # protocol it belongs to so the switched and Ramsey runs stay distinguishable.
    data = {}
    for prefix, curves in (
        ("switched", qfi),
        ("Ramsey", ramsey_qfi),
    ):
        for subsystem, values in curves.items():
            data[f"{prefix} F_Q [{subsystem}]"] = (times, values)
    for prefix, curves in (
        ("switched", classical_fisher),
        ("Ramsey", ramsey_classical_fisher),
    ):
        for observable, values in curves.items():
            data[f"{prefix} F_C [{observable}]"] = (times, values)
    for prefix, curves in (
        ("switched", populations),
        ("Ramsey", ramsey_populations),
    ):
        for population, values in curves.items():
            data[f"{prefix} central {population}"] = (times, values)
    data["switched central d/dJ |a|^2"] = (times, population_derivative)
    data["Ramsey central d/dJ |a|^2"] = (times, ramsey_population_derivative)
    for prefix, curves in (
        ("switched", central_expectations),
        ("Ramsey", ramsey_central_expectations),
    ):
        for observable, values in curves.items():
            data[f"{prefix} central <{observable}>"] = (times, values)

    path = save_plot(
        figure,
        system="central_spin",
        plot_type="switched_vs_ramsey_vs_time",
        params=asdict(cfg),
        data=data,
        name=path.stem,
        xlabel=r"Interrogation time $t$",
        ylabel="Fisher information and central-spin observables",
        xunit="1/J",
        script_path=__file__,
        dpi=cfg.figure_dpi,
        bbox_inches="tight",
    )
    if cfg.show_figure:
        plt.show()
    plt.close(figure)
    return path


def parse_config(argv: list[str] | None = None) -> SimulationConfig:
    """Parse command-line overrides into the typed configuration."""
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=defaults.N)
    parser.add_argument("--Omega", type=float, default=defaults.Omega)
    parser.add_argument("--omega", type=float, default=defaults.omega)
    parser.add_argument("--J", dest="J_nominal", type=float, default=defaults.J_nominal)
    parser.add_argument("--dJ", type=float, default=defaults.dJ)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--t-c", dest="t_c", type=float, default=defaults.t_c)
    parser.add_argument(
        "--Omega-after",
        dest="Omega_after",
        type=float,
        default=defaults.Omega_after,
    )
    parser.add_argument(
        "--omega-after",
        dest="omega_after",
        type=float,
        default=defaults.omega_after,
    )
    parser.add_argument(
        "--J-after",
        dest="J_after",
        type=float,
        default=defaults.J_after,
    )
    parser.add_argument("--t-min", type=float, default=defaults.t_min)
    parser.add_argument("--t-max", type=float, default=defaults.t_max)
    parser.add_argument("--n-steps", type=int, default=defaults.n_steps)
    parser.add_argument(
        "--central-theta-rad",
        type=float,
        default=defaults.central_theta_rad,
    )
    parser.add_argument(
        "--central-phi-rad",
        type=float,
        default=defaults.central_phi_rad,
    )
    parser.add_argument(
        "--bath-theta-rad",
        type=float,
        default=defaults.bath_theta_rad,
    )
    parser.add_argument(
        "--bath-phi-rad",
        type=float,
        default=defaults.bath_phi_rad,
    )
    parser.add_argument(
        "--ramsey-Omega",
        dest="ramsey_Omega",
        type=float,
        default=defaults.ramsey_Omega,
    )
    parser.add_argument(
        "--ramsey-omega",
        type=float,
        default=defaults.ramsey_omega,
    )
    parser.add_argument(
        "--ramsey-central-theta-rad",
        type=float,
        default=defaults.ramsey_central_theta_rad,
    )
    parser.add_argument(
        "--ramsey-central-phi-rad",
        type=float,
        default=defaults.ramsey_central_phi_rad,
    )
    parser.add_argument(
        "--ramsey-bath-theta-rad",
        type=float,
        default=defaults.ramsey_bath_theta_rad,
    )
    parser.add_argument(
        "--ramsey-bath-phi-rad",
        type=float,
        default=defaults.ramsey_bath_phi_rad,
    )
    parser.add_argument("--qfi-tol", type=float, default=defaults.qfi_tol)
    parser.add_argument(
        "--classical-fisher-variance-floor",
        type=float,
        default=defaults.classical_fisher_variance_floor,
    )
    parser.add_argument("--figure-width-in", type=float, default=defaults.figure_width_in)
    parser.add_argument(
        "--figure-height-in",
        type=float,
        default=defaults.figure_height_in,
    )
    parser.add_argument("--figure-dpi", type=int, default=defaults.figure_dpi)
    parser.add_argument("--figure-format", default=defaults.figure_format)
    parser.add_argument(
        "--show",
        dest="show_figure",
        action=argparse.BooleanOptionalAction,
        default=defaults.show_figure,
    )
    return SimulationConfig(**vars(parser.parse_args(argv)))


def print_summary(
    times: np.ndarray,
    qfi: dict[str, np.ndarray],
    classical_fisher: dict[str, np.ndarray],
    ramsey_qfi: dict[str, np.ndarray],
    ramsey_classical_fisher: dict[str, np.ndarray],
    path: PlotRecord,
    cfg: SimulationConfig,
) -> None:
    """Print numerical maxima and the output location."""
    print(
        f"Switch at t_c={cfg.t_c:g}: "
        f"(Omega, omega, J) = ({cfg.Omega:g}, {cfg.omega:g}, {cfg.J_nominal:g}) -> "
        f"({cfg.Omega_after:g}, {cfg.omega_after:g}, {cfg.J_after:g})"
    )
    for subsystem in ("global", "bath", "central"):
        maximum_index = int(np.argmax(qfi[subsystem]))
        print(
            f"Maximum {subsystem} QFI: {qfi[subsystem][maximum_index]:.6e} "
            f"at t={times[maximum_index]:.6g}"
        )
    for component in ("Sx", "Sz", "Sy", "Sz+Sy"):
        maximum_index = int(np.argmax(classical_fisher[component]))
        if component == "Sz+Sy":
            measurement_label = "additive <Sz> + <Sy>"
        else:
            measurement_label = f"<{component}>"
        print(
            f"Maximum {measurement_label} classical FI: "
            f"{classical_fisher[component][maximum_index]:.6e} "
            f"at t={times[maximum_index]:.6g}"
        )
    ramsey_information = {
        "bath QFI": ramsey_qfi["bath"],
        "<Sx> classical FI": ramsey_classical_fisher["Sx"],
        "<Sy> classical FI": ramsey_classical_fisher["Sy"],
    }
    for label, values in ramsey_information.items():
        maximum_index = int(np.argmax(values))
        print(
            f"Maximum Ramsey {label}: {values[maximum_index]:.6e} "
            f"at t={times[maximum_index]:.6g}"
        )
    print(f"Saved plot to {path}")


def main(argv: list[str] | None = None) -> PlotRecord:
    """Run the configured analysis, save its plot, and return its record."""
    cfg = parse_config(argv)
    validate_config(cfg)
    times = time_grid(cfg)
    driven = driven_protocol(cfg)
    ramsey = ramsey_protocol(cfg)
    qfi, classical_fisher = fisher_information_trajectories(cfg, times)
    populations = central_population_trajectories(cfg, times, driven)
    population_derivative = central_population_derivative_trajectory(
        cfg,
        times,
        driven,
    )
    ramsey_qfi, ramsey_classical_fisher = (
        protocol_fisher_information_trajectories(
            cfg,
            times,
            ramsey,
            ("Sx", "Sy"),
        )
    )
    ramsey_populations = central_population_trajectories(cfg, times, ramsey)
    ramsey_population_derivative = central_population_derivative_trajectory(
        cfg,
        times,
        ramsey,
    )
    central_expectations = central_spin_expectation_trajectories(
        cfg,
        times,
        driven,
    )
    ramsey_central_expectations = central_spin_expectation_trajectories(
        cfg,
        times,
        ramsey,
    )
    path = plot_trajectories(
        times,
        qfi,
        classical_fisher,
        populations,
        population_derivative,
        ramsey_qfi,
        ramsey_classical_fisher,
        ramsey_populations,
        ramsey_population_derivative,
        central_expectations,
        ramsey_central_expectations,
        cfg,
    )
    print_summary(
        times,
        qfi,
        classical_fisher,
        ramsey_qfi,
        ramsey_classical_fisher,
        path,
        cfg,
    )
    return path


if __name__ == "__main__":
    main()
