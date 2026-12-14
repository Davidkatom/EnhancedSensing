"""Generate -> mix -> transfer sensing protocol versus time.

The interaction is ``J sigma_z S_z`` with ``S_i = 2 * jmat(N / 2, i)``, the
central spin (target) may dephase with ``L = sqrt(gamma) * sigma_z`` throughout,
and only the collective probe bath is read out.  The protocol has three stages:

1. Generation, ``0 <= t <= t_1``: drives off, ``H = J sigma_z S_z``.  With the
   probes polarized along ``S_z`` (``|0>^N``) there is no branching, so the
   target accumulates the collective relative phase ``2 N J t`` and, for a pure
   ``|+>`` target, ``F_Q^T = 4 N^2 t^2``.
2. Mixing: turn the phase into target populations and bring the probes to the
   equator.  Two mixers are available (``mixer``):

   * ``"pulse"``: ``H = Lambda (sigma_x + S_x) + J sigma_z S_z`` for
     ``tau = pi / (4 Lambda)``, a ``pi/2`` pulse on the target and a ``pi/2``
     rotation of every probe to ``|-y>^N``.  It must overpower the collective
     field ``N J sigma_z`` the target feels, so it needs ``Lambda >> N J``.
     ``ideal_pulses`` replaces it by the instantaneous, ``J``-independent
     unitary.
   * ``"lz_sweep"``: ``H = Omega sigma_x + omega S_x + J sigma_z S_z`` for
     ``sweep_duration_factor * t_c`` with ``t_c = pi / (4 omega)``.  The probe
     drive sweeps the probes through the equator, so the collective field
     ``N J cos(2 omega t)`` on the target crosses zero at ``t_c``, where a weak
     target drive acts as a Landau-Zener beam splitter.  Balanced passage
     (``P_LZ = 1/2``) needs ``Omega = sqrt(2 ln2 N J_0 omega / pi)``, which is
     the default.  Running the sweep somewhat past ``t_c`` (factor ~1.15-1.5)
     completes the passage.  Simple ``S_x`` readout additionally needs the sweep
     to outrun branching, ``N J^2 / omega^2 << 1``.

3. Transfer, ``0 <= s <= transfer_time``: drives off again.  The probes now
   precess by ``+/- J`` depending on the target's ``sigma_z``, so the two
   conditional probe states separate and the population information reaches
   the probes.  For a pure target, ideal pulses, and ``gamma = 0``,

       F_Q^probes ~= 4 N^2 t_1^2 * D_N(s),   D_N(s) = 1 - cos(2 J s)^(2 N).

The target starts in ``p |psi_T><psi_T| + (1 - p) I / 2`` with polarization
``p = target_polarization``; ``p = 0`` is an infinite-temperature target.

Stages 1 and 3 are diagonal in the product ``sigma_z``/``S_z`` basis, including
the dephasing, and are solved exactly element-wise:

    rho_ij(t) = rho_ij exp[-i J (g_i - g_j) t + gamma (z_i z_j - 1) t],

with ``g = sigma_z S_z`` and ``z = sigma_z`` eigenvalues.  The finite mixing
stage (pulse or sweep) is exact unitary evolution at ``gamma = 0`` and a QuTiP
master equation otherwise.
QFI is a centered finite difference in ``J`` around the nominal state.  The
reference is the probe-only Ramsey bound ``4 N t^2``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
from scipy.linalg import expm

try:
    from CRB.crb_core import (
        build_bath_operators,
        build_hamiltonian,
        build_spin_operators,
        central_spin_state,
        coherent_bath_state,
        observable_projective_fisher,
        qfi_vectorized,
    )
    from CRB.plot_qfi_and_spin_vs_time import (
        format_angle,
        format_number,
        sanitize_tag,
    )
    from CRB.smart_save import PlotRecord, save_plot
except ModuleNotFoundError:  # Allow: python CRB/plot_pulsed_protocol_vs_time.py
    from crb_core import (
        build_bath_operators,
        build_hamiltonian,
        build_spin_operators,
        central_spin_state,
        coherent_bath_state,
        observable_projective_fisher,
        qfi_vectorized,
    )
    from plot_qfi_and_spin_vs_time import (
        format_angle,
        format_number,
        sanitize_tag,
    )
    from smart_save import PlotRecord, save_plot


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Physics, stage timing, state, numerical, and visualization parameters."""

    N: int = 15
    J_nominal: float = 1.0
    dJ: float = 1e-4
    gamma: float = 0.0  # Target dephasing in every stage: L = sqrt(gamma) * sigma_z.

    generation_time: float = 0.8  # t_1: drives off, target accumulates phase.
    mixer: str = "pulse"  # "pulse": pi/2 pulses; "lz_sweep": Landau-Zener sweep.
    pulse_strength: float = 20.0  # Lambda: Omega = omega = Lambda during the pulse.
    ideal_pulses: bool = True  # Pulse mixer only: instantaneous J-independent pulses.
    sweep_omega: float = 8.0  # LZ sweep: probe drive omega.
    sweep_Omega: float | None = None  # LZ sweep: target drive; None -> balanced P_LZ = 1/2.
    sweep_duration_factor: float = 1.3  # LZ sweep length in units of t_c = pi/(4 omega).
    transfer_time: float = 0.5  # Stage-3 window shown: drives off.

    n_generation_steps: int = 201
    n_pulse_steps: int = 21
    n_transfer_steps: int = 201

    target_theta_rad: float = np.pi / 2.0
    target_phi_rad: float = 0.0
    target_polarization: float = 1.0  # 1: pure target; 0: infinite temperature.
    bath_theta_rad: float = 0.0
    bath_phi_rad: float = 0.0

    qfi_tol: float = 1e-12
    projective_probability_tol: float = 1e-12

    figure_width_in: float = 11.0
    figure_height_in: float = 14.0
    figure_dpi: int = 200
    figure_format: str = "png"
    show_figure: bool = True


@dataclass(frozen=True, slots=True)
class TimeSamples:
    """Sample times and the matching elapsed time within each stage."""

    times: np.ndarray
    generation: np.ndarray
    pulse: np.ndarray
    transfer: np.ndarray
    pulse_start: float
    transfer_start: float


@dataclass(frozen=True, slots=True)
class ProtocolResult:
    """Fisher information, readout, and target populations versus time."""

    times: np.ndarray
    global_qfi: np.ndarray
    probe_qfi: np.ndarray
    target_qfi: np.ndarray
    readout_fisher: dict[str, np.ndarray]
    population_a: np.ndarray
    population_a_derivative: np.ndarray
    pulse_start: float
    transfer_start: float


# The QFI differentiates solver output over a small ``dJ``, which amplifies ODE
# error roughly by ``1 / dJ``; QuTiP's default tolerances are too loose for it.
MESOLVE_OPTIONS = {"atol": 1e-12, "rtol": 1e-10}
MIXERS = ("pulse", "lz_sweep")


def validate_config(cfg: SimulationConfig) -> None:
    """Fail early when a configuration cannot produce a meaningful plot."""
    if cfg.N < 1:
        raise ValueError("N must be a positive integer")
    finite_values = {
        "J_nominal": cfg.J_nominal,
        "dJ": cfg.dJ,
        "gamma": cfg.gamma,
        "generation_time": cfg.generation_time,
        "pulse_strength": cfg.pulse_strength,
        "sweep_omega": cfg.sweep_omega,
        "sweep_duration_factor": cfg.sweep_duration_factor,
        "transfer_time": cfg.transfer_time,
        "target_theta_rad": cfg.target_theta_rad,
        "target_phi_rad": cfg.target_phi_rad,
        "target_polarization": cfg.target_polarization,
        "bath_theta_rad": cfg.bath_theta_rad,
        "bath_phi_rad": cfg.bath_phi_rad,
        "qfi_tol": cfg.qfi_tol,
        "projective_probability_tol": cfg.projective_probability_tol,
        "figure_width_in": cfg.figure_width_in,
        "figure_height_in": cfg.figure_height_in,
    }
    nonfinite = [name for name, value in finite_values.items() if not np.isfinite(value)]
    if nonfinite:
        raise ValueError(f"configuration values must be finite: {nonfinite}")
    if cfg.dJ <= 0.0:
        raise ValueError("dJ must be positive")
    if cfg.gamma < 0.0:
        raise ValueError("gamma must be non-negative")
    if cfg.generation_time <= 0.0:
        raise ValueError("generation_time must be positive")
    if cfg.transfer_time <= 0.0:
        raise ValueError("transfer_time must be positive")
    if cfg.mixer not in MIXERS:
        raise ValueError(f"mixer must be one of {MIXERS}, got {cfg.mixer!r}")
    if cfg.mixer == "pulse" and not cfg.ideal_pulses and cfg.pulse_strength <= 0.0:
        raise ValueError("pulse_strength must be positive unless ideal_pulses is set")
    if cfg.mixer == "lz_sweep":
        if cfg.sweep_omega <= 0.0:
            raise ValueError("sweep_omega must be positive")
        if cfg.sweep_duration_factor <= 0.0:
            raise ValueError("sweep_duration_factor must be positive")
        if cfg.sweep_Omega is not None and not (
            np.isfinite(cfg.sweep_Omega) and cfg.sweep_Omega >= 0.0
        ):
            raise ValueError("sweep_Omega must be None or a finite non-negative number")
    if not 0.0 <= cfg.target_polarization <= 1.0:
        raise ValueError("target_polarization must lie in [0, 1]")
    if cfg.n_generation_steps < 2 or cfg.n_transfer_steps < 2:
        raise ValueError("n_generation_steps and n_transfer_steps must be at least 2")
    if not uses_ideal_pulses(cfg) and cfg.n_pulse_steps < 2:
        raise ValueError("n_pulse_steps must be at least 2")
    if cfg.qfi_tol <= 0.0 or cfg.projective_probability_tol <= 0.0:
        raise ValueError("qfi_tol and projective_probability_tol must be positive")
    if cfg.figure_width_in <= 0.0 or cfg.figure_height_in <= 0.0:
        raise ValueError("figure dimensions must be positive")
    if cfg.figure_dpi <= 0:
        raise ValueError("figure_dpi must be positive")
    if not cfg.figure_format or cfg.figure_format.startswith("."):
        raise ValueError("figure_format must be an extension without a leading dot")
    if re.search(r"[^A-Za-z0-9]", cfg.figure_format):
        raise ValueError("figure_format must contain only letters and digits")


def uses_ideal_pulses(cfg: SimulationConfig) -> bool:
    """Return whether the mixing stage is the instantaneous ideal pulse."""
    return cfg.mixer == "pulse" and cfg.ideal_pulses


def balanced_sweep_Omega(cfg: SimulationConfig) -> float:
    """Return the target drive for a balanced LZ passage, ``P_LZ = 1/2``.

    From ``P_LZ = exp[-pi Omega^2 / (2 N J_0 omega)]``; it uses the nominal
    coupling because the controls are fixed before ``J`` is known.
    """
    return float(
        np.sqrt(2.0 * np.log(2.0) * cfg.N * cfg.J_nominal * cfg.sweep_omega / np.pi)
    )


def sweep_target_drive(cfg: SimulationConfig) -> float:
    """Return the LZ-sweep target drive: ``sweep_Omega`` or the balanced value."""
    return balanced_sweep_Omega(cfg) if cfg.sweep_Omega is None else cfg.sweep_Omega


def mixing_drives(cfg: SimulationConfig) -> tuple[float, float]:
    """Return the (target Omega, probe omega) drives of the finite mixing stage."""
    if cfg.mixer == "lz_sweep":
        return sweep_target_drive(cfg), cfg.sweep_omega
    return cfg.pulse_strength, cfg.pulse_strength


def mixing_duration(cfg: SimulationConfig) -> float:
    """Return the mixing-stage length: pulse ``pi/(4 Lambda)``, sweep ``f t_c``."""
    if uses_ideal_pulses(cfg):
        return 0.0
    if cfg.mixer == "lz_sweep":
        return cfg.sweep_duration_factor * np.pi / (4.0 * cfg.sweep_omega)
    return np.pi / (4.0 * cfg.pulse_strength)


def time_samples(cfg: SimulationConfig) -> TimeSamples:
    """Sample all three stages without repeating a stage boundary.

    With ideal pulses the pulse takes no time, so ``t_1`` appears twice: once
    just before and once just after the pulse.  ``pulse`` and ``pulse_start``
    refer to the mixing stage, whichever mixer is used.
    """
    t1 = cfg.generation_time
    tau = mixing_duration(cfg)
    generation = np.linspace(0.0, t1, cfg.n_generation_steps)
    if uses_ideal_pulses(cfg):
        pulse = np.empty(0)
        transfer = np.linspace(0.0, cfg.transfer_time, cfg.n_transfer_steps)
    else:
        pulse = np.linspace(0.0, tau, cfg.n_pulse_steps)[1:]
        transfer = np.linspace(0.0, cfg.transfer_time, cfg.n_transfer_steps)[1:]
    times = np.concatenate((generation, t1 + pulse, t1 + tau + transfer))
    return TimeSamples(
        times=times,
        generation=generation,
        pulse=pulse,
        transfer=transfer,
        pulse_start=t1,
        transfer_start=t1 + tau,
    )


def initial_density_matrix(cfg: SimulationConfig) -> np.ndarray:
    """Return the partially polarized target times the coherent probe state."""
    target = central_spin_state(
        theta=cfg.target_theta_rad,
        phi=cfg.target_phi_rad,
    ).full().ravel()
    rho_target = (
        cfg.target_polarization * np.outer(target, target.conj())
        + (1.0 - cfg.target_polarization) * 0.5 * np.eye(2)
    )
    bath = coherent_bath_state(cfg.N, theta=cfg.bath_theta_rad, phi=cfg.bath_phi_rad)
    return np.kron(rho_target, np.outer(bath, bath.conj()))


class FreeEvolution:
    """Exact element-wise solution of ``H = J sigma_z S_z`` with dephasing."""

    def __init__(self, cfg: SimulationConfig) -> None:
        probe_sz = np.real(np.diag(build_bath_operators(cfg.N)["Jz"]))
        target_z = np.array([1.0, -1.0])
        generator = np.kron(target_z, probe_sz)
        z = np.kron(target_z, np.ones(cfg.N + 1))
        self.generator_gaps = generator[:, None] - generator[None, :]
        self.dephasing = cfg.gamma * (np.outer(z, z) - 1.0)

    def __call__(self, rho: np.ndarray, J: float, duration: float) -> np.ndarray:
        return rho * np.exp(
            (-1j * J * self.generator_gaps + self.dephasing) * duration
        )


def ideal_pulse_unitary(N: int) -> np.ndarray:
    """Return the instantaneous ``pi/2`` rotations of target and probes."""
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    probe_sx = build_bath_operators(N)["Jx"]
    return np.kron(
        expm(-1j * np.pi / 4.0 * sigma_x),
        expm(-1j * np.pi / 4.0 * probe_sx),
    )


def mixing_states(
    cfg: SimulationConfig,
    J: float,
    rho_start: np.ndarray,
    durations: np.ndarray,
) -> list[np.ndarray]:
    """Evolve under ``Omega sigma_x + omega S_x + J sigma_z S_z`` for each duration.

    The drives are the finite pulse's ``(Lambda, Lambda)`` or the LZ sweep's
    ``(Omega, omega)``, both fixed at the nominal coupling.
    """
    target_drive, probe_drive = mixing_drives(cfg)
    hamiltonian = build_hamiltonian(
        Omega_0=target_drive,
        omega=probe_drive,
        J=J,
        N=cfg.N,
    )
    if cfg.gamma == 0.0:
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.full())
        states = []
        for duration in durations:
            propagator = (
                eigenvectors * np.exp(-1j * eigenvalues * duration)
            ) @ eigenvectors.conj().T
            states.append(propagator @ rho_start @ propagator.conj().T)
        return states
    grid = np.unique(np.concatenate(([0.0], durations)))
    result = qt.mesolve(
        hamiltonian,
        qt.Qobj(rho_start, dims=hamiltonian.dims),
        grid,
        c_ops=[np.sqrt(cfg.gamma) * build_spin_operators(cfg.N)["sz_s"]],
        e_ops=[],
        options=MESOLVE_OPTIONS,
    )
    return [result.states[index].full() for index in np.searchsorted(grid, durations)]


def protocol_states(
    cfg: SimulationConfig,
    J_offset: float,
    samples: TimeSamples,
) -> Iterator[np.ndarray]:
    """Yield the joint density matrix at every sample time, stage by stage."""
    J = cfg.J_nominal + J_offset
    free = FreeEvolution(cfg)
    rho0 = initial_density_matrix(cfg)
    for duration in samples.generation:
        yield free(rho0, J, duration)
    rho = free(rho0, J, cfg.generation_time)
    if uses_ideal_pulses(cfg):
        unitary = ideal_pulse_unitary(cfg.N)
        rho = unitary @ rho @ unitary.conj().T
    else:
        during_mixing = mixing_states(cfg, J, rho, samples.pulse)
        yield from during_mixing
        rho = during_mixing[-1]
    for duration in samples.transfer:
        yield free(rho, J, duration)


def reduce(rho: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the reduced (target, probe) density matrices."""
    joint = rho.reshape(2, N + 1, 2, N + 1)
    return (
        np.trace(joint, axis1=1, axis2=3),
        np.trace(joint, axis1=0, axis2=2),
    )


def run_protocol(cfg: SimulationConfig) -> ProtocolResult:
    """Evaluate QFI, collective-spin readout FI, and populations at all samples."""
    samples = time_samples(cfg)
    probe_operators = build_bath_operators(cfg.N)
    readouts = {
        "Sx": probe_operators["Jx"],
        "Sy": probe_operators["Jy"],
        "Sz": probe_operators["Jz"],
    }
    count = len(samples.times)
    global_qfi = np.empty(count)
    probe_qfi = np.empty(count)
    target_qfi = np.empty(count)
    readout_fisher = {name: np.empty(count) for name in readouts}
    population_a = np.empty(count)
    population_a_derivative = np.empty(count)

    states = zip(
        protocol_states(cfg, 0.0, samples),
        protocol_states(cfg, cfg.dJ, samples),
        protocol_states(cfg, -cfg.dJ, samples),
    )
    for index, (rho, rho_plus, rho_minus) in enumerate(states):
        drho = (rho_plus - rho_minus) / (2.0 * cfg.dJ)
        target, probes = reduce(rho, cfg.N)
        target_plus, probes_plus = reduce(rho_plus, cfg.N)
        target_minus, probes_minus = reduce(rho_minus, cfg.N)
        dtarget = (target_plus - target_minus) / (2.0 * cfg.dJ)
        dprobes = (probes_plus - probes_minus) / (2.0 * cfg.dJ)

        global_qfi[index] = qfi_vectorized(rho, drho, tol=cfg.qfi_tol)
        probe_qfi[index] = qfi_vectorized(probes, dprobes, tol=cfg.qfi_tol)
        target_qfi[index] = qfi_vectorized(target, dtarget, tol=cfg.qfi_tol)
        for name, observable in readouts.items():
            readout_fisher[name][index] = observable_projective_fisher(
                probes,
                dprobes,
                observable,
                tol=cfg.projective_probability_tol,
            )
        population_a[index] = float(np.real(target[0, 0]))
        population_a_derivative[index] = float(np.real(dtarget[0, 0]))

    return ProtocolResult(
        times=samples.times,
        global_qfi=global_qfi,
        probe_qfi=probe_qfi,
        target_qfi=target_qfi,
        readout_fisher=readout_fisher,
        population_a=population_a,
        population_a_derivative=population_a_derivative,
        pulse_start=samples.pulse_start,
        transfer_start=samples.transfer_start,
    )


def ramsey_reference(cfg: SimulationConfig, times: np.ndarray) -> np.ndarray:
    """Return the probe-only Ramsey QFI ``4 N t^2`` (unaffected by target dephasing)."""
    return 4.0 * cfg.N * times**2


def gain_over_ramsey(
    cfg: SimulationConfig,
    times: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Return ``values / (4 N t^2)``, undefined (NaN) at ``t = 0``."""
    ramsey = ramsey_reference(cfg, times)
    return np.divide(values, ramsey, out=np.full_like(values, np.nan), where=ramsey > 0.0)


def ideal_prediction(cfg: SimulationConfig, transfer_elapsed: np.ndarray) -> np.ndarray:
    """Return ``4 N^2 t_1^2 D_N(s)`` for a pure target, ideal pulses, no dephasing."""
    separation = 1.0 - np.cos(2.0 * cfg.J_nominal * transfer_elapsed) ** (2 * cfg.N)
    return 4.0 * cfg.N**2 * cfg.generation_time**2 * separation


def parameter_tags(cfg: SimulationConfig) -> str:
    """Encode every configuration field in compact, stable filename tags."""
    encoded_fields = {
        "N",
        "J_nominal",
        "dJ",
        "gamma",
        "generation_time",
        "mixer",
        "pulse_strength",
        "ideal_pulses",
        "sweep_omega",
        "sweep_Omega",
        "sweep_duration_factor",
        "transfer_time",
        "n_generation_steps",
        "n_pulse_steps",
        "n_transfer_steps",
        "target_theta_rad",
        "target_phi_rad",
        "target_polarization",
        "bath_theta_rad",
        "bath_phi_rad",
        "qfi_tol",
        "projective_probability_tol",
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

    if cfg.mixer == "lz_sweep":
        target_drive = (
            "bal" if cfg.sweep_Omega is None else format_number(cfg.sweep_Omega)
        )
        mixer = (
            f"LZ=om{format_number(cfg.sweep_omega)}-Om{target_drive}-"
            f"f{format_number(cfg.sweep_duration_factor)}"
        )
    else:
        mixer = "pulse=" + (
            "ideal" if cfg.ideal_pulses else f"L{format_number(cfg.pulse_strength)}"
        )
    tags = (
        f"N={cfg.N}",
        f"gamma={format_number(cfg.gamma)}",
        f"t1={format_number(cfg.generation_time)}",
        mixer,
        f"s={format_number(cfg.transfer_time)}",
        f"pT={format_number(cfg.target_polarization)}",
        (
            f"S=tT{format_angle(cfg.target_theta_rad)}-"
            f"pT{format_angle(cfg.target_phi_rad)}-"
            f"tb{format_angle(cfg.bath_theta_rad)}-"
            f"pb{format_angle(cfg.bath_phi_rad)}"
        ),
        f"J={format_number(cfg.J_nominal)}-dJ{format_number(cfg.dJ)}",
        (
            f"n={cfg.n_generation_steps}-{cfg.n_pulse_steps}-"
            f"{cfg.n_transfer_steps}"
        ),
        (
            f"tol={format_number(cfg.qfi_tol)}-"
            f"pt{format_number(cfg.projective_probability_tol)}"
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
    return Path(f"pulsed-protocol__{parameter_tags(cfg)}.{cfg.figure_format.lower()}")


def mixer_description(cfg: SimulationConfig) -> str:
    """Return a short mathtext description of the mixing stage."""
    if cfg.mixer == "lz_sweep":
        balanced = " (balanced)" if cfg.sweep_Omega is None else ""
        return (
            rf"LZ sweep $\omega={cfg.sweep_omega:g}$, "
            rf"$\Omega={sweep_target_drive(cfg):.3g}${balanced}, "
            rf"$t_s={cfg.sweep_duration_factor:g}\,t_c$"
        )
    if cfg.ideal_pulses:
        return r"ideal $\pi/2$ pulses"
    return rf"$\pi/2$ pulses $\Lambda={cfg.pulse_strength:g}$"


def plot_protocol(result: ProtocolResult, cfg: SimulationConfig) -> PlotRecord:
    """Plot QFI, gain over Ramsey, and target populations across the stages."""
    times = result.times
    ramsey = ramsey_reference(cfg, times)
    heisenberg = 4.0 * cfg.N**2 * times**2
    positive = times > 0.0

    figure = plt.figure(figsize=(cfg.figure_width_in, cfg.figure_height_in))
    grid = figure.add_gridspec(4, 1, hspace=0.25)
    qfi_axis = figure.add_subplot(grid[0])
    gain_axis = figure.add_subplot(grid[1], sharex=qfi_axis)
    population_axis = figure.add_subplot(grid[2], sharex=qfi_axis)
    derivative_axis = figure.add_subplot(grid[3], sharex=qfi_axis)

    qfi_axis.plot(times, result.global_qfi, linewidth=2.0, label=r"$F_Q^{\mathrm{global}}$")
    qfi_axis.plot(times, result.probe_qfi, linewidth=2.0, label=r"$F_Q^{\mathrm{probes}}$")
    qfi_axis.plot(times, result.target_qfi, linewidth=2.0, label=r"$F_Q^{\mathrm{target}}$")
    qfi_axis.plot(times, ramsey, color="black", linestyle="--", linewidth=1.5,
                  label=r"Ramsey $4Nt^2$")
    qfi_axis.plot(times, heisenberg, color="gray", linestyle=":", linewidth=1.5,
                  label=r"Heisenberg $4N^2t^2$")
    qfi_axis.set_ylim(0.0, 1.1 * max(np.max(result.global_qfi), np.max(ramsey)))
    qfi_axis.set_ylabel(r"Quantum Fisher information $F_Q$")
    qfi_axis.set_title(
        rf"$t_1={cfg.generation_time:g}$, {mixer_description(cfg)}, "
        rf"target polarization $p={cfg.target_polarization:g}$"
    )

    gain_curves = {
        r"$F_Q^{\mathrm{probes}}$": result.probe_qfi,
        r"$F_C[S_x]$": result.readout_fisher["Sx"],
        r"$F_C[S_y]$": result.readout_fisher["Sy"],
        r"$F_C[S_z]$": result.readout_fisher["Sz"],
    }
    for label, values in gain_curves.items():
        gain_axis.plot(
            times[positive],
            gain_over_ramsey(cfg, times, values)[positive],
            linewidth=2.0,
            label=f"{label} / Ramsey",
        )
    gain_axis.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    gain_axis.set_ylabel(r"Gain over Ramsey $F / 4Nt^2$")

    population_axis.plot(times, result.population_a, linewidth=2.0, label=r"$|a|^2$")
    population_axis.plot(times, 1.0 - result.population_a, linewidth=2.0, label=r"$|b|^2$")
    population_axis.set_ylabel("Target population")

    derivative_axis.plot(
        times,
        result.population_a_derivative,
        linewidth=2.0,
        color="tab:purple",
        label=r"$\partial_J |a|^2 = -\partial_J |b|^2$",
    )
    derivative_axis.set_ylabel(r"$\partial_J |a|^2$")
    derivative_axis.set_xlabel(r"Protocol time $t$")

    for axis in (qfi_axis, gain_axis, population_axis, derivative_axis):
        if result.transfer_start > result.pulse_start:
            axis.axvspan(result.pulse_start, result.transfer_start,
                         color="tab:gray", alpha=0.25, linewidth=0)
        axis.axvline(result.pulse_start, color="black", linestyle=":", linewidth=1.0)
        axis.grid(True, linestyle=":", alpha=0.8)
        axis.legend(loc="best")

    mixing_stage = r"LZ sweep" if cfg.mixer == "lz_sweep" else r"$\pi/2$ pulses"
    figure.suptitle(
        rf"$N={cfg.N}$, $J={cfg.J_nominal:g}$, $\gamma={cfg.gamma:g}$ "
        rf"(stages: generate $\to$ {mixing_stage} $\to$ transfer)"
    )
    figure.subplots_adjust(top=0.94, bottom=0.05, left=0.09, right=0.98)

    path = output_path(cfg)
    data = {
        "F_Q [global]": (times, result.global_qfi),
        "F_Q [probes]": (times, result.probe_qfi),
        "F_Q [target]": (times, result.target_qfi),
        "Ramsey 4Nt^2": (times, ramsey),
        "Heisenberg 4N^2t^2": (times, heisenberg),
        "target |a|^2": (times, result.population_a),
        "target |b|^2": (times, 1.0 - result.population_a),
        "target d/dJ |a|^2": (times, result.population_a_derivative),
        "gain F_Q [probes]": (
            times[positive],
            gain_over_ramsey(cfg, times, result.probe_qfi)[positive],
        ),
    }
    for name, values in result.readout_fisher.items():
        data[f"F_C [{name}]"] = (times, values)
        data[f"gain F_C [{name}]"] = (
            times[positive],
            gain_over_ramsey(cfg, times, values)[positive],
        )

    record = save_plot(
        figure,
        system="central_spin",
        plot_type="pulsed_protocol_vs_time",
        params=asdict(cfg),
        data=data,
        name=path.stem,
        xlabel=r"Protocol time $t$",
        ylabel="Fisher information, gain over Ramsey, and target populations",
        xunit="1/J",
        metadata={
            "mixing_start": result.pulse_start,
            "transfer_start": result.transfer_start,
            "mixing_target_drive": mixing_drives(cfg)[0],
            "mixing_probe_drive": mixing_drives(cfg)[1],
        },
        script_path=__file__,
        dpi=cfg.figure_dpi,
        bbox_inches="tight",
    )
    if cfg.show_figure:
        plt.show()
    plt.close(figure)
    return record


def parse_config(argv: list[str] | None = None) -> SimulationConfig:
    """Parse command-line overrides into the typed configuration."""
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=defaults.N)
    parser.add_argument("--J", dest="J_nominal", type=float, default=defaults.J_nominal)
    parser.add_argument("--dJ", type=float, default=defaults.dJ)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--generation-time", type=float, default=defaults.generation_time)
    parser.add_argument("--mixer", choices=MIXERS, default=defaults.mixer)
    parser.add_argument("--pulse-strength", type=float, default=defaults.pulse_strength)
    parser.add_argument(
        "--ideal-pulses",
        action=argparse.BooleanOptionalAction,
        default=defaults.ideal_pulses,
    )
    parser.add_argument("--sweep-omega", type=float, default=defaults.sweep_omega)
    parser.add_argument(
        "--sweep-Omega",
        dest="sweep_Omega",
        type=float,
        default=defaults.sweep_Omega,
        help="LZ-sweep target drive; omit for the balanced value",
    )
    parser.add_argument(
        "--sweep-duration-factor",
        type=float,
        default=defaults.sweep_duration_factor,
    )
    parser.add_argument("--transfer-time", type=float, default=defaults.transfer_time)
    parser.add_argument("--n-generation-steps", type=int, default=defaults.n_generation_steps)
    parser.add_argument("--n-pulse-steps", type=int, default=defaults.n_pulse_steps)
    parser.add_argument("--n-transfer-steps", type=int, default=defaults.n_transfer_steps)
    parser.add_argument("--target-theta-rad", type=float, default=defaults.target_theta_rad)
    parser.add_argument("--target-phi-rad", type=float, default=defaults.target_phi_rad)
    parser.add_argument(
        "--target-polarization",
        type=float,
        default=defaults.target_polarization,
    )
    parser.add_argument("--bath-theta-rad", type=float, default=defaults.bath_theta_rad)
    parser.add_argument("--bath-phi-rad", type=float, default=defaults.bath_phi_rad)
    parser.add_argument("--qfi-tol", type=float, default=defaults.qfi_tol)
    parser.add_argument(
        "--projective-probability-tol",
        type=float,
        default=defaults.projective_probability_tol,
    )
    parser.add_argument("--figure-width-in", type=float, default=defaults.figure_width_in)
    parser.add_argument("--figure-height-in", type=float, default=defaults.figure_height_in)
    parser.add_argument("--figure-dpi", type=int, default=defaults.figure_dpi)
    parser.add_argument("--figure-format", default=defaults.figure_format)
    parser.add_argument(
        "--show",
        dest="show_figure",
        action=argparse.BooleanOptionalAction,
        default=defaults.show_figure,
    )
    return SimulationConfig(**vars(parser.parse_args(argv)))


def print_summary(result: ProtocolResult, cfg: SimulationConfig, record: PlotRecord) -> None:
    """Print the best gains over Ramsey and, when it applies, the ideal check."""
    times = result.times
    positive = times > 0.0
    target_drive, probe_drive = mixing_drives(cfg)
    if uses_ideal_pulses(cfg):
        print("Mixer: ideal instantaneous pi/2 pulses")
    else:
        print(
            f"Mixer: {cfg.mixer}, target drive Omega={target_drive:.4g}, "
            f"probe drive omega={probe_drive:.4g}, duration {mixing_duration(cfg):.4g} "
            f"(collective field N J = {cfg.N * cfg.J_nominal:.4g})"
        )
    if cfg.mixer == "lz_sweep":
        print(
            f"LZ sweep: t_c = pi/(4 omega) = {np.pi / (4.0 * cfg.sweep_omega):.4g}, "
            f"balanced Omega = {balanced_sweep_Omega(cfg):.4g}, "
            f"branching N J^2/omega^2 = {cfg.N * cfg.J_nominal**2 / cfg.sweep_omega**2:.3g}"
        )
    for label, values in (
        ("probe QFI", result.probe_qfi),
        ("<Sx> projective FI", result.readout_fisher["Sx"]),
        ("<Sy> projective FI", result.readout_fisher["Sy"]),
        ("<Sz> projective FI", result.readout_fisher["Sz"]),
    ):
        gain = gain_over_ramsey(cfg, times, values)
        index = int(np.nanargmax(np.where(positive, gain, np.nan)))
        print(
            f"Best {label}: {values[index]:.6g} = {gain[index]:.3f} x Ramsey "
            f"at t={times[index]:.4g}"
        )
    print(f"Target QFI at end of generation: {result.target_qfi[np.searchsorted(times, cfg.generation_time)]:.6g} "
          f"(pure-target ideal 4N^2 t1^2 = {4 * cfg.N**2 * cfg.generation_time**2:.6g})")
    if cfg.mixer == "pulse" and cfg.target_polarization == 1.0 and cfg.gamma == 0.0:
        elapsed = times[times >= result.transfer_start] - result.transfer_start
        prediction = ideal_prediction(cfg, elapsed)
        best = int(np.argmax(prediction / ramsey_reference(cfg, elapsed + result.transfer_start)))
        print(
            f"Ideal-pulse prediction 4N^2 t1^2 D_N(s) at s={elapsed[best]:.4g}: "
            f"{prediction[best]:.6g}"
        )
    print(f"Saved plot to {record}")


def main(argv: list[str] | None = None) -> PlotRecord:
    """Run the configured protocol, save its plot, and return the record."""
    cfg = parse_config(argv)
    validate_config(cfg)
    result = run_protocol(cfg)
    record = plot_protocol(result, cfg)
    print_summary(result, cfg, record)
    return record


if __name__ == "__main__":
    main()
