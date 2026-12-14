"""Optimal Omega of the Landau-Zener toy versus the full model, as a function of N.

At a single interrogation time (default t = 2.5) and for N log-spaced in [N_min, N_max]
(``--N-points`` values rounded to integers, duplicates merged; ``--N-points 0`` takes
every integer), the central drive Omega is chosen to maximize the QFI for J in

  * the LZ toy   H(t) = Omega X + N J cos(2 omega t) Z      (single qubit), and
  * the full model H = Omega X + J Z S_z + omega S_x         (reduced-bath QFI),

with the same N, J, omega and initial state |+>_c |0>_b**N.  See lz_vs_full_core
for the conventions, the refinement strategy, and the ``--objective`` option.  The bath
drive omega is set by NSweepConfig.omega (``--omega``), which overrides the shared
lz_vs_full_core default.  For J = omega the mean bath field touches zero quadratically
at t_c = pi / (2 sqrt(J^2 + omega^2)); omega > J gives two linear crossings instead,
and omega < J never brings the field to zero.

The plot is a single log-log panel: the full-model optimal Omega with a least-squares
sqrt(N) fit to it and a free power-law fit A*N**p (log-space least squares over all N;
A, p and R^2 go in the legend and the saved record's metadata).  A shaded band marks, for each N, the contiguous Omega
interval around the optimum where the full-model QFI is at least ``--band-fraction``
(default 0.99) of its maximum; the QFI peak is flat, so Omega_opt alone scatters with N
while this band shows the range of near-optimal drives.  The LZ optimum
and the transfer efficiency are still computed and saved to the CSV/NPZ, but not drawn.

Run from the repository root:
    python CRB/LandauZener/compare_optimal_omega_vs_N.py
    python CRB/LandauZener/compare_optimal_omega_vs_N.py --N-max 60 --Omega-max 15 --show

The figure and its numerical record are saved with smart_save; a values CSV and a
scan NPZ (including the full configuration) go under graphs/<script name>/.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

try:
    from CRB.LandauZener.lz_vs_full_core import (
        MODEL_FIELDS, ModelConfig, add_model_arguments, at_search_boundary,
        full_qfi_at, lz_qfi_at, omega_grid, refine_maximum, validate_model_config,
    )
except ModuleNotFoundError:  # Allow: python CRB/LandauZener/compare_optimal_omega_vs_N.py
    from lz_vs_full_core import (  # type: ignore[no-redef]
        MODEL_FIELDS, ModelConfig, add_model_arguments, at_search_boundary,
        full_qfi_at, lz_qfi_at, omega_grid, refine_maximum, validate_model_config,
    )
from CRB.compare_ramsey_driven_vs_N import fit_power_law
from CRB.plot_optimized_qfi_vs_N import sweep_N_values
from CRB.smart_save import PlotRecord, save_plot


@dataclass(frozen=True, slots=True)
class NSweepConfig:
    N_min: int = 10
    N_max: int = 400
    N_points: int = 15  # Log-spaced N values (duplicates merged); 0 = every integer.
    t: float = 2.5
    omega: float = 0.9  # Bath drive omega; this script's default for --omega.
    band_fraction: float = 0.99  # Shaded band: Omega with QFI >= band_fraction * max QFI.
    figure_width_in: float = 7.0
    figure_height_in: float = 5.5
    figure_dpi: int = 160
    show_figure: bool = False


@dataclass(frozen=True, slots=True)
class SweepResult:
    N_values: np.ndarray
    Omega_grid: np.ndarray
    lz_scan: np.ndarray  # (n_N, n_Omega)
    full_scan: np.ndarray
    Omega_lz: np.ndarray
    Omega_full: np.ndarray
    qfi_lz: np.ndarray
    qfi_full: np.ndarray
    qfi_full_at_lz: np.ndarray
    efficiency: np.ndarray
    lz_at_boundary: np.ndarray
    full_at_boundary: np.ndarray
    full_band_lo: np.ndarray  # Edges of the near-optimal band (QFI >= band_fraction * max).
    full_band_hi: np.ndarray


def validate_sweep_config(sweep: NSweepConfig) -> None:
    if not all(isinstance(v, int) for v in (sweep.N_min, sweep.N_max, sweep.N_points)):
        raise ValueError("N_min, N_max and N_points must be integers")
    if not 1 <= sweep.N_min <= sweep.N_max:
        raise ValueError("require 1 <= N_min <= N_max")
    if sweep.N_points < 0:
        raise ValueError("N_points must be non-negative")
    if not np.isfinite(sweep.t) or sweep.t <= 0:
        raise ValueError("t must be positive")
    if not 0.0 < sweep.band_fraction < 1.0:
        raise ValueError("band_fraction must lie in (0, 1)")
    if sweep.figure_width_in <= 0 or sweep.figure_height_in <= 0 or sweep.figure_dpi <= 0:
        raise ValueError("figure dimensions and dpi must be positive")


def band_edges(
    objective, grid: np.ndarray, scan: np.ndarray, Omega_opt: float, qfi_opt: float,
    fraction: float, tol: float,
) -> tuple[float, float]:
    """Edges of the contiguous Omega interval around Omega_opt where QFI >= fraction * max.

    Walks outward from Omega_opt along the scan to the first grid point below the
    threshold and solves for the crossing with brentq.  A side with no crossing ends
    at the grid boundary.
    """
    threshold = fraction * qfi_opt

    def edge(outward: np.ndarray) -> float:
        inner = Omega_opt
        for i in outward:
            if scan[i] < threshold:
                a, b = sorted((float(grid[i]), inner))
                return float(brentq(lambda Om: objective(Om) - threshold, a, b, xtol=tol))
            inner = float(grid[i])
        return inner

    return (edge(np.flatnonzero(grid < Omega_opt)[::-1]),
            edge(np.flatnonzero(grid > Omega_opt)))


def run_sweep(cfg: ModelConfig, sweep: NSweepConfig) -> SweepResult:
    validate_model_config(cfg)
    validate_sweep_config(sweep)
    if sweep.omega != cfg.omega:
        raise ValueError(f"sweep.omega={sweep.omega} and cfg.omega={cfg.omega} differ; "
                         "build both configs with parse_config")
    N_values = sweep_N_values(sweep)
    grid = omega_grid(cfg)
    n = len(N_values)
    lz_scan, full_scan = np.empty((2, n, len(grid)))
    Omega_lz, Omega_full, qfi_lz, qfi_full, qfi_full_at_lz, band_lo, band_hi = np.empty((7, n))
    lz_boundary = np.zeros(n, dtype=bool)
    full_boundary = np.zeros(n, dtype=bool)
    t = sweep.t
    for i, N in enumerate(map(int, N_values)):
        lz_scan[i] = [lz_qfi_at(cfg, N, Om, t) for Om in grid]
        full_scan[i] = [full_qfi_at(cfg, N, Om, t) for Om in grid]
        Omega_lz[i], qfi_lz[i] = refine_maximum(
            lambda Om, N=N: lz_qfi_at(cfg, N, Om, t), grid, lz_scan[i], cfg, f"LZ, N={N}")
        Omega_full[i], qfi_full[i] = refine_maximum(
            lambda Om, N=N: full_qfi_at(cfg, N, Om, t), grid, full_scan[i], cfg, f"full, N={N}")
        band_lo[i], band_hi[i] = band_edges(
            lambda Om, N=N: full_qfi_at(cfg, N, Om, t), grid, full_scan[i], Omega_full[i],
            qfi_full[i], sweep.band_fraction, cfg.Omega_tol)
        qfi_full_at_lz[i] = full_qfi_at(cfg, N, Omega_lz[i], t)
        lz_boundary[i] = at_search_boundary(Omega_lz[i], cfg)
        full_boundary[i] = at_search_boundary(Omega_full[i], cfg)
        flag = " (at search boundary; consider widening Omega bounds)" if (
            lz_boundary[i] or full_boundary[i]) else ""
        print(f"N={N:3d}: Omega_LZ={Omega_lz[i]:.5g}, Omega_full={Omega_full[i]:.5g} "
              f"(band [{band_lo[i]:.4g}, {band_hi[i]:.4g}]), "
              f"F_full(Omega_LZ)/F_full(opt)={qfi_full_at_lz[i] / qfi_full[i]:.4f}{flag}",
              flush=True)
    efficiency = np.divide(qfi_full_at_lz, qfi_full, out=np.full_like(qfi_full, np.nan),
                           where=qfi_full > cfg.qfi_tol)
    return SweepResult(N_values, grid, lz_scan, full_scan, Omega_lz, Omega_full, qfi_lz,
                       qfi_full, qfi_full_at_lz, efficiency, lz_boundary, full_boundary,
                       band_lo, band_hi)


def output_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "graphs" / Path(__file__).stem


def tag(cfg: ModelConfig, sweep: NSweepConfig) -> str:
    return (f"N={sweep.N_min}-{sweep.N_max}-n{sweep.N_points}__t={sweep.t:g}__obj={cfg.objective}"
            f"__om={cfg.omega:g}__Om={cfg.Omega_min:g}-{cfg.Omega_max:g}-n{cfg.Omega_points}")


def save_results(result: SweepResult, cfg: ModelConfig, sweep: NSweepConfig) -> tuple[Path, Path]:
    directory = output_directory()
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"values__{tag(cfg, sweep)}.csv"
    scan_path = directory / f"scan__{tag(cfg, sweep)}.npz"
    np.savetxt(
        csv_path,
        np.column_stack((result.N_values, result.Omega_lz, result.Omega_full, result.qfi_lz,
                         result.qfi_full, result.qfi_full_at_lz, result.efficiency,
                         result.lz_at_boundary, result.full_at_boundary,
                         result.full_band_lo, result.full_band_hi)),
        delimiter=",", fmt=("%d",) + ("%.12g",) * 6 + ("%d",) * 2 + ("%.12g",) * 2,
        header="N,Omega_LZ,Omega_full,FQ_LZ,FQ_full,FQ_full_at_Omega_LZ,efficiency,"
               "LZ_at_boundary,full_at_boundary,"
               f"Omega_full_band_lo_{sweep.band_fraction:g},Omega_full_band_hi_{sweep.band_fraction:g}",
        comments="",
    )
    np.savez_compressed(
        scan_path, **asdict(result),
        config_json=np.asarray(json.dumps({"model": asdict(cfg), "sweep": asdict(sweep)},
                                          sort_keys=True)),
    )
    return csv_path, scan_path


def plot_results(result: SweepResult, cfg: ModelConfig, sweep: NSweepConfig) -> PlotRecord:
    """Log-log plot of the full-model optimal Omega, its near-optimal band, and fits."""
    N = result.N_values
    band_label = rf"$F_Q \geq {100 * sweep.band_fraction:g}\%$ of max"
    fit_coeff = float(np.sum(result.Omega_full * np.sqrt(N)) / np.sum(N))  # LSQ through origin.
    pl_prefactor, pl_exponent, pl_r_squared = fit_power_law(N, result.Omega_full)
    power_fit = pl_prefactor * N.astype(float) ** pl_exponent
    print(f"Power-law fit: Omega_opt = {pl_prefactor:.5g} * N^{pl_exponent:.5g} "
          f"(R^2 = {pl_r_squared:.6f})")
    figure, axis = plt.subplots(figsize=(sweep.figure_width_in, sweep.figure_height_in),
                                layout="constrained")
    axis.fill_between(N, result.full_band_lo, result.full_band_hi, color="tab:blue", alpha=0.2,
                      lw=0, label=band_label)
    axis.loglog(N, result.Omega_full, "s-", ms=4, label=r"$\Omega_{\mathrm{opt}}$ (full model)")
    axis.loglog(N, fit_coeff * np.sqrt(N), ":", color="tab:orange", lw=1.2,
                label=rf"fit to full: ${fit_coeff:.2f}\sqrt{{N}}$")
    axis.loglog(N, power_fit, "-.", color="tab:green", lw=1.2,
                label=rf"power-law fit: ${pl_prefactor:.2f}\,N^{{{pl_exponent:.3f}}}$"
                      rf" ($R^2={pl_r_squared:.4f}$)")
    axis.set_xlabel(r"Number of bath spins $N$")
    axis.set_ylabel(r"Optimal drive $\Omega$")
    axis.grid(True, which="both", ls=":", alpha=0.6)
    axis.legend()
    axis.set_title(rf"$t={sweep.t:g}$, $J={cfg.J_nominal:g}$, $\omega={cfg.omega:g}$; "
                   rf"$\Omega$ optimized for $F_Q^{{\mathrm{{{cfg.objective}}}}}$ in "
                   rf"$[{cfg.Omega_min:g},{cfg.Omega_max:g}]$")

    data = {
        "Omega_opt full": (N, result.Omega_full),
        f"band lower edge (F_Q >= {sweep.band_fraction:g} max)": (N, result.full_band_lo),
        f"band upper edge (F_Q >= {sweep.band_fraction:g} max)": (N, result.full_band_hi),
        f"{fit_coeff:.3f}*sqrt(N) (LSQ fit to full)": (N, fit_coeff * np.sqrt(N)),
        f"{pl_prefactor:.3f}*N^{pl_exponent:.3f} (power-law fit to full)": (N, power_fit),
    }
    try:
        record = save_plot(
            figure, system="central_spin", plot_type="optimal_omega_full_vs_N_loglog",
            params={**asdict(cfg), **asdict(sweep)}, data=data,
            name=f"optimal_omega_full_vs_N_loglog__{tag(cfg, sweep)}",
            xlabel=r"Number of bath spins $N$", ylabel=r"Optimal drive $\Omega$",
            notes="Omega maximizes the full-model QFI for J at fixed t for each N; log-log axes. "
                  f"Power-law fit Omega_opt = {pl_prefactor:.6g} * N^{pl_exponent:.6g} "
                  f"(log-space LSQ over all N, R^2 = {pl_r_squared:.6f}). Shaded band: Omega "
                  f"interval around the optimum with F_Q >= {sweep.band_fraction:g} * max F_Q.",
            metadata={"power_law_fit": {"prefactor": pl_prefactor, "exponent": pl_exponent,
                                        "r_squared": pl_r_squared}},
            script_path=__file__, dpi=sweep.figure_dpi, bbox_inches="tight",
        )
        if sweep.show_figure:
            plt.show()
    finally:
        plt.close(figure)
    return record


def parse_config(argv: list[str] | None = None) -> tuple[ModelConfig, NSweepConfig]:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = NSweepConfig()
    parser.add_argument("--N-min", type=int, default=defaults.N_min)
    parser.add_argument("--N-max", type=int, default=defaults.N_max)
    parser.add_argument("--N-points", type=int, default=defaults.N_points,
                        help="Number of log-spaced N values (duplicates merged); 0 = every integer.")
    parser.add_argument("--t", type=float, default=defaults.t, help="Interrogation time.")
    parser.add_argument("--band-fraction", type=float, default=defaults.band_fraction,
                        help="Shade the Omega range where QFI >= this fraction of its maximum.")
    parser.add_argument("--figure-width-in", type=float, default=defaults.figure_width_in)
    parser.add_argument("--figure-height-in", type=float, default=defaults.figure_height_in)
    parser.add_argument("--figure-dpi", type=int, default=defaults.figure_dpi)
    parser.add_argument("--show", dest="show_figure", action=argparse.BooleanOptionalAction,
                        default=defaults.show_figure)
    add_model_arguments(parser)
    parser.set_defaults(omega=defaults.omega)  # --omega comes from add_model_arguments.
    values = vars(parser.parse_args(argv))
    sweep_names = {f.name for f in fields(NSweepConfig)}
    return (ModelConfig(**{k: v for k, v in values.items() if k in MODEL_FIELDS}),
            NSweepConfig(**{k: v for k, v in values.items() if k in sweep_names}))


def main(argv: list[str] | None = None) -> PlotRecord:
    cfg, sweep = parse_config(argv)
    result = run_sweep(cfg, sweep)
    for path in save_results(result, cfg, sweep):
        print(f"Saved {path}")
    record = plot_results(result, cfg, sweep)
    print(f"Saved {record.json_path}")
    if record.image_path is not None:
        print(f"Saved {record.image_path}")
    return record


if __name__ == "__main__":
    main()
