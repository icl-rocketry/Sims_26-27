"""Plots for the cold gas roll control simulator: throat sweep and the best run."""

import matplotlib.pyplot as plt
import numpy as np

import cold_gas_sim as sim

BLUE, ORANGE = "#257de0", "#f47230"          # series 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})


def period_average(x, steps):
    """Mean of x over each controller period, repeated so it lines up with the time axis."""
    n = len(x) // steps * steps
    means = x[:n].reshape(-1, steps).mean(axis=1)
    return np.concatenate([np.repeat(means, steps), np.full(len(x) - n, means[-1])])


def plot_sweep(results, best):
    """J against throat diameter, one line per nozzle area ratio (light = small, dark = large)."""
    ratios = sorted({r["eps"] for r in results}, key=lambda e: -1 if e is None else e)
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, len(ratios)))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for eps, c in zip(ratios, shades):
        rs = sorted((r for r in results if r["eps"] == eps), key=lambda r: r["d_t"])
        label = "converging" if eps is None else f"area ratio {eps:g}"
        ax.plot([r["d_t"] * 1e3 for r in rs], [r["J"] for r in rs], color=c, linewidth=1.5, label=label)
    ax.plot(best["d_t"] * 1e3, best["J"], "o", color=BLUE, markersize=9,
            markeredgecolor="white", markeredgewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Throat diameter (mm)")
    ax.set_ylabel("Integral of |roll rate| in the window (rad)")
    eps_txt = "converging" if best["eps"] is None else f"area ratio {best['eps']:g}"
    ax.set_title(f"Nozzle sweep (smaller is better): best {best['d_t']*1e3:.2f} mm, {eps_txt}, "
                 f"J = {best['J']:.2f} rad", loc="left", color=TEXT, fontsize=9)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_run(run):
    t = run["t"]
    steps = int(round(1 / (sim.controller_sample_rate * sim.dt)))
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True)

    ax = axes[0]
    ax.plot(t, run["q"] / 1e3, color=BLUE)
    ax.set_ylabel("q (kPa)")
    eps = run["summary"]["eps"]
    ax.set_title(f"Best run, throat {run['summary']['d_t']*1e3:.2f} mm, "
                 + ("converging" if eps is None else f"area ratio {eps:g}"), loc="left", color=TEXT)

    ax = axes[1]
    ax.plot(t, run["omega"], color=BLUE)
    ax.axhspan(-sim.controller_deadband, sim.controller_deadband, color=GRID, zorder=0)
    ax.set_ylabel("Roll rate (rad/s)")

    ax = axes[2]
    ax.plot(t, run["tau_fin"], color=ORANGE, label="Fins")
    ax.plot(t, period_average(run["tau_thr"], steps), color=BLUE, label=f"Thrusters ({sim.pulse_period*1e3:g} ms average)")
    ax.set_ylabel("Roll torque (N m)")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.plot(t, run["p0"] / 1e5, color=BLUE)
    ax.set_ylabel("Tank pressure (bar)")

    ax = axes[4]
    k = run["width"] > 0
    ax.plot(t[k], run["width"][k] * 1e3, "o", color=BLUE, markersize=2)
    ax.set_ylim(0, sim.pulse_period * 1e3 * 1.1)
    ax.set_ylabel("Pulse width (ms)")
    ax.set_xlabel("Time (s)")

    for ax in axes:
        ax.axvline(sim.t_burn, color=MUTED, linewidth=1, linestyle="--")
    axes[0].text(sim.t_burn, axes[0].get_ylim()[1], " burnout", va="top", color=MUTED)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    results = sim.sweep()
    b = sim.best(results)
    run = sim.run_flight(b["d_t"], b["eps"])
    plot_sweep(results, b).savefig("cold_gas_sweep.png", dpi=150)
    plot_run(run).savefig("cold_gas_best_run.png", dpi=150)
    plt.show()
