#!/usr/bin/env python3
"""Generate publication-quality multi-panel figures from archived AL results.

    python scripts/plot_publication_figures.py

Reads the committed 10-repetition outputs under outputs/al_rep/ and the frozen
molecular dataset under data/processed/uris_molecules_v1.csv, writing 300-DPI
PNG and vector PDF figures to outputs/figures/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, norm

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (64, 128, 192, 256)

# Colorblind-safe Nature / ACS-inspired palette
C_AL = "#1B5E9E"        # deep scientific blue
C_AL_LIGHT = "#6CA6DC"
C_RND = "#C84B31"       # warm vermilion
C_RND_LIGHT = "#E89986"
C_SLATE = "#1F2937"
C_MUTED = "#6B7280"
C_GRID = "#E5E7EB"
C_POOL = "#CBD5E1"
C_GOLD = "#D97706"
C_TEAL = "#0F766E"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": C_SLATE,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E5E7EB",
        "legend.framealpha": 0.92,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        color=C_SLATE,
        va="top",
        ha="left",
    )


def load_all_data(runs_dir: Path, dataset_path: Path, pool_ids_path: Path) -> dict:
    molecules: dict[str, dict[str, float]] = {}
    with dataset_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            molecules[row["identifier"]] = {
                "HOMO": float(row["HOMO"]),
                "LUMO": float(row["LUMO"]),
                "gap": float(row["gap"]),
                "generation": float(row["generation"]),
            }

    with pool_ids_path.open(newline="", encoding="utf-8") as handle:
        pool_ids = [row["identifier"] for row in csv.DictReader(handle)]

    metrics: dict[tuple[int, str, int], dict[str, float]] = {}
    preds_256: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {
        ("AL", "HOMO"): [],
        ("AL", "LUMO"): [],
        ("random", "HOMO"): [],
        ("random", "LUMO"): [],
    }
    sel_counts: dict[str, dict[str, int]] = {"AL": {}, "random": {}}
    acq_by_round: dict[int, list[float]] = {64: [], 128: [], 192: []}

    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
        rep = int(settings["rep"])
        strat = str(settings["strategy"])

        # Predictions by budget & target
        by_bt: dict[tuple[int, str], dict[str, tuple[float, float, float]]] = {}
        with (run_dir / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                b = int(row["labels"])
                t = row["target"]
                mid = row["molecule_id"]
                by_bt.setdefault((b, t), {})[mid] = (
                    float(row["y_true_ev"]),
                    float(row["y_pred_ev"]),
                    float(row["predictive_std_ev"]),
                )

        with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            mrows = list(csv.DictReader(handle))
        if len(mrows) != len(BUDGETS):
            continue

        for row in mrows:
            b = int(row["labels"])
            homo_map = by_bt[(b, "HOMO")]
            lumo_map = by_bt[(b, "LUMO")]
            gap_err = np.array([
                (lumo_map[m][1] - homo_map[m][1]) - (lumo_map[m][0] - homo_map[m][0])
                for m in homo_map
            ])
            metrics[(rep, strat, b)] = {
                "homo_rmse": float(row["homo_rmse_ev"]),
                "lumo_rmse": float(row["lumo_rmse_ev"]),
                "homo_mae": float(row["homo_mae_ev"]),
                "lumo_mae": float(row["lumo_mae_ev"]),
                "gap_rmse": float(np.sqrt(np.mean(gap_err ** 2))),
                "gap_mae": float(np.mean(np.abs(gap_err))),
                "homo_cov": float(row["homo_coverage_95"]),
                "lumo_cov": float(row["lumo_coverage_95"]),
            }

        for target in ("HOMO", "LUMO"):
            tmap = by_bt[(256, target)]
            mids = sorted(tmap.keys(), key=int)
            yt = np.array([tmap[m][0] for m in mids])
            yp = np.array([tmap[m][1] for m in mids])
            sd = np.array([tmap[m][2] for m in mids])
            preds_256[(strat, target)].append({
                "rep": rep,
                "mids": mids,
                "y_true": yt,
                "y_pred": yp,
                "std": sd,
            })

        with (run_dir / "selections.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                lb = int(row["labels_before"])
                if lb == 0:
                    continue
                mid = row["molecule_id"]
                sel_counts[strat][mid] = sel_counts[strat].get(mid, 0) + 1
                if strat == "AL" and row["acquisition_score_ev"]:
                    acq_by_round[lb].append(float(row["acquisition_score_ev"]))

    return {
        "molecules": molecules,
        "pool_ids": pool_ids,
        "metrics": metrics,
        "preds_256": preds_256,
        "sel_counts": sel_counts,
        "acq_by_round": acq_by_round,
    }


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_learning_curves(data: dict, out_dir: Path) -> None:
    metrics = data["metrics"]
    reps = range(1, 11)
    x = np.array(BUDGETS)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.91, bottom=0.09, wspace=0.26, hspace=0.34)

    def get_matrix(strat: str, key: str) -> np.ndarray:
        return np.array([[metrics[(r, strat, b)][key] for b in BUDGETS] for r in reps])

    # Panels a & b: HOMO and LUMO RMSE
    for idx, (target, key, label, ylim) in enumerate([
        ("HOMO", "homo_rmse", "a", (0.17, 0.62)),
        ("LUMO", "lumo_rmse", "b", (0.17, 0.69)),
    ]):
        ax = axes[0, idx]
        style_axis(ax)
        add_panel_label(ax, label)

        al_mat = get_matrix("AL", key)
        rd_mat = get_matrix("random", key)

        # Individual repetition trajectories (subtle background context)
        for r in range(10):
            ax.plot(x, rd_mat[r], color=C_RND, alpha=0.18, lw=0.85, zorder=1)
            ax.plot(x, al_mat[r], color=C_AL, alpha=0.20, lw=0.85, zorder=2)

        for mat, color, marker, name, z in [
            (al_mat, C_AL, "o", "Active learning (AL)", 4),
            (rd_mat, C_RND, "s", "Random sampling", 3),
        ]:
            mean = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0, zorder=z)
            ax.plot(
                x, mean, color=color, marker=marker, markersize=6.0,
                markeredgecolor="white", markeredgewidth=0.9,
                lw=2.4, label=f"{name} (mean ± 1 SD)", zorder=z + 1,
            )

        # Callout box at 256 labels
        al_m, al_s = al_mat[:, -1].mean(), al_mat[:, -1].std(ddof=1)
        rd_m, rd_s = rd_mat[:, -1].mean(), rd_mat[:, -1].std(ddof=1)
        pct = (al_m - rd_m) / rd_m * 100.0
        sd_ratio = rd_s / al_s
        ax.text(
            0.97, 0.94,
            f"At 256 labels (n = 10):\n"
            f"AL: {al_m:.3f} ± {al_s:.3f} eV ({pct:.1f}%)\n"
            f"Random: {rd_m:.3f} ± {rd_s:.3f} eV\n"
            f"SD reduction: {sd_ratio:.1f}×",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=8.3,
            color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.8),
        )

        ax.set_title(f"{target} test RMSE")
        ax.set_xlabel("Labelled training molecules")
        ax.set_ylabel("Test RMSE (eV)")
        ax.set_xticks(BUDGETS)
        ax.set_xlim(54, 268)
        ax.set_ylim(*ylim)
        ax.legend(loc="lower left", frameon=True)

    # Panel c: Derived HOMO-LUMO gap RMSE (honest reporting alongside individual targets)
    ax = axes[1, 0]
    style_axis(ax)
    add_panel_label(ax, "c")

    al_gap = get_matrix("AL", "gap_rmse")
    rd_gap = get_matrix("random", "gap_rmse")
    for r in range(10):
        ax.plot(x, rd_gap[r], color=C_RND, alpha=0.16, lw=0.8, zorder=1)
        ax.plot(x, al_gap[r], color=C_AL, alpha=0.18, lw=0.8, zorder=2)
    for mat, color, marker, name, z in [
        (al_gap, C_AL, "o", "Active learning (AL)", 4),
        (rd_gap, C_RND, "s", "Random sampling", 3),
    ]:
        mean = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0, zorder=z)
        ax.plot(
            x, mean, color=color, marker=marker, markersize=6.0,
            markeredgecolor="white", markeredgewidth=0.9,
            lw=2.4, label=f"{name} (mean ± 1 SD)", zorder=z + 1,
        )

    ax.text(
        0.97, 0.94,
        f"Derived gap (LUMO − HOMO)\nfrom independent GPRs:\n"
        f"AL (256): {al_gap[:, -1].mean():.3f} ± {al_gap[:, -1].std(ddof=1):.3f} eV\n"
        f"Random (256): {rd_gap[:, -1].mean():.3f} ± {rd_gap[:, -1].std(ddof=1):.3f} eV",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=8.2,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.8),
    )
    ax.set_title("Derived HOMO–LUMO gap RMSE")
    ax.set_xlabel("Labelled training molecules")
    ax.set_ylabel("Derived gap RMSE (eV)")
    ax.set_xticks(BUDGETS)
    ax.set_xlim(54, 268)
    ax.set_ylim(0.24, 0.50)
    ax.legend(loc="lower left", frameon=True)

    # Panel d: 95% predictive-interval coverage
    ax = axes[1, 1]
    style_axis(ax)
    add_panel_label(ax, "d")

    ax.axhline(95.0, color="#111827", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(62, 95.35, "Nominal 95%", fontsize=8.2, color="#374151", va="bottom", ha="left")

    specs = [
        ("AL", "homo_cov", C_AL, "-", "o", "AL — HOMO", -2.5),
        ("AL", "lumo_cov", C_AL_LIGHT, "--", "^", "AL — LUMO", 2.5),
        ("random", "homo_cov", C_RND, "-", "s", "Random — HOMO", -2.5),
        ("random", "lumo_cov", C_RND_LIGHT, "--", "D", "Random — LUMO", 2.5),
    ]
    for strat, key, color, ls, marker, label, dx in specs:
        mat = get_matrix(strat, key) * 100.0
        mean = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        ax.errorbar(
            x + dx, mean, yerr=sd,
            color=color, linestyle=ls, marker=marker, markersize=5.6,
            markeredgecolor="white", markeredgewidth=0.7,
            lw=2.0, elinewidth=1.0, capsize=2.8, label=label, zorder=4,
        )

    ax.set_title("95% predictive-interval coverage")
    ax.set_xlabel("Labelled training molecules")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_xticks(BUDGETS)
    ax.set_xlim(52, 270)
    ax.set_ylim(79, 100.5)
    ax.legend(loc="lower right", ncol=2, frameon=True, columnspacing=1.0, handlelength=2.1)

    fig.suptitle(
        "Active Learning vs. Random Sampling Across 10 Paired Repetitions (648-Molecule Fixed Test Set)",
        fontsize=12.0, fontweight="bold", color=C_SLATE, y=0.975,
    )
    save_figure(fig, out_dir, "fig1_learning_curves")


def plot_fig2_parity_calibration(data: dict, out_dir: Path) -> None:
    preds_256 = data["preds_256"]

    fig = plt.figure(figsize=(11.5, 8.4))
    gs = GridSpec(2, 2, figure=fig, left=0.075, right=0.955, top=0.91, bottom=0.09, wspace=0.30, hspace=0.34)

    # Panels a & b: Parity plots for AL at 256 labels (per-molecule mean across 10 reps, colored by mean sigma_pred)
    for idx, (target, label, lims, ticks) in enumerate([
        ("HOMO", "a", (-18.7, -9.0), [-18, -16, -14, -12, -10]),
        ("LUMO", "b", (-13.6, -5.0), [-13, -11, -9, -7, -5]),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        style_axis(ax, grid_axis="both")
        add_panel_label(ax, label)

        runs = preds_256[("AL", target)]
        y_true = runs[0]["y_true"]
        y_pred_mean = np.mean([r["y_pred"] for r in runs], axis=0)
        std_mean = np.mean([r["std"] for r in runs], axis=0)

        # Single-run mean metrics (honest reported numbers)
        single_rmses = [np.sqrt(np.mean((r["y_pred"] - r["y_true"]) ** 2)) for r in runs]
        single_maes = [np.mean(np.abs(r["y_pred"] - r["y_true"])) for r in runs]
        single_r2s = [
            1.0 - np.sum((r["y_pred"] - r["y_true"]) ** 2) / np.sum((r["y_true"] - r["y_true"].mean()) ** 2)
            for r in runs
        ]

        grid = np.linspace(lims[0], lims[1], 100)
        ax.fill_between(grid, grid - 0.25, grid + 0.25, color="#94A3B8", alpha=0.14, zorder=1, label="±0.25 eV band")
        ax.plot(grid, grid, color="#111827", linestyle="--", lw=1.1, zorder=2)

        order = np.argsort(std_mean)
        sc = ax.scatter(
            y_true[order], y_pred_mean[order], c=std_mean[order],
            cmap="viridis", s=16, alpha=0.84, edgecolors="none",
            vmin=np.percentile(std_mean, 2), vmax=np.percentile(std_mean, 98),
            zorder=3,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.025, fraction=0.045)
        cbar.set_label(r"Mean $\sigma_{\mathrm{pred}}$ (eV)", fontsize=8.5, color=C_SLATE)
        cbar.ax.tick_params(labelsize=8)

        ax.text(
            0.04, 0.95,
            f"10-rep single-run mean:\n"
            f"RMSE = {np.mean(single_rmses):.3f} eV\n"
            f"MAE  = {np.mean(single_maes):.3f} eV\n"
            f"$R^2$   = {np.mean(single_r2s):.3f}",
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=8.3,
            color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", alpha=0.94, lw=0.8),
        )

        ax.set_title(f"{target} parity plot (AL, 256 labels)")
        ax.set_xlabel(f"DFT {target} (eV)")
        ax.set_ylabel(f"Predicted {target} (eV)")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")

    # Panel c: Reliability / Uncertainty calibration diagram (pooled 6,480 predictions per target & strategy)
    ax = fig.add_subplot(gs[1, 0])
    style_axis(ax, grid_axis="both")
    add_panel_label(ax, "c")

    nominal = np.linspace(0.05, 0.99, 40)
    z_vals = norm.ppf(0.5 + nominal / 2.0)
    ax.plot([0, 1], [0, 1], color="#111827", linestyle="--", lw=1.2, label="Ideal calibration", zorder=1)

    cal_specs = [
        ("AL", "HOMO", C_AL, "-", "AL — HOMO"),
        ("AL", "LUMO", C_AL_LIGHT, "--", "AL — LUMO"),
        ("random", "HOMO", C_RND, "-", "Random — HOMO"),
        ("random", "LUMO", C_RND_LIGHT, "--", "Random — LUMO"),
    ]
    for strat, target, color, ls, label in cal_specs:
        runs = preds_256[(strat, target)]
        abs_z = np.concatenate([np.abs(r["y_pred"] - r["y_true"]) / r["std"] for r in runs])
        observed = np.array([np.mean(abs_z <= z) for z in z_vals])
        miscal = float(np.trapezoid(np.abs(observed - nominal), nominal))
        ax.plot(nominal, observed, color=color, linestyle=ls, lw=2.1, label=f"{label} (area {miscal:.3f})", zorder=3)

    ax.axvline(0.95, color=C_MUTED, linestyle=":", lw=1.0, zorder=1)
    ax.text(0.935, 0.08, "95% CI", rotation=90, fontsize=8, color=C_MUTED, ha="right", va="bottom")
    ax.set_title("Gaussian uncertainty calibration (256 labels)")
    ax.set_xlabel("Expected confidence level")
    ax.set_ylabel("Observed fraction within interval")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel d: Tail-error suppression at 256 labels (RMSE, P95, P99, Max |error|)
    ax = fig.add_subplot(gs[1, 1])
    style_axis(ax, grid_axis="y")
    add_panel_label(ax, "d")

    stat_names = ["RMSE", "P95 |err|", "P99 |err|", "Max |err|"]
    # Show HOMO and LUMO side-by-side? Even cleaner: show pooled/separate HOMO & LUMO bars or LUMO/HOMO summary.
    # Let's plot grouped bars for AL vs Random for both HOMO (solid) and LUMO (hatched/lighter) or 4 groups x 2 (averaged across targets? No, keep targets distinct!).
    # Best clarity: 4 x-groups = ["HOMO\nP95", "HOMO\nMax", "LUMO\nP95", "LUMO\nMax"] with P99 too -> 6 groups: HOMO P95/P99/Max, LUMO P95/P99/Max!
    groups = [
        ("HOMO", "P95", lambda ae: float(np.percentile(ae, 95))),
        ("HOMO", "P99", lambda ae: float(np.percentile(ae, 99))),
        ("HOMO", "Max", lambda ae: float(np.max(ae))),
        ("LUMO", "P95", lambda ae: float(np.percentile(ae, 95))),
        ("LUMO", "P99", lambda ae: float(np.percentile(ae, 99))),
        ("LUMO", "Max", lambda ae: float(np.max(ae))),
    ]
    positions = np.array([0.0, 1.0, 2.0, 3.35, 4.35, 5.35])
    width = 0.36
    rng = np.random.default_rng(42)

    for g_idx, (target, sname, fn) in enumerate(groups):
        for s_idx, (strat, color, offset) in enumerate([
            ("AL", C_AL, -width / 2),
            ("random", C_RND, width / 2),
        ]):
            vals = np.array([fn(np.abs(r["y_pred"] - r["y_true"])) for r in preds_256[(strat, target)]])
            mean = vals.mean()
            sd = vals.std(ddof=1)
            xpos = positions[g_idx] + offset
            ax.bar(
                xpos, mean, width=width * 0.92,
                color=color, alpha=0.80, edgecolor="white", linewidth=0.7,
                label=strat if g_idx == 0 else None, zorder=2,
            )
            ax.errorbar(
                xpos, mean, yerr=sd, fmt="none",
                ecolor=C_SLATE, elinewidth=1.0, capsize=2.5, zorder=4,
            )
            jitter = rng.uniform(-0.07, 0.07, size=len(vals))
            ax.scatter(
                xpos + jitter, vals, s=11, color="white",
                edgecolor=color, linewidth=0.8, alpha=0.9, zorder=5,
            )

        # Annotate percentage drop for Max error
        if sname == "Max":
            al_vals = [fn(np.abs(r["y_pred"] - r["y_true"])) for r in preds_256[("AL", target)]]
            rd_vals = [fn(np.abs(r["y_pred"] - r["y_true"])) for r in preds_256[("random", target)]]
            al_m, rd_m = np.mean(al_vals), np.mean(rd_vals)
            pct = (al_m - rd_m) / rd_m * 100.0
            y_top = max(max(rd_vals), rd_m + np.std(rd_vals, ddof=1)) + 0.12
            ax.text(
                positions[g_idx], y_top, f"{pct:.0f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_AL,
            )

    all_max = max(
        float(np.max(np.abs(r["y_pred"] - r["y_true"])))
        for strat in ("AL", "random") for target in ("HOMO", "LUMO")
        for r in preds_256[(strat, target)]
    )
    ymax = math.ceil((all_max + 0.65) * 2) / 2
    ax.axvline(2.675, color="#D1D5DB", linestyle="-", lw=0.9)
    ax.text(1.0, ymax * 0.84, "HOMO", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_SLATE)
    ax.text(4.35, ymax * 0.84, "LUMO", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_SLATE)

    ax.set_title("Tail-error suppression at 256 labels")
    ax.set_xticks(positions)
    ax.set_xticklabels(["P95", "P99", "Max", "P95", "P99", "Max"])
    ax.set_ylabel("Absolute test error (eV)")
    ax.set_ylim(0, ymax)
    handles = [
        mpl.patches.Patch(facecolor=C_AL, alpha=0.80, label="Active learning (AL)"),
        mpl.patches.Patch(facecolor=C_RND, alpha=0.80, label="Random sampling"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, fontsize=8.2, frameon=True, columnspacing=1.2)

    fig.suptitle(
        "Prediction Accuracy, Uncertainty Calibration, and Tail-Error Reduction at 256 Labels",
        fontsize=12.0, fontweight="bold", color=C_SLATE, y=0.975,
    )
    save_figure(fig, out_dir, "fig2_parity_calibration")


def plot_fig3_acquisition_exploration(data: dict, out_dir: Path) -> None:
    molecules = data["molecules"]
    pool_ids = data["pool_ids"]
    sel_counts = data["sel_counts"]
    acq_by_round = data["acq_by_round"]

    fig = plt.figure(figsize=(13.6, 4.7))
    gs = GridSpec(1, 3, figure=fig, left=0.055, right=0.975, top=0.85, bottom=0.14, wspace=0.31)

    pool_h = np.array([molecules[m]["HOMO"] for m in pool_ids])
    pool_l = np.array([molecules[m]["LUMO"] for m in pool_ids])

    # Panel a: Chemical/energy space exploration (HOMO vs LUMO)
    ax = fig.add_subplot(gs[0, 0])
    style_axis(ax, grid_axis="both")
    add_panel_label(ax, "a", x=-0.16, y=1.10)

    ax.scatter(
        pool_h, pool_l, s=9, color=C_POOL, alpha=0.55,
        edgecolors="none", label=f"Candidate pool (n = {len(pool_ids):,})", zorder=1,
    )
    # Molecules selected by AL in >=3 of 10 independent runs
    freq_mids = [m for m, c in sel_counts["AL"].items() if c >= 3]
    freq_vals = np.array([sel_counts["AL"][m] for m in freq_mids])
    order = np.argsort(freq_vals)
    fh = np.array([molecules[freq_mids[i]]["HOMO"] for i in order])
    fl = np.array([molecules[freq_mids[i]]["LUMO"] for i in order])
    fv = freq_vals[order]

    sc = ax.scatter(
        fh, fl, c=fv, cmap="plasma_r", vmin=3, vmax=10,
        s=14 + 3.2 * fv, alpha=0.88, edgecolors="white", linewidths=0.35, zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.025, fraction=0.048)
    cbar.set_label("AL selection freq. (of 10 runs)", fontsize=8.3, color=C_SLATE)
    cbar.set_ticks([3, 5, 7, 10])
    cbar.ax.tick_params(labelsize=8)

    ax.text(
        0.04, 0.95,
        f"Consistent AL picks (≥5/10 runs):\n"
        f"AL = {sum(1 for c in sel_counts['AL'].values() if c >= 5)} molecules\n"
        f"Random = {sum(1 for c in sel_counts['random'].values() if c >= 5)} molecule",
        transform=ax.transAxes,
        ha="left", va="top", fontsize=8.0, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#D1D5DB", alpha=0.92, lw=0.8),
    )
    ax.set_title("AL targets energy-space boundaries")
    ax.set_xlabel("DFT HOMO (eV)")
    ax.set_ylabel("DFT LUMO (eV)")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, markerscale=1.4)

    # Panel b: Standardized radial distance from pool center in (HOMO, LUMO) space
    ax = fig.add_subplot(gs[0, 1])
    style_axis(ax, grid_axis="y")
    add_panel_label(ax, "b", x=-0.16, y=1.10)

    h_mu, h_sd = pool_h.mean(), pool_h.std()
    l_mu, l_sd = pool_l.mean(), pool_l.std()

    def radial_z(mids_list: list[str]) -> np.ndarray:
        hz = np.array([(molecules[m]["HOMO"] - h_mu) / h_sd for m in mids_list])
        lz = np.array([(molecules[m]["LUMO"] - l_mu) / l_sd for m in mids_list])
        return np.sqrt(hz ** 2 + lz ** 2)

    r_pool = radial_z(pool_ids)
    r_al = radial_z([m for m, c in sel_counts["AL"].items() for _ in range(c)])
    r_rd = radial_z([m for m, c in sel_counts["random"].items() for _ in range(c)])

    xgrid = np.linspace(0.0, 5.2, 240)
    for vals, color, ls, lw, fill_alpha, label in [
        (r_pool, "#64748B", ":", 1.6, 0.08, f"Full pool (median {np.median(r_pool):.2f})"),
        (r_rd, C_RND, "--", 2.0, 0.12, f"Random picks (median {np.median(r_rd):.2f})"),
        (r_al, C_AL, "-", 2.3, 0.18, f"AL picks (median {np.median(r_al):.2f})"),
    ]:
        kde = gaussian_kde(vals, bw_method=0.25)
        y = kde(xgrid)
        ax.fill_between(xgrid, 0, y, color=color, alpha=fill_alpha, linewidth=0)
        ax.plot(xgrid, y, color=color, linestyle=ls, lw=lw, label=label)

    al_h_sd = np.std([molecules[m]["HOMO"] for m, c in sel_counts["AL"].items() for _ in range(c)])
    al_l_sd = np.std([molecules[m]["LUMO"] for m, c in sel_counts["AL"].items() for _ in range(c)])
    ax.text(
        0.96, 0.54,
        f"Acquired energy spread:\n"
        f"HOMO SD: +{((al_h_sd / h_sd) - 1) * 100:.0f}% vs pool\n"
        f"LUMO SD: +{((al_l_sd / l_sd) - 1) * 100:.0f}% vs pool",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=8.0, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.8),
    )

    ax.set_title("Shift toward extreme-energy spacers")
    ax.set_xlabel("Standardized distance from pool center (σ)")
    ax.set_ylabel("Density")
    ax.set_xlim(0.0, 5.2)
    ax.set_ylim(0.0, None)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel c: Acquisition score decay across active-learning rounds
    ax = fig.add_subplot(gs[0, 2])
    style_axis(ax, grid_axis="y")
    add_panel_label(ax, "c", x=-0.16, y=1.10)

    rounds = [64, 128, 192]
    round_labels = [
        "Round 1\n" + r"(64 $\to$ 128)",
        "Round 2\n" + r"(128 $\to$ 192)",
        "Round 3\n" + r"(192 $\to$ 256)",
    ]
    round_data = [np.array(acq_by_round[r]) for r in rounds]
    pos = np.array([1, 2, 3])

    parts = ax.violinplot(round_data, positions=pos, widths=0.58, showmeans=False, showmedians=False, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(C_AL)
        body.set_edgecolor(C_AL)
        body.set_alpha(0.24)
        body.set_linewidth(1.0)

    bp = ax.boxplot(
        round_data, positions=pos, widths=0.18, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", linewidth=1.8),
        boxprops=dict(facecolor=C_AL, edgecolor=C_AL, alpha=0.9),
        whiskerprops=dict(color=C_AL, linewidth=1.2),
        capprops=dict(color=C_AL, linewidth=1.2),
    )

    means = [float(np.mean(arr)) for arr in round_data]
    ax.plot(pos, means, color=C_GOLD, marker="D", markersize=5.5, lw=1.8, linestyle="-",
            markeredgecolor="white", markeredgewidth=0.7, label="Round mean", zorder=5)
    for p, m, dx, dy in zip(pos, means, [0.16, 0.18, 0.16], [0.03, 0.035, 0.03]):
        ax.text(p + dx, m + dy, f"{m:.2f} eV", fontsize=8.2, fontweight="bold", color=C_SLATE, va="bottom")

    drop_pct = (means[-1] - means[0]) / means[0] * 100.0
    ax.text(
        0.96, 0.95,
        f"Top-64 score drop:\n{means[0]:.2f} " + r"$\to$" + f" {means[-1]:.2f} eV ({drop_pct:.0f}%)",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=8.1, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F9FAFB", edgecolor="#D1D5DB", lw=0.8),
    )

    ax.set_title("Uncertainty depletion across AL rounds")
    ax.set_xticks(pos)
    ax.set_xticklabels(round_labels)
    ax.set_ylabel(r"Acquired score $\sqrt{\sigma_H^2 + \sigma_L^2}$ (eV)")
    ax.set_ylim(0.28, 1.48)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Mechanism of Active Learning: Boundary Exploration and Uncertainty Depletion (10 Repetitions)",
        fontsize=12.0, fontweight="bold", color=C_SLATE, y=0.96,
    )
    save_figure(fig, out_dir, "fig3_acquisition_exploration")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "al_rep")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "processed" / "uris_molecules_v1.csv")
    parser.add_argument("--pool-ids", type=Path, default=ROOT / "data" / "splits" / "pool_ids_v1.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()

    configure_style()
    data = load_all_data(args.runs_dir, args.dataset, args.pool_ids)
    plot_fig1_learning_curves(data, args.out_dir)
    plot_fig2_parity_calibration(data, args.out_dir)
    plot_fig3_acquisition_exploration(data, args.out_dir)
    print(f"Saved publication figures to {args.out_dir}")


if __name__ == "__main__":
    main()
