#!/usr/bin/env python3
"""Summarize the replicated AL runs: mean and standard deviation per strategy and budget.

    python scripts/summarize_al_rep.py

Reads every run folder under outputs/al_rep/ and writes a new folder
outputs/al_rep_summary/<UTC timestamp>/. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (64, 128, 192, 256)
STRATEGIES = ("AL", "random")
METRICS = (
    "homo_rmse_ev", "homo_mae_ev", "lumo_rmse_ev", "lumo_mae_ev", "homo_coverage_95", "lumo_coverage_95",
)
COLORS = ("#2563eb", "#dc2626", "#059669", "#9333ea")


def svg_chart(path: Path, title: str, ylabel: str, series: list[tuple[str, list[float], list[float]]]) -> None:
    """series: (label, means, sds), one value per budget. Draws mean lines with a ±1 SD band."""
    width, height = 760, 460
    left, right, top, bottom = 78, 28, 56, 110
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = max(mean + sd for _, means, sds in series for mean, sd in zip(means, sds)) * 1.12

    def x(index: int) -> float:
        return left + index * plot_w / (len(BUDGETS) - 1)

    def y(value: float) -> float:
        return top + (ymax - max(value, 0.0)) / ymax * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>',
    ]
    for tick in range(6):
        value = ymax * tick / 5
        out.append(f'<line x1="{left}" y1="{y(value):.2f}" x2="{width - right}" y2="{y(value):.2f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{left - 10}" y="{y(value) + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.3g}</text>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#374151"/>')
    out.append(f'<line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#374151"/>')
    for index, budget in enumerate(BUDGETS):
        out.append(f'<text x="{x(index):.2f}" y="{height - bottom + 22}" text-anchor="middle" font-family="sans-serif" font-size="12">{budget}</text>')
    out.append(f'<text x="{left + plot_w / 2:.2f}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="13">Labelled molecules</text>')
    out.append(f'<text transform="translate(20 {top + plot_h / 2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{ylabel}</text>')
    for sidx, (label, means, sds) in enumerate(series):
        color = COLORS[sidx]
        upper = [f"{x(i):.2f},{y(m + s):.2f}" for i, (m, s) in enumerate(zip(means, sds))]
        lower = [f"{x(i):.2f},{y(m - s):.2f}" for i, (m, s) in enumerate(zip(means, sds))]
        out.append(f'<polygon points="{" ".join(upper + lower[::-1])}" fill="{color}" fill-opacity="0.15"/>')
        points = " ".join(f"{x(i):.2f},{y(m):.2f}" for i, m in enumerate(means))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for i, m in enumerate(means):
            out.append(f'<circle cx="{x(i):.2f}" cy="{y(m):.2f}" r="4" fill="{color}"/>')
        legend_x = left + (sidx % 2) * 255
        legend_y = top + plot_h + 44 + (sidx // 2) * 17
        out.append(f'<line x1="{legend_x}" y1="{legend_y - 4}" x2="{legend_x + 22}" y2="{legend_y - 4}" stroke="{color}" stroke-width="2.5"/>')
        out.append(f'<text x="{legend_x + 28}" y="{legend_y}" font-family="sans-serif" font-size="11">{label} (mean ± 1 SD)</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "outputs" / "al_rep")
    parser.add_argument("--out-root", type=Path, default=ROOT / "outputs" / "al_rep_summary")
    args = parser.parse_args()

    per_rep = []
    seen = {}
    for run_dir in sorted(path for path in args.runs_dir.iterdir() if path.is_dir()):
        settings = json.loads((run_dir / "settings.json").read_text())
        with open(run_dir / "metrics.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(BUDGETS):
            print(f"skipped incomplete run ({len(rows)}/{len(BUDGETS)} rows): {run_dir.name}")
            continue
        key = (settings["rep"], settings["strategy"])
        if key in seen:
            raise SystemExit(f"two complete runs for rep {key[0]} {key[1]}: {seen[key]} and {run_dir.name}")
        seen[key] = run_dir.name
        for row in rows:
            per_rep.append({"rep": settings["rep"], "run_folder": run_dir.name, **row})
    print(f"complete runs: {len(seen)}")

    out_dir = args.out_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True)

    with open(out_dir / "per_rep.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_rep[0].keys()))
        writer.writeheader()
        writer.writerows(per_rep)

    # Standard deviation is the sample SD (n - 1) over repetitions.
    summary = {}
    for strategy in STRATEGIES:
        for budget in BUDGETS:
            rows = [row for row in per_rep if row["strategy"] == strategy and int(row["labels"]) == budget]
            record = {"strategy": strategy, "labels": budget, "n": len(rows)}
            for metric in METRICS:
                values = [float(row[metric]) for row in rows]
                record[f"{metric}_mean"] = statistics.mean(values)
                record[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
            summary[(strategy, budget)] = record

    with open(out_dir / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(next(iter(summary.values())).keys()))
        writer.writeheader()
        writer.writerows(summary.values())

    def series(label: str, strategy: str, metric: str) -> tuple[str, list[float], list[float]]:
        return (
            label,
            [summary[(strategy, budget)][f"{metric}_mean"] for budget in BUDGETS],
            [summary[(strategy, budget)][f"{metric}_sd"] for budget in BUDGETS],
        )

    for target in ("homo", "lumo"):
        svg_chart(
            out_dir / f"{target}_rmse.svg", f"{target.upper()} RMSE vs labelled molecules", "RMSE (eV)",
            [series(strategy, strategy, f"{target}_rmse_ev") for strategy in STRATEGIES],
        )
    for name, title, suffix, ylabel in (
        ("mae", "HOMO/LUMO MAE vs labelled molecules", "mae_ev", "MAE (eV)"),
        ("coverage_95", "HOMO/LUMO 95% predictive coverage", "coverage_95", "Coverage"),
    ):
        svg_chart(out_dir / f"{name}.svg", title, ylabel, [
            series(f"{target.upper()} {strategy}", strategy, f"{target}_{suffix}")
            for target in ("homo", "lumo") for strategy in STRATEGIES
        ])

    print(f"wrote {out_dir}")
    for record in summary.values():
        print(
            f"{record['strategy']:>6} {record['labels']:>3} n={record['n']:<2} "
            f"HOMO RMSE {record['homo_rmse_ev_mean']:.3f} ± {record['homo_rmse_ev_sd']:.3f}  "
            f"LUMO RMSE {record['lumo_rmse_ev_mean']:.3f} ± {record['lumo_rmse_ev_sd']:.3f}"
        )


if __name__ == "__main__":
    main()
