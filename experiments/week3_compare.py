"""Week 3 experiment: static partition vs reassign-on-failure.

Runs both methods on every failure scenario over the same seeds, writes the
results CSVs, a markdown results table and a fresh-coverage-over-time plot,
and (optionally) a side-by-side demo GIF.

Usage (from the repo root):
    python -m experiments.week3_compare --seeds 20
    python -m experiments.week3_compare --seeds 20 --gif docs/media/week3_failure_demo.gif
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.runner import RunSettings, run_batch, simulate
from experiments.scenarios import SCENARIOS
from sim2d.animate import animate_compare

METHOD_ORDER = ("static", "reassign")
FAILURE_SCENARIOS = ("early", "mid", "late", "double")


def _nanmean(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else math.nan


def _nanmedian(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else math.nan


def _fmt(x, pct=False, digits=0):
    if math.isnan(x):
        return "–"
    return f"{x * 100:.1f}%" if pct else f"{x:.{digits}f}"


def results_table(all_rows) -> str:
    """Markdown table, one row per (scenario, method)."""
    head = ("| Scenario | Method | Fresh cov. after failure (mean) | (min) | Recovered | "
            "Recovery time (median) | Detections after failure | Next detection (median) | "
            "Failure detected after |\n|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for sc in FAILURE_SCENARIOS:
        for m in METHOD_ORDER:
            rows = all_rows[(sc, m)]
            n = len(rows)
            rec = [r["recovery_s"] for r in rows]
            n_rec = sum(not math.isnan(x) for x in rec)
            lines.append(
                f"| {sc} | {m} "
                f"| {_fmt(_nanmean([r['mean_fresh_after_failure'] for r in rows]), pct=True)} "
                f"| {_fmt(_nanmean([r['min_fresh_after_failure'] for r in rows]), pct=True)} "
                f"| {n_rec}/{n} "
                f"| {_fmt(_nanmedian(rec))} s "
                f"| {_fmt(_nanmean([r['detections_after_failure'] for r in rows]), digits=1)} "
                f"| {_fmt(_nanmedian([r['time_to_detect_after_failure_s'] for r in rows]))} s "
                f"| {_fmt(_nanmean([r['detect_latency_s'] for r in rows]), digits=1)} s |"
            )
    return head + "\n".join(lines) + "\n"


def plot_fresh(series_by_key, path: Path, horizon: float) -> None:
    """Fresh coverage over time, one panel per failure scenario, mean over seeds."""
    fig, axes = plt.subplots(1, len(FAILURE_SCENARIOS), figsize=(14, 3.4), sharey=True)
    styles = {"static": ("tab:red", "--"), "reassign": ("tab:blue", "-")}
    for ax, sc in zip(axes, FAILURE_SCENARIOS):
        for m in METHOD_ORDER:
            by_t = defaultdict(list)
            for row in series_by_key[(sc, m)]:
                by_t[row["t_s"]].append(row["fresh_coverage"])
            ts = sorted(by_t)
            colour, ls = styles[m]
            ax.plot(ts, [100 * sum(by_t[t]) / len(by_t[t]) for t in ts], ls, color=colour, label=m)
        for _, t_fail in SCENARIOS[sc]:
            ax.axvline(t_fail, color="grey", lw=0.8, ls=":")
        ax.set_title(f"{sc} failure" + (" (x2)" if len(SCENARIOS[sc]) > 1 else ""), fontsize=10)
        ax.set_xlabel("mission time (s)")
        ax.set_ylim(0, 102)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"fresh coverage (% seen in last {horizon:.0f} s)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Fresh coverage after a drone failure: static partition vs reassign-on-failure "
                 "(dotted line = failure)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_gif(path: str, seed: int, scenario: str, kind: str) -> None:
    s = RunSettings(scenario=scenario, failure_kind=kind, sim_overrides={"record_grid_every": 10})
    runs = {m: simulate(m, seed, s) for m in METHOD_ORDER}
    animate_compare(
        [runs[m][0] for m in METHOD_ORDER],
        ["Static partition (no reaction)", "Reassign on failure"],
        path, every=10, fps=12, fresh_horizon=s.fresh_horizon, dpi=70,
        declared=[runs[m][1].declared_failed for m in METHOD_ORDER],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--kind", default="battery", choices=("battery", "comms"))
    ap.add_argument("--out", default="experiments/results")
    ap.add_argument("--table", default="docs/results_week3.md")
    ap.add_argument("--plot", default="docs/media/week3_fresh_coverage.png")
    ap.add_argument("--gif", default=None, help="also write a side-by-side demo GIF here")
    ap.add_argument("--gif-seed", type=int, default=0)
    args = ap.parse_args()

    summaries, series = {}, {}
    for sc in FAILURE_SCENARIOS:
        settings = RunSettings(scenario=sc, failure_kind=args.kind)
        for m in METHOD_ORDER:
            rows, _, series_path = run_batch(m, range(args.seeds), args.out, settings)
            summaries[(sc, m)] = rows
            with series_path.open() as fh:
                series[(sc, m)] = [
                    {"t_s": float(r["t_s"]), "fresh_coverage": float(r["fresh_coverage"])}
                    for r in csv.DictReader(fh)
                ]
    table = results_table(summaries)
    header = (f"# Week 3 results: static vs reassign-on-failure\n\n"
              f"{args.seeds} seeds per row, 3 drones, 900 s mission, failure kind: {args.kind}. "
              f"Generated by `python -m experiments.week3_compare --seeds {args.seeds}`.\n\n")
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    Path(args.table).write_text(header + table)
    plot_fresh(series, Path(args.plot), RunSettings().fresh_horizon)
    print(table)
    print(f"wrote {args.table}\nwrote {args.plot}")
    if args.gif:
        make_gif(args.gif, args.gif_seed, "mid", args.kind)
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
