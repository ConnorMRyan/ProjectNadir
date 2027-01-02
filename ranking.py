"""Ranks the optimizers in a results file and draws the charts.

run_benchmark.py does this after every run. To do it again for an older file:
    python ranking.py benchmark_results/benchmark_results_123.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # Only writes files, so it needs no display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from benchmark_config import function_properties

SOLVED_ERROR = 0.01  # A trial counts as solved this close to the true minimum.
ERROR_FLOOR = 1e-8   # Errors below this are tied: the difference is rounding.

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#2370cd"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f6fa", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac"])


def load_results(path):
    """Read a results file. A failed trial gets an infinite error, so it ranks last."""
    df = pd.read_csv(path)
    df["function"] = df["function_name"].str.rsplit("_", n=1).str[0]
    df["error"] = pd.to_numeric(df["error"], errors="coerce").where(df["status"] == "PASS").fillna(np.inf)
    df["solved"] = df["error"] <= SOLVED_ERROR
    return df


def ranked_trials(df):
    """Keep the noise-free problems that every optimizer in the file ran, so all are judged on the same set."""
    noisy = [name for name, props in function_properties.items() if props.get("noisy")]
    df = df[~df["function"].isin(noisy)]
    runs = df.groupby("function_name")["optimizer"].nunique()
    return df[df["function_name"].isin(runs.index[runs == df["optimizer"].nunique()])]


def rank_optimizers(df, resamples=1000):
    """Rank by average place over all problems (a function in one dimension), best first.

    On each problem, optimizers are placed by their median error over the trials. The place
    range covers 90% of the rankings you get by redrawing the set of functions at random:
    optimizers whose ranges overlap are not clearly different.
    """
    df = ranked_trials(df)
    if df.empty:
        return pd.DataFrame()
    errors = df.assign(error=df["error"].clip(lower=ERROR_FLOOR)).pivot_table(
        index=["function", "function_name"], columns="optimizer", values="error", aggfunc="median")
    places = errors.rank(axis=1)

    by_function = places.groupby("function")
    sums, counts = by_function.sum().to_numpy(), by_function.size().to_numpy()
    rng = np.random.default_rng(0)
    picks = rng.integers(len(sums), size=(resamples, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)[:, None]
    low, high = np.percentile(pd.DataFrame(means).rank(axis=1).to_numpy(), [5, 95], axis=0)

    groups = df.groupby("optimizer")
    table = pd.DataFrame({
        "average_place": places.mean(),
        "rank_low": pd.Series(np.floor(low), places.columns).astype(int),
        "rank_high": pd.Series(np.ceil(high), places.columns).astype(int),
        "solved_pct": 100 * groups["solved"].mean(),
        "func_evals": groups["func_evals"].median(),
        "grad_evals": groups["grad_evals"].median(),
        "median_runtime_s": groups["runtime_s"].median(),
        "failed_trials": groups["status"].agg(lambda s: (s != "PASS").sum()),
    }).sort_values("average_place")
    table.insert(0, "rank", table["average_place"].rank(method="min").astype(int))
    return table


def style_axes(ax):
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=MUTED)


def draw_ranking(table, path, subtitle):
    """Average place for each optimizer, best at the top."""
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(table) + 1.5), layout="constrained")
    y = np.arange(len(table))
    ax.barh(y, table["average_place"], height=0.6, color=BLUE)
    for i, row in enumerate(table.itertuples()):
        ax.text(row.average_place + 0.1, i, f"{row.average_place:.1f}", va="center", color=INK, fontsize=9)
    style_axes(ax)
    ax.set_yticks(y, table.index, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, len(table) + 0.5)
    ax.set_xlabel("Average place over all problems (lower is better)", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Optimizer ranking", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    ax.set_title(subtitle, loc="left", color=MUTED, fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def draw_solved_grid(df, order, path, dim):
    """Share of trials solved, for each optimizer and function in one dimension."""
    df = df[df["dim"] == dim]
    grid = 100 * df.pivot_table(index="optimizer", columns="function", values="solved", aggfunc="mean")
    grid = grid.reindex([name for name in order if name in grid.index])
    grid = grid[grid.mean().sort_values(ascending=False, kind="stable").index]

    fig, ax = plt.subplots(figsize=(0.55 * len(grid.columns) + 2.6, 0.36 * len(grid) + 2.6), layout="constrained")
    ax.pcolormesh(np.ma.masked_invalid(grid), cmap=BLUES, vmin=0, vmax=100, edgecolors="white", linewidth=2)
    for (row, col), value in np.ndenumerate(grid.to_numpy()):
        text = "–" if np.isnan(value) else f"{value:.0f}"
        ax.text(col + 0.5, row + 0.5, text, ha="center", va="center", fontsize=8,
                color="white" if value > 55 else INK)
    style_axes(ax)
    ax.set_xticks(np.arange(len(grid.columns)) + 0.5, grid.columns, rotation=90, color=INK)
    ax.set_yticks(np.arange(len(grid)) + 0.5, grid.index, color=INK)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    fig.suptitle(f"Trials solved in {dim} dimensions (%)", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    ax.set_xlabel(f"Solved means within {SOLVED_ERROR} of the true minimum. A dash means not run: no gradient.",
                  color=MUTED, fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def report(results_path):
    """Print the ranking, and save it and the charts next to the results file."""
    df = load_results(results_path)
    table = rank_optimizers(df)
    if table.empty:
        print("Nothing to rank: no noise-free function was run by every optimizer.")
        return table

    kept = ranked_trials(df)
    subtitle = (f"{kept['function_name'].nunique()} problems from {kept['function'].nunique()} functions, "
                f"{kept['trial'].nunique()} trials each")
    shown = table.assign(likely_rank=table["rank_low"].astype(str) + "-" + table["rank_high"].astype(str))
    shown = shown[["rank", "likely_rank", "average_place", "solved_pct", "func_evals", "grad_evals",
                   "median_runtime_s", "failed_trials"]]
    print(subtitle)
    print(shown.round({"average_place": 1, "solved_pct": 0, "median_runtime_s": 3}).to_string())

    base = os.path.splitext(results_path)[0]
    table.to_csv(f"{base}_ranking.csv")
    draw_ranking(table, f"{base}_ranking.png", subtitle)
    for dim in sorted(df["dim"].unique()):
        draw_solved_grid(df, table.index, f"{base}_solved_{dim}d.png", dim)
    print(f"\nSaved {base}_ranking.csv, {base}_ranking.png and a {base}_solved_<dim>d.png for each dimension.")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank the optimizers in a results file and draw the charts.")
    parser.add_argument("results", help="A CSV file written by run_benchmark.py.")
    report(parser.parse_args().results)
