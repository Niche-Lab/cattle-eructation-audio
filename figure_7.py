"""
Figure 7: F1 of the four detectors, and the eructation vectors of the single-set detectors.

Before running:
    evaluate.py has written metrics.parquet, embedding.parquet and
    silhouette.parquet in --out.

Goal:
    Draw the F1 bars, the PC maps and the silhouette shuffle tests.

Outcome:
    <out>/figures/figure_7.pdf and .png.

Example:
    $ python figure_7.py \
        --config config.yaml
    wrote out/figures/figure_7.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataloader import load_config
from figure_style import (
    COLORS_SET,
    GRAY_LIGHT,
    GRAY_NULL,
    INK,
    SIZE_SMALL,
    WIDTH_DOUBLE,
    apply_style,
    label_model,
    mark_panel,
    save_figure,
    size_mm,
)

HEIGHT = 96.0
MODELS_MAP = ["SetRef", "Set24", "Set26"]
MODELS_F1 = [*MODELS_MAP, "SetAll"]
GROUPINGS = {
    "label_set": ("c", "Grouped by label set"),
    "animal": ("d", "Grouped by animal"),
}
BAR = 0.8
GAP_GROUP = 0.9
BINS = 60
# the axis of a histogram reaches this far above its tallest bar, for the score
HEADROOM = 1.45
SEED = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--config", "-c", type=Path,
        default=Path("config.yaml"),
        help="settings file",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=None,
        help="folder with the evaluate.py tables (default paths.out)",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Load the tables, draw the grid, and save.

    Example:
        $ python figure_7.py
        wrote out/figures/figure_7.pdf
    """
    args = parse_args()
    config = load_config(args.config, {"paths.out": args.out})
    path_out = Path(config["paths"]["out"])
    table_f1 = pd.read_parquet(path_out / "metrics.parquet")
    table_map = pd.read_parquet(path_out / "embedding.parquet")
    table_map = table_map[table_map["group"] == "eructation"]
    table_score = pd.read_parquet(path_out / "silhouette.parquet")
    apply_style()
    figure = draw_figure(table_f1, table_map, table_score)
    paths = save_figure(figure, path_out / "figures" / "figure_7")
    print(f"wrote {paths[0]}")


def draw_figure(
    table_f1: pd.DataFrame, table_map: pd.DataFrame, table_score: pd.DataFrame
) -> plt.Figure:
    """
    Draw the F1 bars, then one row of map and shuffle tests per single-set detector.

    Arguments:
        table_f1: metrics with model, label_set, fold, f1.
        table_map: embedding rows of eructations with pc1, pc2, share_pc1, share_pc2.
        table_score: silhouette rows.

    Returns:
        The figure.

    Example:
        >>> len(draw_figure(table_f1, table_map, table_score).axes)
        10
    """
    figure = plt.figure(figsize=size_mm(WIDTH_DOUBLE, HEIGHT))
    grid = figure.add_gridspec(
        len(MODELS_MAP),
        2 + len(GROUPINGS),
        width_ratios=[1.25, 1.15, 0.85, 0.85],
        left=0.105,
        right=0.985,
        top=0.86,
        bottom=0.1,
        wspace=0.16,
        hspace=0.42,
    )
    axis_f1 = figure.add_subplot(grid[:, 0])
    draw_f1(axis_f1, table_f1)
    table_score = table_score[
        table_score["grouping"].isin(GROUPINGS) & table_score["model"].isin(MODELS_MAP)
    ]
    limits = (
        float(np.floor(table_score["score"].min() * 10) / 10),
        float(np.ceil(table_score["score"].max() * 10) / 10),
    )
    axes = np.empty((len(MODELS_MAP), 1 + len(GROUPINGS)), dtype=object)
    for row, model in enumerate(MODELS_MAP):
        rows = table_map[table_map["model"] == model]
        axis = figure.add_subplot(grid[row, 1])
        draw_map(axis, rows)
        axis.set_xlabel(f"PC1 ({rows['share_pc1'].iloc[0] * 100:.1f}%)", labelpad=1.5)
        axis.set_ylabel(f"PC2 ({rows['share_pc2'].iloc[0] * 100:.1f}%)", labelpad=1.5)
        axis.text(
            -0.13,
            0.5,
            label_model(model),
            transform=axis.transAxes,
            rotation=90,
            ha="center",
            va="center",
            color=COLORS_SET[model],
        )
        axes[row, 0] = axis
        for column, grouping in enumerate(GROUPINGS, start=1):
            axis = figure.add_subplot(grid[row, column + 1])
            is_cell = (table_score["model"] == model) & (
                table_score["grouping"] == grouping
            )
            draw_null(
                axis,
                table_score[is_cell].sort_values("permutation")["score"].to_numpy(),
                limits,
            )
            axes[row, column] = axis
    axis_f1.set_title("F1 on each label set", fontweight="bold", pad=6)
    mark_panel(axis_f1, "a", 16.0)
    titles = [("b", "Eructations on PC1 and PC2"), *GROUPINGS.values()]
    for column, (letter, title) in enumerate(titles):
        axes[0, column].set_title(title, fontweight="bold", pad=6)
        mark_panel(axes[0, column], letter, 3.0 if column else 9.0)
    for column in range(1, 1 + len(GROUPINGS)):
        axes[-1, column].set_xlabel("Silhouette score")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, linewidth=0)
        for color in COLORS_SET.values()
    ]
    handles += [
        plt.Rectangle((0, 0), 1, 1, color=GRAY_LIGHT, linewidth=0),
        plt.Line2D([], [], color=INK, linewidth=1.2),
    ]
    shuffles = int(table_score["permutation"].max())
    names = [*COLORS_SET, f"{shuffles:,} shuffles of the groups", "Measured score"]
    figure.legend(
        handles,
        names,
        loc="upper center",
        ncol=5,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=1.4,
        bbox_to_anchor=(0.54, 1.0),
    )
    return figure


def draw_f1(axis: plt.Axes, table_f1: pd.DataFrame) -> None:
    """
    Draw horizontal F1 bars per detector and label set, with folds as dots.

    Arguments:
        axis: the panel.
        table_f1: metrics with model, label_set, fold, f1.

    Example:
        >>> draw_f1(axis, table_f1)
    """
    rng = np.random.default_rng(SEED)
    names = list(COLORS_SET)
    spots = []
    for group, model in enumerate(MODELS_F1):
        start = group * (len(names) + GAP_GROUP)
        spots.append(start + (len(names) - 1) / 2)
        for number, name in enumerate(names):
            y = start + number
            is_bar = (table_f1["model"] == model) & (table_f1["label_set"] == name)
            values = table_f1[is_bar]["f1"].to_numpy()
            if not len(values):
                continue
            mean, sd = values.mean(), values.std(ddof=1)
            axis.barh(y, mean, BAR, color=COLORS_SET[name], linewidth=0)
            axis.errorbar(
                mean, y, xerr=sd, color=INK, linewidth=0.7, capsize=1.4, capthick=0.7
            )
            shifts = rng.uniform(-BAR / 4, BAR / 4, len(values))
            axis.scatter(
                values,
                y + shifts,
                s=4,
                color=INK,
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
            axis.text(
                0.02,
                y,
                f"{mean:.3f} ± {sd:.3f}",
                ha="left",
                va="center",
                color="white",
                fontsize=SIZE_SMALL,
                fontweight="bold",
            )
    axis.set_yticks(spots, [label_model(model) for model in MODELS_F1])
    for label, model in zip(axis.get_yticklabels(), MODELS_F1):
        label.set_color(COLORS_SET.get(model, INK))
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(spots[-1] + len(names) / 2 + 0.2, spots[0] - len(names) / 2 - 0.2)
    axis.set_xlim(0, 1.0)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xlabel("F1")


def draw_map(axis: plt.Axes, rows: pd.DataFrame) -> None:
    """
    Draw the eructations of one detector on PC1 and PC2, colored by label set.

    Arguments:
        axis: the panel.
        rows: embedding rows of one detector.

    Example:
        >>> draw_map(axis, rows)
    """
    rows = rows.iloc[np.random.default_rng(SEED).permutation(len(rows))]
    axis.scatter(
        rows["pc1"],
        rows["pc2"],
        s=4.5,
        c=rows["label_set"].map(COLORS_SET),
        alpha=0.55,
        linewidths=0,
        rasterized=True,
    )
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_aspect("equal", adjustable="datalim")


def draw_null(axis: plt.Axes, scores: np.ndarray, limits: tuple) -> None:
    """
    Draw the shuffled scores, the measured score and its p-value.

    Arguments:
        axis: the panel.
        scores: measured score first, then the shuffles.
        limits: score axis range.

    Example:
        >>> draw_null(axis, scores, (-0.6, 0.4))
    """
    measured, shuffled = scores[0], scores[1:]
    p = (1 + int((shuffled >= measured).sum())) / len(scores)
    axis.hist(shuffled, bins=BINS, range=limits, color=GRAY_LIGHT, linewidth=0)
    axis.axvline(measured, color=INK, linewidth=1.2)
    axis.set_xlim(*limits)
    axis.set_ylim(0, axis.get_ylim()[1] * HEADROOM)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    words = f"score {measured:.2f}\np = {p:.3f}".replace("-", "−")
    reach = max(measured, np.quantile(shuffled, 0.95))
    is_left = reach > limits[0] + 0.7 * (limits[1] - limits[0])
    axis.text(
        0.02 if is_left else 0.98,
        0.98,
        words,
        transform=axis.transAxes,
        ha="left" if is_left else "right",
        va="top",
        fontsize=SIZE_SMALL,
        color=INK,
    )
    axis.spines["bottom"].set_color(GRAY_NULL)


if __name__ == "__main__":
    main()
