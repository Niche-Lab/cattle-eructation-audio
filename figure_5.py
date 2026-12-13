"""
Figure 5: the three features of eructations and of their window nulls in six octave bands.

Before running:
    evaluate.py --steps features has written window_null.parquet and
    band_tests.parquet in --out.

Goal:
    Draw the animal means with one standard error and the Holm-corrected stars.

Outcome:
    <out>/figures/figure_5.pdf and .png.

Example:
    $ python figure_5.py \
        --config config.yaml
    wrote out/figures/figure_5.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects

from dataloader import load_config
from figure_style import (
    COLORS_SET,
    GRAY_NULL,
    INK,
    WIDTH_DOUBLE,
    apply_style,
    mark_panel,
    save_figure,
    size_mm,
)

HEIGHT = 98.0
ROWS = {
    "level": ("a", "Level above the\nquiet level (dB)", 1.0),
    "share": ("b", "Share of the\nenergy (%)", 100.0),
    "periodic": ("c", "Periodic\nframes (%)", 100.0),
}
SHIFTS = {"null": -0.11, "burp": 0.11}
STARS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))
HALO = patheffects.withStroke(linewidth=2.2, foreground="white")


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
    Average the features by animal, draw the grid, and save.

    Example:
        $ python figure_5.py
        wrote out/figures/figure_5.pdf
    """
    args = parse_args()
    config = load_config(args.config, {"paths.out": args.out})
    path_out = Path(config["paths"]["out"])
    bands = list(config["features"]["bands"])
    table_band = summarize_bands(
        pd.read_parquet(path_out / "window_null.parquet"), bands
    )
    tests = pd.read_parquet(path_out / "band_tests.parquet")
    stars = tests.set_index(["quantity", "label_set", "band"])["p_holm"].map(name_stars)
    apply_style()
    figure = draw_figure(table_band, bands, stars)
    paths = save_figure(figure, path_out / "figures" / "figure_5")
    print(f"wrote {paths[0]}")


def summarize_bands(table: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Average each quantity by animal, then over animals.

    Arguments:
        table: window_null rows.
        bands: band names.

    Returns:
        mean, sem, count by quantity, label_set, kind, band.

    Example:
        >>> summarize_bands(table, bands).loc[("share", "Set26", "burp", "20_160"), "count"]
        12
    """
    keys = ["label_set", "kind", "animal"]
    parts = {}
    for quantity, (_, _, factor) in ROWS.items():
        columns = {f"{quantity}_{band}": band for band in bands}
        means = table.groupby(keys)[list(columns)].mean() * factor
        long = means.rename(columns=columns).stack().rename("value")
        long.index = long.index.set_names("band", level=-1)
        parts[quantity] = long.groupby(["label_set", "kind", "band"]).agg(
            ["mean", "sem", "count"]
        )
    return pd.concat(parts, names=["quantity"])


def name_stars(p_holm: float) -> str:
    """
    Give the star mark of a corrected p-value.

    Arguments:
        p_holm: corrected p-value.

    Returns:
        "***", "**", "*" or "".

    Example:
        >>> name_stars(0.004)
        '**'
    """
    for limit, stars in STARS:
        if p_holm < limit:
            return stars
    return ""


def draw_figure(table_band: pd.DataFrame, bands: list, stars: pd.Series) -> plt.Figure:
    """
    Draw the 3 x 3 grid of quantities by label set.

    Arguments:
        table_band: from summarize_bands.
        bands: band names in order.
        stars: star mark by quantity, label set, band.

    Returns:
        The figure.

    Example:
        >>> len(draw_figure(table_band, bands, stars).axes)
        9
    """
    figure, axes = plt.subplots(
        len(ROWS),
        len(COLORS_SET),
        figsize=size_mm(WIDTH_DOUBLE, HEIGHT),
        sharex=True,
        sharey="row",
    )
    xs = np.arange(len(bands))
    for row, (quantity, (letter, label, _)) in enumerate(ROWS.items()):
        for column, name in enumerate(COLORS_SET):
            axis = axes[row, column]
            rows = table_band.loc[(quantity, name)]
            for kind, color in (("null", GRAY_NULL), ("burp", COLORS_SET[name])):
                values = rows.loc[kind].reindex(bands)
                text = "Nulls" if kind == "null" else f"{name} eructations"
                axis.errorbar(
                    xs + SHIFTS[kind],
                    values["mean"],
                    values["sem"],
                    color=color,
                    marker="o",
                    markersize=4.8,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    linewidth=1.0,
                    elinewidth=0.7,
                    capsize=1.4,
                    capthick=0.7,
                    label=text,
                )
            tops = (rows["mean"] + rows["sem"]).groupby(level="band").max()
            for x, band in zip(xs, bands):
                axis.annotate(
                    stars.loc[(quantity, name, band)],
                    (x, tops.loc[band]),
                    xytext=(0, 2.5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=INK,
                    path_effects=[HALO],
                )
            axis.grid(axis="y", color="#e6e6e6", linewidth=0.5)
            axis.set_axisbelow(True)
            if row == 0:
                count = int(rows["count"].max())
                axis.set_title(
                    f"{name} (N = {count} animals)",
                    color=COLORS_SET[name],
                    fontweight="bold",
                    pad=14,
                )
                axis.legend(loc="upper right", handlelength=1.6, borderaxespad=0.2)
            if column == 0:
                axis.set_ylabel(label)
        axes[row, 0].set_ylim(bottom=0)
    axes[0, 0].set_xticks(xs, [band.replace("_", "–") for band in bands])
    for axis in axes[-1]:
        axis.tick_params(axis="x", labelrotation=40)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
            tick.set_rotation_mode("anchor")
        axis.set_xlabel("Octave band F (Hz)")
    figure.subplots_adjust(
        left=0.085, right=0.99, top=0.90, bottom=0.155, wspace=0.12, hspace=0.2
    )
    for row, (letter, _, _) in enumerate(ROWS.values()):
        mark_panel(axes[row, 0], letter, 13.0)
    figure.align_ylabels(axes[:, 0])
    return figure


if __name__ == "__main__":
    main()
