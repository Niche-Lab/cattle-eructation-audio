"""
Figure 4: the labeled eructations by animal and time of day, and the detections per hour.

Before running:
    The release (Hub or --local-dir). A detection row of Infer24 and Infer26
    names in window the sound file it was found in, a one-hour recording, and
    its event is in s from the start of that file:
       trial animal          time_realworld                  window  \
    0  Trial24   c2K4 2024-05-10 14:55:14.400  t1-c2K4-r1-240510-1445
    1  Trial24   c2K4 2024-05-10 14:57:09.600  t1-c2K4-r1-240510-1445
    2  Trial24   c2K4 2024-05-10 15:06:47.360  t1-c2K4-r1-240510-1445
                    event
    0     [614.4, 615.04]
    1     [729.6, 730.24]
    2  [1307.36, 1307.84]
    The one-hour recordings are not part of the release, so every recording
    counts as figures.recording_hours long; --recordings takes a table of
    exact lengths (window, duration_s), such as the one inference.py writes,
    when you have one.

Goal:
    Draw the composition of the labels and the daily pattern of detections.

Outcome:
    <out>/figures/figure_4.pdf and .png.

Example:
    $ python figure_4.py \
        --config config.yaml
    wrote out/figures/figure_4.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.patches import Patch, Rectangle

from dataloader import Release, load_config, locate_detections, read_file
from figure_style import (
    COLORS_TRIAL,
    INK,
    SIZE_LETTER,
    SIZE_SMALL,
    WIDTH_DOUBLE,
    apply_style,
    label_model,
    save_figure,
    size_mm,
)

HEIGHT = 265.0
ROWS_HOURS = 9
TRIALS = ["Trial24", "Trial26"]
YEARS = {"Trial24": 2024, "Trial26": 2026}
RECORDED_MIN_H = 1.0
SECTIONS = ["06-10", "10-14", "14-18", "18-22", "22-02", "02-06"]
HOUR_FIRST = 6
HOURS_SECTION = 4
STEPS_SECTION = (0.62, 0.95, 0.8, 0.45, 0.12, 0.28)
PALETTE_ANIMAL = ["#3f7d3a", "#d2352c", "#615EDE", "#EAAE35"]
PALETTE_ANIMAL += ["#FF7CA2", "#18D5E7", "#B85516", "#5ECD8C"]
HATCHES = ["", "/////", "...."]
HATCH_COLOR = "#ffffff99"
SQUARE = 0.012
BAR = 0.72


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--config", "-c", type=Path,
        default=Path("config.yaml"),
        help="settings file",
    )
    p.add_argument(
        "--local-dir", "-l", type=Path,
        default=None,
        help="release folder with data/<file>.parquet, instead of the Hub",
    )
    p.add_argument(
        "--recordings", "-r", type=Path,
        default=None,
        help="table with window and duration_s; default figures.recording_hours",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=None,
        help="output folder (default paths.out)",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Count the eructations and the hourly detections, draw, and save.

    Example:
        $ python figure_4.py
        wrote out/figures/figure_4.pdf
    """
    args = parse_args()
    config = load_config(
        args.config, {"data.local_dir": args.local_dir, "paths.out": args.out}
    )
    counts = count_burps(Release(config).events)
    table_hour = average_hours(config, args.recordings)
    apply_style()
    figure = draw_figure(counts, table_hour)
    paths = save_figure(figure, Path(config["paths"]["out"]) / "figures" / "figure_4")
    print(f"wrote {paths[0]}")


def count_burps(events: pd.DataFrame) -> dict:
    """
    Count the eructations of each trial by animal and 4 h section of the day.

    Arguments:
        events: release eructations with trial, animal and time_realworld
            (clock time at the start of the eructation).

    Returns:
        {trial: animals x sections counts}; the section of an eructation is
        the one that holds the clock hour at which the eructation starts.

    Example:
        >>> events[["trial", "animal", "time_realworld"]].head(3)
             trial animal          time_realworld
        0  Trial24   c2K4 2024-05-11 14:46:40.840
        1  Trial24   c2K4 2024-05-11 15:25:19.860
        2  Trial24   c2K4 2024-05-12 02:08:33.290
        >>> count_burps(events)["Trial26"].shape
        (12, 6)
    """
    hours = events["time_realworld"].dt.hour
    index = ((hours - HOUR_FIRST) % 24) // HOURS_SECTION
    events = events.assign(section=[SECTIONS[i] for i in index])
    counts = {}
    for trial in TRIALS:
        rows = events[events["trial"] == trial]
        table = pd.crosstab(rows["animal"], rows["section"])
        counts[trial] = table.reindex(columns=SECTIONS, fill_value=0).sort_index()
    return counts


def average_hours(config: dict, path_recordings: Path | None) -> pd.DataFrame:
    """
    Average the detections per hour of recording over the animals of each trial.

    Arguments:
        config: the settings.
        path_recordings: optional table of recording lengths: window, duration_s.

    Returns:
        One row per trial and clock hour: animals, mean_per_h, se_per_h. A
        recording is a sound file that the detections name; it starts at the
        clock time of a detection minus the seconds of that detection in the
        file, and lasts figures.recording_hours or its length in the table. A
        recording without detection is in no row and adds no time, and one
        whose clock is not of the year of its trial is left out. The time of
        each recording is cut at the clock hours; an animal counts at a clock
        hour when its recordings cover at least RECORDED_MIN_H hours of it,
        with its detections of that hour divided by those hours.

    Example:
        >>> average_hours(config, None).head(3).round(2)
             trial  hour  animals  mean_per_h  sd_per_h  se_per_h
        0  Trial24     0       30       54.38     10.57      1.93
        1  Trial24     1       30       46.44      9.98      1.82
        2  Trial24     2       30       44.45     10.31      1.88
    """
    columns = ["trial", "animal", "time_realworld", "window", "event"]
    names = config["data"]["infer_files"]
    table = pd.concat([read_file(config, n, columns) for n in names], ignore_index=True)
    table = table.join(locate_detections(table))
    offsets = pd.to_timedelta(table["start_s"], unit="s")
    table["time_start"] = table["time_realworld"] - offsets
    recordings = table.groupby(["trial", "animal", "sound"])["time_start"].min()
    recordings = recordings.dt.floor("s").reset_index()
    recordings["duration_s"] = config["figures"]["recording_hours"] * 3600
    if path_recordings:
        lengths = pd.read_parquet(path_recordings).set_index("window")["duration_s"]
        recordings["duration_s"] = recordings["sound"].map(lengths)
    is_clock = recordings["time_start"].dt.year == recordings["trial"].map(YEARS)
    recordings = recordings[is_clock]
    table = table[table["sound"].isin(recordings["sound"])]
    keys = ["trial", "animal", "hour"]
    recorded = spread_hours(recordings).groupby(keys)["recorded_s"].sum()
    detections = table.assign(hour=table["time_realworld"].dt.hour).groupby(keys).size()
    rates = pd.DataFrame({"recorded_s": recorded, "detections": detections}).fillna(0)
    rates = rates.reset_index()
    rates["rate_per_h"] = rates["detections"] / (rates["recorded_s"] / 3600)
    kept = rates[rates["recorded_s"] / 3600 >= RECORDED_MIN_H]
    table_hour = kept.groupby(["trial", "hour"])["rate_per_h"].agg(
        animals="size", mean_per_h="mean", sd_per_h="std"
    )
    table_hour["se_per_h"] = table_hour["sd_per_h"] / np.sqrt(table_hour["animals"])
    return table_hour.reset_index()


def spread_hours(recordings: pd.DataFrame) -> pd.DataFrame:
    """
    Cut each recording at the clock hours it crosses.

    Arguments:
        recordings: trial, animal, time_start, duration_s.

    Returns:
        One row per piece: trial, animal, hour, recorded_s.

    Example:
        >>> spread_hours(recordings)["recorded_s"].sum() > 0
        True
    """
    rows = []
    for row in recordings.itertuples():
        start = row.time_start
        end = start + pd.Timedelta(seconds=row.duration_s)
        while start < end:
            stop = min(start.floor("h") + pd.Timedelta(hours=1), end)
            rows.append(
                (row.trial, row.animal, start.hour, (stop - start).total_seconds())
            )
            start = stop
    return pd.DataFrame(rows, columns=["trial", "animal", "hour", "recorded_s"])


def draw_figure(counts: dict, table_hour: pd.DataFrame) -> plt.Figure:
    """
    Draw two panels per trial and the hourly panel.

    Arguments:
        counts: from count_burps.
        table_hour: from average_hours.

    Returns:
        The figure.

    Example:
        >>> len(draw_figure(counts, table_hour).axes)
        5
    """
    heights = []
    for trial in TRIALS:
        heights += [len(SECTIONS), counts[trial].shape[0]]
    heights.append(ROWS_HOURS)
    figure, axes = plt.subplots(
        5,
        1,
        figsize=size_mm(WIDTH_DOUBLE, HEIGHT),
        gridspec_kw={"height_ratios": [h + 4 for h in heights]},
    )
    cmap = colormaps["inferno"]
    colors_section = {s: cmap(v) for s, v in zip(SECTIONS, STEPS_SECTION)}
    for index, trial in enumerate(TRIALS):
        colors_animal = pick_animal_colors(counts[trial].index)
        draw_by_section(axes[2 * index], counts[trial], colors_animal, trial)
        draw_by_animal(
            axes[2 * index + 1], counts[trial], colors_section, colors_animal, trial
        )
    draw_hours(axes[4], table_hour)
    for axis, letter in zip(axes, "abcde"):
        axis.text(
            -0.07,
            1.02,
            letter,
            transform=axis.transAxes,
            fontsize=SIZE_LETTER,
            fontweight="bold",
            va="bottom",
        )
    handles = [Patch(color=color, label=name) for name, color in colors_section.items()]
    figure.legend(
        handles=handles,
        title="Section of the day (start of the eructation)",
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 1.0),
        title_fontsize=SIZE_SMALL,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.2)
    return figure


def pick_animal_colors(animals: pd.Index) -> dict:
    """
    Give each animal a color, then the colors again with lines or dots.

    Arguments:
        animals: sorted tags.

    Returns:
        {animal: (color, hatch)}.

    Example:
        >>> pick_animal_colors(pd.Index([f"a{n:02d}" for n in range(10)]))["a09"]
        ('#d2352c', '/////')
    """
    size = len(PALETTE_ANIMAL)
    paints = {}
    for place, animal in enumerate(animals):
        turn = place // size
        hatch = HATCHES[0] if turn == 0 else HATCHES[1 if turn % 2 else 2]
        paints[animal] = (PALETTE_ANIMAL[place % size], hatch)
    return paints


def draw_by_section(
    axis: plt.Axes, table: pd.DataFrame, colors_animal: dict, trial: str
) -> None:
    """
    Draw one bar per section of the day, split by animal.

    Arguments:
        axis: the panel.
        table: animals x sections.
        colors_animal: from pick_animal_colors.
        trial: the trial.

    Example:
        >>> draw_by_section(axis, counts["Trial24"], colors, "Trial24")
    """
    positions = np.arange(len(SECTIONS))
    left = np.zeros(len(SECTIONS))
    for animal, row in table.iterrows():
        values = row[SECTIONS].to_numpy()
        color, hatch = colors_animal[animal]
        axis.barh(
            positions,
            values,
            left=left,
            height=BAR,
            color=color,
            hatch=hatch,
            hatchcolor=HATCH_COLOR,
            edgecolor="white",
            linewidth=0.3,
        )
        left += values
    write_totals(axis, positions, left, table.to_numpy().sum())
    finish_axis(axis, positions, SECTIONS, left.max())
    axis.set_title(
        f"{trial}: eructations by section of the day, colored by animal", loc="left"
    )


def draw_by_animal(
    axis: plt.Axes,
    table: pd.DataFrame,
    colors_section: dict,
    colors_animal: dict,
    trial: str,
) -> None:
    """
    Draw one bar per animal, largest first, split by section of the day.

    Arguments:
        axis: the panel.
        table: animals x sections.
        colors_section: color of each section.
        colors_animal: color of each animal, drawn as a square by its tag.
        trial: the trial.

    Example:
        >>> draw_by_animal(axis, counts["Trial24"], sections, animals, "Trial24")
    """
    order = table.sum(axis=1).sort_values(ascending=False).index
    table = table.loc[order]
    positions = np.arange(len(order))
    left = np.zeros(len(order))
    for section in SECTIONS:
        values = table[section].to_numpy()
        axis.barh(
            positions,
            values,
            left=left,
            height=BAR,
            color=colors_section[section],
            edgecolor="white",
            linewidth=0.3,
        )
        left += values
    write_totals(axis, positions, left, table.to_numpy().sum())
    finish_axis(axis, positions, list(order), left.max())
    for position, animal in zip(positions, order):
        color, hatch = colors_animal[animal]
        square = Rectangle(
            (-SQUARE * 1.3, position - BAR / 2), SQUARE, BAR,
            transform=axis.get_yaxis_transform(), facecolor=color, hatch=hatch,
            hatchcolor=HATCH_COLOR, edgecolor="none", clip_on=False,
        )  # fmt: skip
        axis.add_patch(square)
    axis.tick_params(axis="y", pad=11)
    axis.set_title(
        f"{trial}: eructations by animal, colored by section of the day", loc="left"
    )


def draw_hours(axis: plt.Axes, table: pd.DataFrame) -> None:
    """
    Draw the mean detections per hour of recording at each clock hour.

    Arguments:
        axis: the panel.
        table: from average_hours.

    Example:
        >>> draw_hours(axis, table_hour)
    """
    for trial, color in COLORS_TRIAL.items():
        rows = table[table["trial"] == trial].sort_values("hour")
        low, high = (
            rows["mean_per_h"] - rows["se_per_h"],
            rows["mean_per_h"] + rows["se_per_h"],
        )
        axis.fill_between(rows["hour"], low, high, color=color, alpha=0.25, linewidth=0)
        axis.plot(
            rows["hour"],
            rows["mean_per_h"],
            color=color,
            marker="o",
            markersize=3.2,
            markeredgecolor="white",
            markeredgewidth=0.4,
            linewidth=1.2,
            label=f"{trial} ({rows['animals'].min()} animals)",
        )
    axis.set_xlim(-0.5, 23.5)
    axis.set_ylim(bottom=0)
    axis.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    axis.set_xlabel("Hour of the day (recorder clock)")
    axis.set_ylabel("Detections per hour")
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.4)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", ncol=2)
    axis.set_title(
        f"Detections of {label_model('SetAll')} per hour of recording", loc="left"
    )


def write_totals(
    axis: plt.Axes, positions: np.ndarray, totals: np.ndarray, total: int
) -> None:
    """
    Write the count and share at the end of each bar.

    Arguments:
        axis: the panel.
        positions: bar positions.
        totals: bar lengths.
        total: eructations of the trial.

    Example:
        >>> write_totals(axis, np.arange(6), totals, 3531)
    """
    shift = totals.max() * 0.01
    for position, value in zip(positions, totals):
        axis.text(
            value + shift,
            position,
            f"{int(value):,} ({value / total:.1%})",
            va="center",
            ha="left",
            fontsize=SIZE_SMALL,
            color=INK,
        )


def finish_axis(
    axis: plt.Axes, positions: np.ndarray, names: list, longest: float
) -> None:
    """
    Name the bars, put the first on top, and leave room for the totals.

    Arguments:
        axis: the panel.
        positions: bar positions.
        names: bar names.
        longest: longest bar.

    Example:
        >>> finish_axis(axis, np.arange(6), SECTIONS, 661)
    """
    axis.set_yticks(positions, names)
    axis.set_ylim(positions.max() + 0.6, -0.6)
    axis.set_xlim(0, longest * 1.16)
    axis.set_xlabel("Eructations")
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color="#e6e6e6", linewidth=0.4)
    axis.set_axisbelow(True)
    axis.spines["left"].set_visible(False)


if __name__ == "__main__":
    main()
