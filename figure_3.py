"""
Figure 3: mel-spectrograms of the three types of eructation, each in 3 s of its window.

Before running:
    The release (Hub or --local-dir). figures.type_examples of config.yaml
    names each eructation by its animal and the clock time of its onset
    (time_realworld) and gives its segments (s from the onset). The release
    row of the first example, the window that holds the eructation:
                    id animal          time_realworld         type  \
    1533  Set24-001222  c3218 2024-05-11 04:18:21.260  window_burp
                     event
    1533  [[12.98, 14.78]]
    time_realworld of a row is the clock time at the start of the window, and
    event is in s from that start: this eructation starts 12.98 s later, at
    04:18:34.24. The sound of each panel is cut from the reviewed window that
    holds the eructation.

Goal:
    One row of three panels on the same time and frequency scales: both
    segments, the first segment alone, the second segment alone. In an
    example with low_hertz, a white arrow left of the onset points at the
    energy below that frequency.

Outcome:
    <out>/figures/figure_3.pdf and .png, and one printed line per panel with
    the animal, the clock time of the onset, the window, and how much of the
    3 s the window holds.

Example:
    $ python figure_3.py \
        --config config.yaml
    a Trial24 c3218 Heifer 2024-05-11 04:18:34, window Set24-001222: 3.00 of 3.00 s
    b Trial26 269N Steer 2026-07-05 18:47:31, window Set26-001206: 3.00 of 3.00 s
    c Trial24 c3217 Heifer 2024-05-13 07:07:35, window Set24-001109: 3.00 of 3.00 s
    wrote out/figures/figure_3.pdf
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataloader import Release, load_config
from figure_style import (
    BANDS_MEL,
    SIZE_SMALL,
    SIZE_TEXT,
    WIDTH_DOUBLE,
    apply_style,
    compute_picture,
    mark_panel,
    place_height,
    save_figure,
    size_mm,
)

HEIGHT = 62.0
LETTERS = "abc"
TICKS = {300.0: "300", 1000.0: "1k", 2000.0: "2k", 4000.0: "4k"}
# an example is the labeled eructation of its animal whose onset is this near
# to its clock time (s)
TOLERANCE_S = 0.05
# the height of the bar above a segment (Hz)
BAR_HERTZ = 2300.0
# the lines at the two ends of an eructation stop this far below the bar, so
# they do not cross the names of the segments (mel bands)
GAP_BANDS = 6.0
# the gap between a panel and its title (pt); the panel letter stands on the
# line of the title
PAD_TITLE = 3.0
# the arrow at the low-frequency energy of an example with low_hertz: its
# length and the gap between its tip and the onset line (s)
ARROW_S = 0.26
ARROW_GAP_S = 0.04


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
        "--out", "-o", type=Path,
        default=None,
        help="output folder (default paths.out)",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Find the three eructations in the release, draw one panel each, and save.

    Example:
        $ python figure_3.py \
            --config config.yaml
        a Trial24 c3218 Heifer 2024-05-11 04:18:34, window Set24-001222: 3.00 of 3.00 s
        wrote out/figures/figure_3.pdf
    """
    args = parse_args()
    config = load_config(
        args.config, {"data.local_dir": args.local_dir, "paths.out": args.out}
    )
    release = Release(config)
    span_s = config["figures"]["type_span_s"]
    table = find_examples(release, config["figures"]["type_examples"], span_s)
    for letter, burp in zip(LETTERS, table.itertuples()):
        print(describe_example(letter, burp, span_s))
    apply_style()
    figure = draw_figure(table, release, config["data"]["rate"], span_s)
    paths = save_figure(figure, Path(config["paths"]["out"]) / "figures" / "figure_3")
    print(f"wrote {paths[0]}")


def find_examples(release: Release, examples: list, span_s: float) -> pd.DataFrame:
    """
    Find each example among the labeled eructations and place its panel in its window.

    Arguments:
        release: the release (events and windows).
        examples: figures.type_examples: type, animal, time_realworld (clock
            time of the onset), segments and, where given, low_hertz.
        span_s: length of a panel (s), centered on the eructation.

    Returns:
        One row per example, in the order of the panels: type, segments,
        low_hertz (empty in an example without it), trial, animal, sex, time_realworld (the onset), window, start_s and
        end_s (the eructation, s in the window), origin_s (where the panel
        starts, s in the window) and begin_s and stop_s (the part of the
        panel that the window holds). An example that is not in the release
        stops the script.

    Example:
        >>> table = find_examples(release, config["figures"]["type_examples"], 3.0)
        >>> table[["animal", "window", "start_s", "origin_s", "begin_s"]].head(3)
          animal        window  start_s  origin_s  begin_s
        0  c3218  Set24-001222    12.98    12.380   12.380
        1   269N  Set26-001206    10.63     9.415    9.415
        2  c3217  Set24-001109    12.77    11.675   11.675
    """
    events = release.events
    lengths = release.windows.set_index("id")["duration_s"]
    names = ["trial", "animal", "sex", "time_realworld", "window", "start_s", "end_s"]
    rows = []
    for example in examples:
        onset = pd.Timestamp(example["time_realworld"])
        apart_s = (events["time_realworld"] - onset).dt.total_seconds().abs()
        is_near = apart_s <= TOLERANCE_S
        found = events[(events["animal"] == example["animal"]) & is_near]
        if found.empty:
            place = f"{example['time_realworld']} of animal {example['animal']}"
            raise SystemExit(f"no labeled eructation at {place} in the release")
        burp = found.iloc[0]
        origin_s = (burp["start_s"] + burp["end_s"]) / 2 - span_s / 2
        row = {"type": example["type"], "segments": example["segments"]}
        row["low_hertz"] = example.get("low_hertz")
        row |= {name: burp[name] for name in names}
        row |= {
            "origin_s": origin_s,
            "begin_s": max(origin_s, 0.0),
            "stop_s": min(origin_s + span_s, lengths[burp["window"]]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def describe_example(letter: str, burp: tuple, span_s: float) -> str:
    """
    Write the caption facts of one panel and how much of it the window holds.

    Arguments:
        letter: the letter of the panel.
        burp: one row of find_examples.
        span_s: length of a panel (s).

    Returns:
        One line: letter, trial, animal, sex, clock time of the onset, window,
        and the seconds shown; a panel that the window cuts also names the
        seconds missing at its start and at its end.

    Example:
        >>> describe_example("a", next(table.itertuples()), 3.0)
        'a Trial24 c3218 Heifer 2024-05-11 04:18:34, window Set24-001222: 3.00 of 3.00 s'
    """
    clock = burp.time_realworld.strftime("%Y-%m-%d %H:%M:%S")
    shown_s = burp.stop_s - burp.begin_s
    line = f"{letter} {burp.trial} {burp.animal} {burp.sex} {clock}, "
    line += f"window {burp.window}: {shown_s:.2f} of {span_s:.2f} s"
    cut_start_s = burp.begin_s - burp.origin_s
    cut_end_s = burp.origin_s + span_s - burp.stop_s
    if cut_start_s > 0 or cut_end_s > 0:
        line += f" (cut: {cut_start_s:.2f} s at the start, "
        line += f"{cut_end_s:.2f} s at the end)"
    return line


def draw_figure(
    table: pd.DataFrame, release: Release, rate: int, span_s: float
) -> plt.Figure:
    """
    Draw one panel per eructation, on shared time and frequency axes.

    Arguments:
        table: from find_examples.
        release: the release (window audio).
        rate: sample rate of the release audio (Hz).
        span_s: length of a panel (s).

    Returns:
        The figure, two columns wide.

    Example:
        >>> table[["type", "window", "origin_s"]].head(3)
                           type        window  origin_s
        0         Both segments  Set24-001222    12.380
        1   First segment alone  Set26-001206     9.415
        2  Second segment alone  Set24-001109    11.675
        >>> len(draw_figure(table, release, 8000, 3.0).axes)
        3
    """
    figure, axes = plt.subplots(
        1,
        len(table),
        figsize=size_mm(WIDTH_DOUBLE, HEIGHT),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.06},
    )
    figure.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.17)
    for axis, letter, burp in zip(axes, LETTERS, table.itertuples()):
        draw_panel(axis, burp, release.audio(burp.window), rate, span_s)
        mark_panel(axis, letter, rise=PAD_TITLE)
        axis.set_title(burp.type, fontsize=SIZE_TEXT, pad=PAD_TITLE)
    axes[0].set_yticks([place_height(hertz) for hertz in TICKS], list(TICKS.values()))
    axes[0].set_ylabel("Frequency (Hz)")
    axes[0].set_xticks(range(round(span_s) + 1))
    figure.supxlabel("Time (s)", y=0.01)
    return figure


def draw_panel(
    axis: plt.Axes, burp: tuple, samples: np.ndarray, rate: int, span_s: float
) -> None:
    """
    Draw one eructation: its mel-spectrogram, its two ends, its segments and its arrow.

    Arguments:
        axis: the panel.
        burp: one row of find_examples.
        samples: the sound of the window of the eructation.
        rate: sample rate of the samples (Hz).
        span_s: length of the panel (s).

    Example:
        >>> draw_panel(axis, burp, release.audio(burp.window), 8000, 3.0)
    """
    clip = samples[round(burp.begin_s * rate) : round(burp.stop_s * rate)]
    picture = compute_picture(clip, rate)
    low, high = picture["limits"]
    edges = (burp.begin_s - burp.origin_s, burp.stop_s - burp.origin_s)
    axis.imshow(
        picture["levels"],
        origin="lower",
        aspect="auto",
        extent=(*edges, 0.0, BANDS_MEL),
        vmin=low,
        vmax=high,
        cmap="magma",
        interpolation="nearest",
        rasterized=True,
    )
    onset = burp.start_s - burp.origin_s
    height = place_height(BAR_HERTZ)
    for edge in (onset, burp.end_s - burp.origin_s):
        axis.plot([edge, edge], [0.0, height - GAP_BANDS], color="white", linewidth=0.7)
    for name, (start, end) in burp.segments.items():
        axis.plot(
            [onset + start, onset + end],
            [height, height],
            color="white",
            linewidth=1.2,
            solid_capstyle="butt",
        )
        axis.text(
            onset + (start + end) / 2,
            height + 3.0,
            name,
            ha="center",
            va="bottom",
            color="white",
            fontsize=SIZE_SMALL,
            fontweight="bold",
        )
    if pd.notna(burp.low_hertz):
        tip = onset - ARROW_GAP_S
        level = place_height(burp.low_hertz) / 2
        axis.annotate(
            "",
            xy=(tip, level),
            xytext=(tip - ARROW_S, level),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "white",
                "linewidth": 1.2,
                "mutation_scale": 8,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
    axis.set_xlim(0.0, span_s)
    axis.set_ylim(0.0, BANDS_MEL)
    axis.tick_params(length=2, pad=1.5)


if __name__ == "__main__":
    main()
