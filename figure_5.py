"""
Figure 5: the three acoustic features on one eructation, in one band F.

Before running:
    The release (Hub or --local-dir). figures.feature_example names one
    eructation by the id of its release row, a hyphen and its 2-digit number
    in that row in order of onset: Set24-001222-01 is the first eructation of
    the row Set24-001222 of Set24.parquet.

Goal:
    Show level above the quiet level, energy share and periodic frames of
    figures.feature_example in figures.feature_band.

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

from dataloader import Release, load_config
from evaluate import FeatureMeter, select_band
from figure_style import (
    FREQUENCY_HIGH,
    GRAY_LIGHT,
    GRAY_NULL,
    INK,
    SIZE_SMALL,
    WIDTH_DOUBLE,
    apply_style,
    compute_picture,
    mark_panel,
    save_figure,
    size_mm,
)

HEIGHT = 82.0
FREQUENCY_LOW = 20.0
ACCENT = "#D55E00"
TICKS = {20.0: "20", 40.0: "40", 80.0: "80", 160.0: "160", 320.0: "320"}
TICKS |= {640.0: "640", 1280.0: "1.3k", 2560.0: "2.6k", 4000.0: "4k"}
MARGIN = 0.25
SHADE = 0.68
STEP_WINDOW = 5.0
LABEL_TIME = "Time from the start of the label (s)"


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
        "--example", "-e", type=str,
        default=None,
        help="eructation as <row id>-<number> (default figures.feature_example)",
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
    Measure the example in band F, draw the three panels, and save.

    Example:
        $ python figure_5.py
        wrote out/figures/figure_5.pdf
    """
    args = parse_args()
    overrides = {"data.local_dir": args.local_dir, "paths.out": args.out}
    overrides["figures.feature_example"] = args.example
    config = load_config(args.config, overrides)
    example = measure_example(Release(config), config)
    apply_style()
    figure = draw_figure(example, config["figures"]["feature_band"])
    paths = save_figure(figure, Path(config["paths"]["out"]) / "figures" / "figure_5")
    print(f"wrote {paths[0]}")
    print({name: round(value, 3) for name, value in example["values"].items()})


def measure_example(release: Release, config: dict) -> dict:
    """
    Measure what the three panels draw for one eructation.

    Arguments:
        release: the release.
        config: the settings.

    Returns:
        duration, window_s, start_window, picture, picture_window, times_frame,
        is_inside, peaks, peak_min, times_window, levels_window, spectrum,
        bins, is_range and values (level, share, periodic).

    Example:
        >>> sorted(measure_example(release, config)["values"])
        ['level', 'periodic', 'share']
    """
    band = config["figures"]["feature_band"]
    event = release.events.set_index("id").loc[config["figures"]["feature_example"]]
    meter = FeatureMeter(config)
    samples = release.audio(event["window"]).astype(np.float64)
    spectra_window = meter.measure_spectra(samples)
    clip, start_clip = meter.read_clip(samples, event["start_s"], event["end_s"])
    start = event["start_s"] - start_clip
    duration = event["end_s"] - event["start_s"]
    picture = compute_picture(clip, meter.rate)
    picture["times"] = picture["times"] - start
    picture_window = compute_picture(samples, meter.rate)
    picture_window["times"] = picture_window["times"] - event["start_s"]
    _, middles = meter.cut_frames(clip, meter.frame, meter.hop)
    is_inside = (middles >= start) & (middles <= start + duration)
    peaks = meter.measure_peaks(clip, np.ones(len(middles), dtype=bool), band)
    bins_frame = np.fft.rfftfreq(meter.frame, 1 / meter.rate)
    is_level = select_band(bins_frame, band)
    quiet = np.percentile(
        spectra_window[:, is_level].sum(axis=1), meter.features["quiet_percentile"]
    )
    levels = 10 * np.log10(
        (meter.measure_spectra(clip)[:, is_level].sum(axis=1) + 1e-12) / (quiet + 1e-12)
    )
    levels_window = 10 * np.log10(
        (spectra_window[:, is_level].sum(axis=1) + 1e-12) / (quiet + 1e-12)
    )
    _, middles_window = meter.cut_frames(samples, meter.frame, meter.hop)
    frames, middles_short = meter.cut_frames(clip, meter.window, meter.step)
    is_short = (middles_short >= start) & (middles_short <= start + duration)
    spectrum = (
        np.abs(np.fft.rfft(frames[is_short] * np.hanning(meter.window), axis=1)) ** 2
    )
    spectrum = spectrum.mean(axis=0)
    bins = np.fft.rfftfreq(meter.window, 1 / meter.rate)
    is_range = select_band(bins, band)
    energy_all = spectrum[select_band(bins, meter.features["band_all"])].sum() + 1e-12
    peak_min = meter.features["peak_min"]
    return {
        "duration": duration,
        "window_s": len(samples) / meter.rate,
        "start_window": event["start_s"],
        "picture": picture,
        "picture_window": picture_window,
        "times_frame": middles - start,
        "is_inside": is_inside,
        "peaks": peaks,
        "peak_min": peak_min,
        "times_window": middles_window - event["start_s"],
        "levels_window": levels_window,
        "spectrum": spectrum,
        "bins": bins,
        "is_range": is_range,
        "values": {
            "periodic": float((peaks[is_inside] >= peak_min).mean()),
            "share": float(spectrum[is_range].sum() / energy_all),
            "level": float(levels[is_inside].mean()),
        },
    }


def draw_figure(example: dict, band: list) -> plt.Figure:
    """
    Draw the three panels.

    Arguments:
        example: from measure_example.
        band: F (Hz).

    Returns:
        The figure.

    Example:
        >>> len(draw_figure(example, [320.0, 640.0]).axes)
        7
    """
    figure = plt.figure(figsize=size_mm(WIDTH_DOUBLE, HEIGHT))
    outer = figure.add_gridspec(
        1,
        3,
        width_ratios=[1.4, 1.12, 1.12],
        left=0.065,
        right=0.99,
        top=0.9,
        bottom=0.13,
        wspace=0.3,
    )
    heights = {"height_ratios": [2.2, 1.0], "hspace": 0.12}
    grid_a = outer[0].subgridspec(2, 1, **heights)
    grid_b = outer[1].subgridspec(2, 2, width_ratios=[3.0, 1.0], wspace=0.06, **heights)
    grid_c = outer[2].subgridspec(2, 2, width_ratios=[3.0, 1.0], wspace=0.06, **heights)
    duration = example["duration"]
    window = (-example["start_window"], example["window_s"] - example["start_window"])
    axis_a = figure.add_subplot(grid_a[0])
    draw_picture(axis_a, example["picture_window"], window, duration, band)
    for low, high in ((FREQUENCY_LOW, band[0]), (band[1], FREQUENCY_HIGH)):
        axis_a.axhspan(low, high, color="black", alpha=SHADE, linewidth=0)
    axis_a.set_ylabel("Frequency (Hz)")
    draw_levels(figure.add_subplot(grid_a[1], sharex=axis_a), example, window)
    zoom = (-MARGIN, duration + MARGIN)
    axis_b = figure.add_subplot(grid_b[0, 0])
    draw_picture(axis_b, example["picture"], zoom, duration, band)
    shade_times(axis_b, duration, zoom)
    axis_b.set_xlabel("Time (s)")
    draw_profile(figure.add_subplot(grid_b[0, 1], sharey=axis_b), example)
    draw_share(figure.add_subplot(grid_b[1, :]), example, band)
    axis_c = figure.add_subplot(grid_c[0, 0])
    draw_picture(axis_c, example["picture"], zoom, duration, band)
    shade_times(axis_c, duration, zoom)
    draw_peaks(figure.add_subplot(grid_c[1, 0], sharex=axis_c), example)
    titles = {
        "a": (axis_a, "Level of F above the quiet level"),
        "b": (axis_b, "Share of the energy in F"),
        "c": (axis_c, "Periodic frames in F"),
    }
    for letter, (axis, title) in titles.items():
        axis.set_title(title, loc="left", fontweight="bold", pad=4)
        mark_panel(axis, letter, 11.0 if letter == "a" else 8.0)
    return figure


def draw_picture(
    axis: plt.Axes, picture: dict, window: tuple, duration: float, band: list
) -> None:
    """
    Draw a mel-spectrogram on a log frequency axis with F and the eructation.

    Arguments:
        axis: the panel.
        picture: from compute_picture, times from the eructation start.
        window: shown time range (s).
        duration: eructation length (s).
        band: F (Hz).

    Example:
        >>> draw_picture(axis, picture, (-0.25, 2.0), 1.75, [320.0, 640.0])
    """
    times, frequencies = picture["times"], picture["frequencies"]
    step = times[1] - times[0]
    edges_time = np.append(times - step / 2, times[-1] + step / 2)
    middles = (frequencies[1:] + frequencies[:-1]) / 2
    first = max(frequencies[0] - (middles[0] - frequencies[0]), 1.0)
    edges_frequency = np.concatenate([[first], middles, [FREQUENCY_HIGH]])
    low, high = picture["limits"]
    axis.pcolormesh(
        edges_time,
        edges_frequency,
        picture["levels"],
        cmap="magma",
        vmin=low,
        vmax=high,
        shading="flat",
        rasterized=True,
    )
    axis.set_yscale("log")
    axis.set_xlim(*window)
    axis.set_ylim(FREQUENCY_LOW, FREQUENCY_HIGH)
    axis.set_yticks(list(TICKS), list(TICKS.values()))
    axis.minorticks_off()
    for hertz in band:
        axis.axhline(hertz, color="white", linewidth=0.8, linestyle=(0, (3, 2)))
    axis.text(
        window[1] - (window[1] - window[0]) * 0.02,
        np.sqrt(band[0] * band[1]),
        "F",
        color="white",
        fontweight="bold",
        ha="right",
        va="center",
    )
    for edge in (0.0, duration):
        axis.axvline(edge, color="white", linewidth=0.7)


def shade_times(axis: plt.Axes, duration: float, window: tuple) -> None:
    """
    Shade the time outside the eructation.

    Arguments:
        axis: a zoom panel.
        duration: eructation length (s).
        window: shown time range (s).

    Example:
        >>> shade_times(axis, 1.75, (-0.25, 2.0))
    """
    for first, last in ((window[0], 0.0), (duration, window[1])):
        axis.axvspan(first, last, color="black", alpha=SHADE, linewidth=0)


def draw_levels(axis: plt.Axes, example: dict, window: tuple) -> None:
    """
    Draw the level of F in each window frame, the eructation frames and their mean.

    Arguments:
        axis: the panel under the picture of a.
        example: from measure_example.
        window: shown time range (s).

    Example:
        >>> draw_levels(axis, example, window)
    """
    times, levels = example["times_window"], example["levels_window"]
    axis.plot(times, levels, color=GRAY_NULL, linewidth=0.6)
    inside = (times >= 0.0) & (times <= example["duration"])
    axis.scatter(times[inside], levels[inside], s=5, color=ACCENT, linewidth=0)
    mean = example["values"]["level"]
    axis.plot([0.0, example["duration"]], [mean, mean], color=INK, linewidth=1.6)
    axis.text(
        example["duration"] + 0.4,
        mean,
        f"mean {mean:.1f} dB",
        va="center",
        fontsize=SIZE_SMALL,
        color=INK,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        zorder=4,
    )
    axis.axhline(0.0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
    axis.set_xlim(*window)
    axis.set_ylabel("dB above the quiet\nlevel (dashed)")
    first = np.ceil(window[0] / STEP_WINDOW) * STEP_WINDOW
    axis.set_xticks(np.arange(first, window[1], STEP_WINDOW))
    axis.set_xlabel(LABEL_TIME)


def draw_profile(axis: plt.Axes, example: dict) -> None:
    """
    Draw the mean power per frequency over the eructation, beside panel b.

    Arguments:
        axis: the panel beside the picture of b.
        example: from measure_example.

    Example:
        >>> draw_profile(axis, example)
    """
    is_shown = example["bins"] >= FREQUENCY_LOW
    bins = np.minimum(example["bins"][is_shown], FREQUENCY_HIGH)
    power = example["spectrum"][is_shown] / example["spectrum"][is_shown].max()
    axis.fill_betweenx(bins, 0.0, power, color=GRAY_LIGHT, linewidth=0)
    inside = example["is_range"][is_shown]
    axis.fill_betweenx(bins, 0.0, np.where(inside, power, 0.0), color=ACCENT, lw=0)
    axis.set_xlim(0.0, 1.05)
    axis.set_xticks([])
    axis.set_xlabel("Mean\npower")
    plt.setp(axis.get_yticklabels(), visible=False)


def draw_share(axis: plt.Axes, example: dict, band: list) -> None:
    """
    Draw the power over frequency as a distribution with F filled and its share.

    Arguments:
        axis: the panel under b.
        example: from measure_example.
        band: F (Hz).

    Example:
        >>> draw_share(axis, example, [320.0, 640.0])
    """
    is_shown = example["bins"] >= FREQUENCY_LOW
    bins = np.minimum(example["bins"][is_shown], FREQUENCY_HIGH)
    power = example["spectrum"][is_shown] / example["spectrum"][is_shown].max()
    inside = example["is_range"][is_shown]
    axis.patch.set_visible(False)
    axis.fill_between(bins, 0.0, power, color=GRAY_LIGHT, linewidth=0)
    axis.fill_between(bins, 0.0, np.where(inside, power, 0.0), color=ACCENT, lw=0)
    axis.text(
        band[0] * 0.92,
        0.55 * power[inside].max(),
        f"F: {example['values']['share']:.0%}",
        ha="right",
        va="center",
        color=ACCENT,
        fontweight="bold",
    )
    axis.set_xscale("log")
    axis.set_xlim(FREQUENCY_LOW, FREQUENCY_HIGH)
    ticks = {hertz: word for hertz, word in TICKS.items() if hertz != 2560.0}
    axis.set_xticks(list(ticks), list(ticks.values()))
    axis.minorticks_off()
    axis.set_ylim(0.0, 1.7)
    axis.set_yticks([])
    axis.spines["left"].set_visible(False)
    axis.set_xlabel("Frequency (Hz), F with its share of the energy")


def draw_peaks(axis: plt.Axes, example: dict) -> None:
    """
    Draw the autocorrelation peak of each frame under panel c.

    Arguments:
        axis: the panel under the picture of c.
        example: from measure_example.

    Example:
        >>> draw_peaks(axis, example)
    """
    times, peaks = example["times_frame"], np.clip(example["peaks"], 0.0, 1.0)
    inside, limit = example["is_inside"], example["peak_min"]
    axis.scatter(times[~inside], peaks[~inside], s=5, color=GRAY_LIGHT, linewidth=0)
    is_on = inside & (peaks >= limit)
    axis.scatter(times[is_on], peaks[is_on], s=10, color=ACCENT, linewidth=0)
    is_off = inside & (peaks < limit)
    axis.scatter(
        times[is_off], peaks[is_off], s=10, facecolor="white", edgecolor=INK, lw=0.6
    )
    axis.axhline(limit, color=GRAY_NULL, linewidth=0.7, linestyle=(0, (3, 2)))
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks([0.0, limit, 1.0], ["0", f"{limit:g}", "1"])
    axis.set_ylabel("Autocorrelation\npeak")
    axis.set_xlabel("Time (s)")
    share = example["values"]["periodic"]
    axis.text(
        0.99,
        0.03,
        f"{share:.0%} periodic",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        fontsize=SIZE_SMALL,
        color=ACCENT,
        fontweight="bold",
    )


if __name__ == "__main__":
    main()
