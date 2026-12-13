"""
Figure 7: example eructations and the last-layer attention of Model_SetAll on them.

Before running:
    evaluate.py --steps attention has written attention.parquet in --out.

Goal:
    Draw each chunk's mel-spectrogram, plain and masked by the attention.

Outcome:
    <out>/figures/figure_7.pdf and .png.

Example:
    $ python figure_7.py \
        --config config.yaml
    wrote out/figures/figure_7.pdf
"""

import argparse
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from dataloader import Release, load_config
from figure_style import (
    BANDS_MEL,
    FREQUENCY_HIGH,
    SIZE_LETTER,
    SIZE_SMALL,
    WIDTH_DOUBLE,
    apply_style,
    compute_picture,
    save_figure,
    size_mm,
)

HEIGHT_ROW = 31.7
TICKS = {300.0: "300", 1000.0: "1k", 2000.0: "2k", 4000.0: "4k"}
FREQUENCY_KALDI = 20.0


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
        help="folder with attention.parquet (default paths.out)",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Load the examples, draw the two columns, and save.

    Example:
        $ python figure_7.py
        wrote out/figures/figure_7.pdf
    """
    args = parse_args()
    config = load_config(
        args.config, {"data.local_dir": args.local_dir, "paths.out": args.out}
    )
    path_out = Path(config["paths"]["out"])
    table = pd.read_parquet(path_out / "attention.parquet")
    order = config["validation"]["attention_examples"]
    table = table[table["kind"] == "example"].set_index("id").loc[order].reset_index()
    apply_style()
    figure = draw_figure(table, Release(config), config)
    paths = save_figure(figure, path_out / "figures" / "figure_7")
    print(f"wrote {paths[0]}")


def draw_figure(table: pd.DataFrame, release: Release, config: dict) -> plt.Figure:
    """
    Draw one row per eructation: the plain picture and the attention mask.

    Arguments:
        table: attention rows in figure order.
        release: the release (window audio).
        config: the settings.

    Returns:
        The figure.

    Example:
        >>> len(draw_figure(table, release, config).axes)
        8
    """
    sslam = config["sslam"]
    chunk_s = config["train"]["chunk_frames"] // sslam["patch"] * sslam["step_s"]
    figure, axes = plt.subplots(
        len(table),
        2,
        figsize=size_mm(WIDTH_DOUBLE, HEIGHT_ROW * len(table) + 20),
        sharex=True,
        sharey=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.12, "wspace": 0.06},
    )
    figure.subplots_adjust(left=0.09, right=0.995, top=0.95, bottom=0.08)
    events = release.events.set_index("id")
    rate = config["data"]["rate"]
    for row, burp in table.iterrows():
        samples = release.audio(events.loc[burp["id"], "window"])
        first = round(burp["start_chunk_s"] * rate)
        clip = samples[first : first + round(chunk_s * rate)]
        picture = compute_picture(
            np.pad(clip, (0, round(chunk_s * rate) - len(clip))), rate
        )
        mask = spread_attention(burp, picture, sslam)
        draw_tile(axes[row, 0], burp, picture, None, chunk_s)
        draw_tile(axes[row, 1], burp, picture, mask, chunk_s)
        axes[row, 0].text(
            -0.13,
            0.5,
            str(row + 1),
            transform=axes[row, 0].transAxes,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=SIZE_LETTER,
        )
    for column, letter in enumerate("ab"):
        axes[0, column].text(
            0.0,
            1.06,
            letter,
            transform=axes[0, column].transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=SIZE_LETTER,
        )
    for axis in axes[:, 0]:
        axis.set_yticks([place_height(hertz) for hertz in TICKS], list(TICKS.values()))
    for axis in axes[-1]:
        axis.set_xticks(range(0, 6))
    figure.supxlabel("Time in the chunk (s)", y=0.005)
    figure.supylabel("Frequency (Hz)", x=0.012)
    return figure


def spread_attention(burp: pd.Series, picture: dict, sslam: dict) -> np.ndarray:
    """
    Interpolate the patch attention onto the picture and scale it to 1 at its peak.

    Arguments:
        burp: one attention row.
        picture: from compute_picture.
        sslam: config.yaml sslam.

    Returns:
        Weights (bands x times) from 0 to 1.

    Example:
        >>> spread_attention(burp, picture, config["sslam"]).max()
        1.0
    """
    bands = sslam["mel_bins"] // sslam["patch"]
    attention = np.asarray(burp["attention"]).reshape(-1, bands)
    times = sslam["step_s"] * (np.arange(attention.shape[0]) + 0.5)
    heights = np.array(
        [place_height(hertz) for hertz in center_patches(bands, sslam["rate"])]
    )
    interpolate = RegularGridInterpolator((times, heights), attention)
    query_time = np.clip(picture["times"], times[0], times[-1])
    query_height = np.clip(np.arange(BANDS_MEL) + 0.5, heights[0], heights[-1])
    grid_time, grid_height = np.meshgrid(query_time, query_height)
    spread = interpolate(np.stack([grid_time, grid_height], axis=-1))
    return spread / spread.max()


def center_patches(bands: int, rate: int) -> np.ndarray:
    """
    Give the middle frequency of each band of 16 Kaldi mel bins.

    Arguments:
        bands: patch bands.
        rate: model sample rate (Hz).

    Returns:
        Frequencies (Hz).

    Example:
        >>> center_patches(8, 16000).round()[:2]
        array([140., 450.])
    """
    low = 1127.0 * np.log(1.0 + FREQUENCY_KALDI / 700.0)
    high = 1127.0 * np.log(1.0 + rate / 2 / 700.0)
    middles = low + (np.arange(bands) + 0.5) / bands * (high - low)
    return 700.0 * (np.exp(middles / 1127.0) - 1.0)


def place_height(hertz: float) -> float:
    """
    Give the height of a frequency in the display picture, in mel bands.

    Arguments:
        hertz: frequency (Hz).

    Returns:
        Position from 0 to BANDS_MEL.

    Example:
        >>> place_height(4000.0)
        128.0
    """
    return float(
        librosa.hz_to_mel(hertz) / librosa.hz_to_mel(FREQUENCY_HIGH) * BANDS_MEL
    )


def draw_tile(
    axis: plt.Axes,
    burp: pd.Series,
    picture: dict,
    mask: np.ndarray | None,
    chunk_s: float,
) -> None:
    """
    Draw one picture, multiplied by the mask when given.

    Arguments:
        axis: the tile.
        burp: one attention row.
        picture: from compute_picture.
        mask: from spread_attention, or None.
        chunk_s: chunk length (s).

    Example:
        >>> draw_tile(axis, burp, picture, None, 5.12)
    """
    low, high = picture["limits"]
    colors = plt.get_cmap("magma")(plt.Normalize(low, high)(picture["levels"]))[..., :3]
    if mask is not None:
        colors = colors * mask[..., None]
        axis.text(
            0.98,
            0.94,
            f"{burp['share_inside']:.0%}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=SIZE_SMALL,
            fontweight="bold",
        )
    axis.imshow(
        colors,
        origin="lower",
        aspect="auto",
        extent=(0.0, chunk_s, 0.0, BANDS_MEL),
        interpolation="nearest",
        rasterized=True,
    )
    for edge in (burp["start_s"], burp["end_s"]):
        axis.axvline(edge, color="white", linewidth=0.7)
    axis.set_xlim(0.0, chunk_s)
    axis.set_ylim(0.0, BANDS_MEL)
    axis.tick_params(length=2, pad=1.5)


if __name__ == "__main__":
    main()
