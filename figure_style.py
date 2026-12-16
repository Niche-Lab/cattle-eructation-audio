"""
Shared look of the figure_X.py scripts: sizes in mm, type, colors, saving.
"""

from pathlib import Path

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH_DOUBLE = 180.0
MM_PER_INCH = 25.4
POINTS_PER_INCH = 72.0
SIZE_TEXT = 7.0
SIZE_SMALL = 6.5
SIZE_LETTER = 8.0
COLORS_SET = {"SetRef": "#D55E00", "Set24": "#009E73", "Set26": "#0072B2"}
COLORS_TRIAL = {"Trial24": COLORS_SET["Set24"], "Trial26": COLORS_SET["Set26"]}
GRAY_NULL = "#8c8c8c"
GRAY_LIGHT = "#c8c8c8"
INK = "#1a1a1a"
DPI_PNG = 600
# the display mel-spectrogram (figures 3, 5 and 8)
BANDS_MEL = 128
FREQUENCY_HIGH = 4000.0
WINDOW_MEL = 512
HOP_MEL_S = 0.005
PERCENTILES_MEL = (5.0, 99.8)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": SIZE_TEXT,
    "axes.titlesize": SIZE_TEXT,
    "axes.labelsize": SIZE_TEXT,
    "xtick.labelsize": SIZE_SMALL,
    "ytick.labelsize": SIZE_SMALL,
    "legend.fontsize": SIZE_SMALL,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "lines.linewidth": 1.0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans",
}


def apply_style() -> None:
    """
    Set the print style for every figure made after the call.

    Example:
        >>> apply_style()
    """
    matplotlib.rcParams.update(STYLE)


def label_model(model: str) -> str:
    """
    Write a detector name as Model with an italic subscript.

    Arguments:
        model: SetRef, Set24, Set26 or SetAll.

    Returns:
        Math text for matplotlib.

    Example:
        >>> label_model("Set24")
        '$\\\\mathit{Model}_{\\\\mathit{Set24}}$'
    """
    return rf"$\mathit{{Model}}_{{\mathit{{{model}}}}}$"


def size_mm(width: float, height: float) -> tuple:
    """
    Convert a size in mm to inches.

    Arguments:
        width: width (mm).
        height: height (mm).

    Returns:
        (width, height) in inches.

    Example:
        >>> size_mm(25.4, 50.8)
        (1.0, 2.0)
    """
    return width / MM_PER_INCH, height / MM_PER_INCH


def mark_panel(
    axis: plt.Axes, letter: str, shift: float = 0.0, rise: float = 0.0
) -> None:
    """
    Write a bold panel letter at the top left of an axes.

    Arguments:
        axis: the panel.
        letter: such as a.
        shift: distance left of the axes (mm).
        rise: distance above the top of the axes (pt), such as the pad of the
            panel title to put the letter on the line of the title.

    Example:
        >>> mark_panel(axis, "a", 8.0)
    """
    figure = axis.figure
    box = axis.get_position()
    width = figure.get_size_inches()[0] * MM_PER_INCH
    height = figure.get_size_inches()[1] * POINTS_PER_INCH
    figure.text(
        box.x0 - shift / width,
        box.y1 + rise / height,
        letter,
        fontsize=SIZE_LETTER,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=INK,
    )


def save_figure(figure: plt.Figure, path_stem: Path) -> list:
    """
    Write a figure as PDF and PNG.

    Arguments:
        figure: the figure.
        path_stem: path without suffix.

    Returns:
        The two paths.

    Example:
        >>> save_figure(figure, Path("out/figures/figure_6"))[0].name
        'figure_6.pdf'
    """
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_stem.with_suffix(".pdf"), path_stem.with_suffix(".png")]
    figure.savefig(paths[0])
    figure.savefig(paths[1], dpi=DPI_PNG)
    plt.close(figure)
    return paths


def compute_picture(samples: np.ndarray, rate: int) -> dict:
    """
    Compute the display mel-spectrogram of a stretch of audio.

    Arguments:
        samples: mono samples.
        rate: sample rate (Hz).

    Returns:
        levels (dB, bands x times), frequencies (band middles, Hz), times (s)
        and limits (the drawn dB range).

    Example:
        >>> compute_picture(np.zeros(8000), 8000)["levels"].shape
        (128, 201)
    """
    hop = round(HOP_MEL_S * rate)
    power = librosa.feature.melspectrogram(
        y=samples.astype(np.float32),
        sr=rate,
        n_fft=WINDOW_MEL,
        hop_length=hop,
        n_mels=BANDS_MEL,
        fmin=0.0,
        fmax=FREQUENCY_HIGH,
    )
    levels = 10 * np.log10(power + 1e-20)
    edges = librosa.mel_frequencies(BANDS_MEL + 2, fmin=0.0, fmax=FREQUENCY_HIGH)
    return {
        "levels": levels,
        "frequencies": edges[1:-1],
        "times": np.arange(levels.shape[1]) * hop / rate,
        "limits": np.percentile(levels, PERCENTILES_MEL),
    }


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
