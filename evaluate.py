"""
Score the detectors and run the technical validation.

Before running:
    train.py has written runs/<model>/p<permutation>/f<fold>/ with frames.parquet
    and checkpoints/best.pt; dataloader.py --prepare has cached the windows.

Goal:
    Write the tables that the figures read.

Outcome:
    In --out: metrics.parquet, detections.parquet, found.parquet,
    permutation.parquet, window_null.parquet, band_tests.parquet,
    embedding.parquet, silhouette.parquet and attention.parquet.

Example:
    $ python evaluate.py \
        --config config.yaml \
        --runs runs \
        --out out
    scores: 72 rows
"""

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import scipy.stats
from sklearn.metrics import roc_auc_score

from dataloader import Release, build_tables, group_events, label_steps, load_config

STEPS = ["scores", "features", "embedding", "attention"]
QUANTITIES = ["level", "share", "periodic"]
KINDS_SPAN = {"burp": "eructation", "beside": "background", "empty": "background"}
BATCH_SHUFFLE = 100
FLOOR = 1e-12


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--config", "-c", type=Path,
        default=Path("config.yaml"),
        help="settings file",
    )
    p.add_argument(
        "--runs", "-r", type=Path,
        default=None,
        help="folder of the training runs (default paths.runs)",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=None,
        help="folder that receives the tables (default paths.out)",
    )
    p.add_argument(
        "--steps", "-s", type=str,
        default=",".join(STEPS),
        help=f"comma-separated steps among {', '.join(STEPS)}",
    )
    p.add_argument(
        "--local-dir", "-l", type=Path,
        default=None,
        help="release folder with data/<file>.parquet, instead of the Hub",
    )
    p.add_argument(
        "--cache", "-k", type=Path,
        default=None,
        help="folder of the 16 kHz windows (default data.cache)",
    )
    p.add_argument(
        "--device", "-d", type=str,
        default="cuda",
        help="device of the detectors (embedding, attention)",
    )
    p.add_argument(
        "--workers", "-w", type=int,
        default=8,
        help="processes that measure the features",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Run the chosen steps and write their tables.

    Example:
        $ python evaluate.py \
            --steps features
        window null: 4892 eructations, 54 tests
    """
    args = parse_args()
    overrides = {"data.local_dir": args.local_dir, "data.cache": args.cache}
    overrides |= {"paths.runs": args.runs, "paths.out": args.out}
    config = load_config(args.config, overrides)
    path_runs, path_out = Path(config["paths"]["runs"]), Path(config["paths"]["out"])
    path_out.mkdir(parents=True, exist_ok=True)
    release = Release(config)
    steps = args.steps.split(",")
    tables = {}
    if "scores" in steps:
        tables |= score_runs(path_runs, release, config)
    if "features" in steps:
        tables |= run_window_null(release, config, args.workers)
    if "embedding" in steps:
        tables |= embed_eructations(path_runs, release, config, args.device)
    if "attention" in steps:
        tables["attention"] = measure_examples(
            path_runs, path_out, release, config, args.device
        )
    for name, table in tables.items():
        table.to_parquet(path_out / f"{name}.parquet", index=False)
        print(f"{name}: {len(table)} rows")


def score_runs(path_runs: Path, release: Release, config: dict) -> dict:
    """
    Score every finished fold of every detector and permutation on each label set.

    Arguments:
        path_runs: folder of the runs.
        release: the release.
        config: the settings.

    Returns:
        {"metrics", "detections", "found"} for permutation 0 and "permutation"
        with the scores, highest probability and frame AUROC of every run.

    Example:
        >>> sorted(score_runs(Path("runs"), release, config))
        ['detections', 'found', 'metrics', 'permutation']
    """
    parts = {"metrics": [], "detections": [], "found": [], "permutation": []}
    tables_by_model = {}
    for path_frames in sorted(path_runs.glob("*/p*/f*/frames.parquet")):
        model = path_frames.parents[2].name
        permutation = int(path_frames.parents[1].name[1:])
        fold = int(path_frames.parent.name[1:])
        if model not in tables_by_model:
            tables_by_model[model] = build_tables(release, model, config)
        tables = tables_by_model[model]
        table_frame = pd.read_parquet(path_frames).merge(
            tables["windows"][["uri", "trial", "kind_source", "duration_s"]],
            on="uri",
        )
        highest = max(float(np.max(row)) for row in table_frame["probabilities"])
        for label_set, trial in config["data"]["label_sets"].items():
            keys = {"model": model, "permutation": permutation, "fold": fold}
            keys["label_set"] = label_set
            scored = score_set(
                table_frame, tables["events_all"], label_set, trial, config, keys
            )
            area = measure_auroc(table_frame, tables["events_all"], label_set, trial)
            extras = {"probability_highest": highest, "auroc_frame": area}
            parts["permutation"].append(scored[0].assign(**extras))
            if permutation == 0:
                for name, table in zip(["metrics", "detections", "found"], scored):
                    parts[name].append(table.assign(**keys))
    return {
        name: pd.concat(tables, ignore_index=True)
        for name, tables in parts.items()
        if tables
    }


def score_set(
    table_frame: pd.DataFrame,
    events_all: pd.DataFrame,
    label_set: str,
    trial: str,
    config: dict,
    keys: dict,
) -> tuple:
    """
    Score one fold against one label set.

    Arguments:
        table_frame: predicted windows: uri, trial, kind_source, duration_s,
            middle_first_s, step_s, probabilities.
        events_all: every eructation with uri, start_s, end_s, label_set.
        label_set: the label set scored.
        trial: its trial.
        config: the settings (detect).
        keys: values that name the run.

    Returns:
        (metrics, detections, found). Windows with eructation hold one of the
        set; windows without come from its trial; detections lying mostly in
        an eructation of another set are left out.

    Example:
        >>> score_set(table_frame, events_all, "Set26", "Trial26", config, keys)[0]["trial"].tolist()
        ['Trial26']
    """
    is_set = events_all["label_set"] == label_set
    events = events_all[is_set]
    is_with = table_frame["uri"].isin(events["uri"])
    is_without = (table_frame["kind_source"] == "without") & (
        table_frame["trial"] == trial
    )
    table_set = pd.concat(
        [
            table_frame[is_with].assign(kind="with"),
            table_frame[is_without].assign(kind="without"),
        ]
    )
    detections, found = match_windows(
        table_set, group_events(events), group_events(events_all[~is_set]), config
    )
    metrics = measure_run(table_set, detections, found, keys)
    return metrics[metrics["trial"] == trial], detections, found


def match_windows(
    table_frame: pd.DataFrame, events_by_uri: dict, others_by_uri: dict, config: dict
) -> tuple:
    """
    Detect the events of every window and match them with the labels.

    Arguments:
        table_frame: windows with kind and the frame columns.
        events_by_uri: labeled events per window.
        others_by_uri: spans whose detections are left out.
        config: the settings (detect).

    Returns:
        (detections: uri, trial, kind, start_s, end_s, score, iou, is_true;
        found: uri, trial, start_s, end_s, is_found).

    Example:
        >>> match_windows(table_frame, events_by_uri, {}, config)[1].columns.tolist()
        ['uri', 'trial', 'start_s', 'end_s', 'is_found']
    """
    detections, found = [], []
    empty = np.zeros((0, 2))
    for window in table_frame.itertuples():
        spans, scores = detect_events(
            np.asarray(window.probabilities),
            window.middle_first_s,
            window.step_s,
            window.duration_s,
            config["detect"],
        )
        others = others_by_uri.get(window.uri, empty)
        events = events_by_uri.get(window.uri, empty)
        if len(spans) and len(others):
            inside = measure_overlap(spans, others).sum(axis=1)
            is_kept = inside <= (spans[:, 1] - spans[:, 0]) / 2
            spans, scores = spans[is_kept], scores[is_kept]
        ious, is_found = match_events(spans, events, config["detect"]["iou_min"])
        for span, score, iou in zip(spans, scores, ious):
            row = (window.uri, window.trial, window.kind, *span, score, iou, iou > 0)
            detections.append(row)
        for event, is_one in zip(events, is_found):
            found.append((window.uri, window.trial, *event, is_one))
    columns = ["uri", "trial", "kind", "start_s", "end_s", "score", "iou", "is_true"]
    return (
        pd.DataFrame(detections, columns=columns),
        pd.DataFrame(found, columns=["uri", "trial", "start_s", "end_s", "is_found"]),
    )


def detect_events(
    probabilities: np.ndarray,
    middle_first_s: float,
    step_s: float,
    duration_s: float,
    detect: dict,
) -> tuple:
    """
    Turn step probabilities into detections with two thresholds.

    Arguments:
        probabilities: probability of each step.
        middle_first_s: middle of the first step (s).
        step_s: step length (s).
        duration_s: length of the window (s).
        detect: config.yaml detect (onset, offset, min_length_s).

    Returns:
        (spans (n, 2) in s, highest probability of each span).

    Example:
        >>> detect_events(np.array([0.1, 0.6, 0.45, 0.3, 0.1]), 0.08, 0.16, 0.8, detect)
        (array([[0.16, 0.48]]), array([0.6]))
    """
    spans, scores = [], []
    first = -1
    for place, probability in enumerate(np.append(probabilities, 0.0)):
        if first < 0 and probability > detect["onset"]:
            first = place
        elif first >= 0 and probability < detect["offset"]:
            start_s = max(middle_first_s + (first - 0.5) * step_s, 0.0)
            end_s = min(middle_first_s + (place - 0.5) * step_s, duration_s)
            spans.append((start_s, end_s))
            scores.append(probabilities[first:place].max())
            first = -1
    spans = np.array(spans).reshape(-1, 2)
    is_long = spans[:, 1] - spans[:, 0] >= detect["min_length_s"]
    return spans[is_long], np.array(scores)[is_long]


def measure_overlap(spans: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    Measure how long each span overlaps each other span.

    Arguments:
        spans: (n, 2) in s.
        others: (m, 2) in s.

    Returns:
        (n, m) overlaps in s.

    Example:
        >>> measure_overlap(np.array([[0.0, 2.0]]), np.array([[1.0, 3.0], [5.0, 6.0]]))
        array([[1., 0.]])
    """
    ends = np.minimum(spans[:, None, 1], others[None, :, 1])
    starts = np.maximum(spans[:, None, 0], others[None, :, 0])
    return np.clip(ends - starts, 0.0, None)


def match_events(spans: np.ndarray, events: np.ndarray, iou_min: float) -> tuple:
    """
    Match detections and events one to one, from the highest IoU down.

    Arguments:
        spans: detections (n, 2).
        events: labeled events (m, 2).
        iou_min: lowest IoU of a match.

    Returns:
        (IoU of each detection with its match, 0 if none; is_found per event).

    Example:
        >>> match_events(np.array([[1.0, 2.0], [5.0, 6.0]]), np.array([[1.2, 2.2]]), 0.3)
        (array([0.66666667, 0.        ]), array([ True]))
    """
    ious = np.zeros(len(spans))
    is_found = np.zeros(len(events), dtype=bool)
    if not len(spans) or not len(events):
        return ious, is_found
    overlap = measure_overlap(spans, events)
    lengths = (spans[:, 1] - spans[:, 0])[:, None] + (events[:, 1] - events[:, 0])[None]
    table_iou = overlap / (lengths - overlap)
    while table_iou.max() >= iou_min:
        place_span, place_event = np.unravel_index(table_iou.argmax(), table_iou.shape)
        ious[place_span] = table_iou[place_span, place_event]
        is_found[place_event] = True
        table_iou[place_span, :] = 0.0
        table_iou[:, place_event] = 0.0
    return ious, is_found


def measure_run(
    table_frame: pd.DataFrame,
    detections: pd.DataFrame,
    found: pd.DataFrame,
    keys: dict,
) -> pd.DataFrame:
    """
    Compute precision, recall, F1 and the false positive rate per trial.

    Arguments:
        table_frame: scored windows with trial, kind, duration_s.
        detections: from match_windows.
        found: from match_windows.
        keys: values that name the run.

    Returns:
        One row per trial and pooled; rate_false_positive is the share of the
        time of windows without eructation inside detections.

    Example:
        >>> measure_run(table_frame, detections, found, keys)["trial"].tolist()
        ['Trial26', 'pooled']
    """
    rows = []
    for trial in [*sorted(table_frame["trial"].unique()), "pooled"]:
        windows, spans, events = table_frame, detections, found
        if trial != "pooled":
            windows = windows[windows["trial"] == trial]
            spans = spans[spans["trial"] == trial]
            events = events[events["trial"] == trial]
        spans_with = spans[spans["kind"] == "with"]
        spans_without = spans[spans["kind"] == "without"]
        windows_without = windows[windows["kind"] == "without"]
        positives = int(spans_with["is_true"].sum())
        precision = positives / max(len(spans_with), 1)
        recall = positives / max(len(events), 1)
        seconds_without = float(windows_without["duration_s"].sum())
        lengths = spans_without["end_s"] - spans_without["start_s"]
        rows.append(
            {
                **keys,
                "trial": trial,
                "events": len(events),
                "detections": len(spans_with),
                "true_positives": positives,
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / max(precision + recall, 1e-9),
                "seconds_without": seconds_without,
                "seconds_false": float(lengths.sum()),
                "rate_false_positive": float(lengths.sum())
                / max(seconds_without, 1e-9),
            }
        )
    return pd.DataFrame(rows)


def measure_auroc(
    table_frame: pd.DataFrame, events_all: pd.DataFrame, label_set: str, trial: str
) -> float:
    """
    Measure the frame-level AUROC of one fold on one label set.

    Arguments:
        table_frame: predicted windows.
        events_all: every eructation.
        label_set: the label set.
        trial: its trial.

    Returns:
        The AUROC over the scored steps; NaN when one class only.

    Example:
        >>> 0.0 <= measure_auroc(table_frame, events_all, "Set26", "Trial26") <= 1.0
        True
    """
    is_set = events_all["label_set"] == label_set
    events = events_all[is_set]
    is_without = (table_frame["kind_source"] == "without") & (
        table_frame["trial"] == trial
    )
    is_scored = table_frame["uri"].isin(events["uri"]) | is_without
    burps, others = group_events(events), group_events(events_all[~is_set])
    labels, scores = [], []
    for window in table_frame[is_scored].itertuples():
        values = np.asarray(window.probabilities, dtype=float)
        steps = (window.middle_first_s - window.step_s / 2, window.step_s, len(values))
        is_kept = label_steps(others.get(window.uri), *steps) == 0
        labels.append(label_steps(burps.get(window.uri), *steps)[is_kept])
        scores.append(values[is_kept])
    labels, scores = np.concatenate(labels), np.concatenate(scores)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


class FeatureMeter:
    """
    The acoustic features of a span in octave bands, at the release rate.

    Make it with `FeatureMeter(config)`. `measure(samples, start_s, end_s)`
    gives share_<band>, level_<band> and periodic_<band> of the span in a
    window: energy share against band_all, mean level above the quiet level
    (the quiet_percentile of the window frames), and the share of frames whose
    autocorrelation peak reaches peak_min.
    """

    def __init__(self, config: dict) -> None:
        features, rate = config["features"], config["data"]["rate"]
        self.features = features
        self.rate = rate
        self.frame = round(features["frame_s"] * rate)
        self.hop = round(features["hop_s"] * rate)
        self.window = round(features["window_s"] * rate)
        self.step = round(features["step_s"] * rate)
        self.lag_first = int(np.ceil(rate / features["period_hz"][1]))
        self.lag_last = int(rate // features["period_hz"][0])
        self.bands = features["bands"]

    def cut_frames(self, signal: np.ndarray, length: int, hop: int) -> tuple:
        """
        Cut a signal into overlapping frames.

        Arguments:
            signal: samples.
            length: frame length (samples).
            hop: frame hop (samples).

        Returns:
            (frames (n, length), middle of each frame in s).

        Example:
            >>> meter.cut_frames(np.zeros(48000), 1280, 320)[0].shape
            (147, 1280)
        """
        frames = np.lib.stride_tricks.sliding_window_view(signal, length)[::hop]
        middles = (np.arange(len(frames)) * hop + length / 2) / self.rate
        return frames, middles

    def measure_spectra(self, signal: np.ndarray) -> np.ndarray:
        """
        Give the power spectrum of every feature frame of a signal.

        Arguments:
            signal: samples.

        Returns:
            (frames, bins) power.

        Example:
            >>> meter.measure_spectra(np.zeros(8000)).shape
            (22, 641)
        """
        frames, _ = self.cut_frames(signal, self.frame, self.hop)
        return np.abs(np.fft.rfft(frames * np.hanning(self.frame), axis=1)) ** 2

    def read_clip(self, samples: np.ndarray, start_s: float, end_s: float) -> tuple:
        """
        Cut the clip of clip_s centered on a span, kept inside the window.

        Arguments:
            samples: the window.
            start_s: span start in the window (s).
            end_s: span end (s).

        Returns:
            (clip, start of the clip in the window in s).

        Example:
            >>> meter.read_clip(np.zeros(160000), 3.0, 5.0)[1]
            1.0
        """
        length = max(self.features["clip_s"], end_s - start_s)
        count = min(round(length * self.rate), len(samples))
        first = round(((start_s + end_s) / 2 - length / 2) * self.rate)
        first = max(0, min(first, len(samples) - count))
        return samples[first : first + count].astype(np.float64), first / self.rate

    def measure(
        self,
        samples: np.ndarray,
        start_s: float,
        end_s: float,
        spectra_window: np.ndarray | None = None,
    ) -> dict:
        """
        Measure the three features of one span in every band.

        Arguments:
            samples: the window (8 kHz).
            start_s: span start in the window (s).
            end_s: span end (s).
            spectra_window: measure_spectra of the window; None computes it.

        Returns:
            {share_<band>, level_<band>, periodic_<band>}.

        Example:
            >>> len(meter.measure(samples, 3.0, 5.0))
            18
        """
        if spectra_window is None:
            spectra_window = self.measure_spectra(samples.astype(np.float64))
        clip, start_clip = self.read_clip(samples, start_s, end_s)
        start, end = start_s - start_clip, end_s - start_clip
        frames, middles = self.cut_frames(clip, self.window, self.step)
        is_window = (middles >= start) & (middles <= end)
        spectrum = np.fft.rfft(frames[is_window] * np.hanning(self.window), axis=1)
        spectrum = (np.abs(spectrum) ** 2).mean(axis=0)
        bins = np.fft.rfftfreq(self.window, 1 / self.rate)
        energy_all = spectrum[select_band(bins, self.features["band_all"])].sum()
        spectra = self.measure_spectra(clip)
        _, middles = self.cut_frames(clip, self.frame, self.hop)
        is_inside = (middles >= start) & (middles <= end)
        bins_frame = np.fft.rfftfreq(self.frame, 1 / self.rate)
        values = {}
        for name, band in self.bands.items():
            energy = spectrum[select_band(bins, band)].sum()
            values[f"share_{name}"] = float(energy / (energy_all + FLOOR))
            is_band = select_band(bins_frame, band)
            power = spectra[:, is_band].sum(axis=1)
            quiet = np.percentile(
                spectra_window[:, is_band].sum(axis=1),
                self.features["quiet_percentile"],
            )
            level = 10 * np.log10((power + FLOOR) / (quiet + FLOOR))
            values[f"level_{name}"] = float(level[is_inside].mean())
            peaks = self.measure_peaks(clip, is_inside, band)
            values[f"periodic_{name}"] = float(
                (peaks >= self.features["peak_min"]).mean()
            )
        return values

    def measure_peaks(
        self, clip: np.ndarray, is_inside: np.ndarray, band: list
    ) -> np.ndarray:
        """
        Give the autocorrelation peak of each frame after a band filter.

        Arguments:
            clip: samples.
            is_inside: the feature frames to measure.
            band: filter edges (Hz); a top edge at or above Nyquist is a high-pass.

        Returns:
            The highest normalized autocorrelation at lags of period_hz.

        Example:
            >>> meter.measure_peaks(clip, is_inside, [20.0, 160.0]).shape
            (46,)
        """
        order = self.features["filter_order"]
        if band[1] >= self.rate / 2:
            sos = scipy.signal.butter(
                order, band[0], "highpass", fs=self.rate, output="sos"
            )
        else:
            sos = scipy.signal.butter(
                order, band, "bandpass", fs=self.rate, output="sos"
            )
        frames, _ = self.cut_frames(
            scipy.signal.sosfiltfilt(sos, clip), self.frame, self.hop
        )
        frames = frames[is_inside] - frames[is_inside].mean(axis=1, keepdims=True)
        spectra = np.abs(np.fft.rfft(frames, self.features["fft_padded"], axis=1)) ** 2
        products = np.fft.irfft(spectra, axis=1)
        squares = np.cumsum(frames**2, axis=1)
        lags = np.arange(self.lag_first, self.lag_last + 1)
        energy_first = squares[:, self.frame - lags - 1]
        energy_second = squares[:, -1:] - squares[:, lags - 1]
        scale = np.sqrt(energy_first * energy_second) + FLOOR
        return (products[:, lags] / scale).max(axis=1)


def select_band(frequencies: np.ndarray, band: list) -> np.ndarray:
    """
    Mark the bins from the low edge up to, without, the high edge.

    Arguments:
        frequencies: bin frequencies (Hz).
        band: (low, high) in Hz.

    Returns:
        Boolean mask.

    Example:
        >>> select_band(np.array([0.0, 100.0, 150.0]), [20.0, 150.0])
        array([False,  True, False])
    """
    return (frequencies >= band[0]) & (frequencies < band[1])


def run_window_null(release: Release, config: dict, workers: int) -> dict:
    """
    Compare each eructation with the rest of its window, by animal.

    Arguments:
        release: the release.
        config: the settings.
        workers: processes, one window each.

    Returns:
        {"window_null": a burp row and a null row (mean over its null spans)
        per eructation; "band_tests": paired t-test per quantity, label set
        and band over the animals, with Holm correction over all tests}.

    Example:
        >>> len(run_window_null(release, config, 8)["band_tests"])
        54
    """
    events = release.events
    jobs = [
        (config, release.sounds[window], rows)
        for window, rows in events.groupby("window", sort=False)
    ]
    with Pool(workers) as pool:
        parts = pool.starmap(measure_window, jobs, chunksize=4)
    table = pd.concat(parts, ignore_index=True)
    tests = test_bands(table, list(config["features"]["bands"]))
    print(f"window null: {table['id'].nunique()} eructations, {len(tests)} tests")
    return {"window_null": table, "band_tests": tests}


def measure_window(config: dict, sound: dict, events: pd.DataFrame) -> pd.DataFrame:
    """
    Measure the eructations of one window and their null spans.

    Arguments:
        config: the settings.
        sound: the audio cell of the window.
        events: its eructations with id, trial, animal, label_set, start_s, end_s.

    Returns:
        Per eructation a row of kind burp and one of kind null with spans.

    Example:
        >>> measure_window(config, sound, events)["kind"].tolist()
        ['burp', 'null']
    """
    from dataloader import decode_sound

    meter = FeatureMeter(config)
    samples = decode_sound(sound).astype(np.float64)
    spectra = meter.measure_spectra(samples)
    duration = len(samples) / meter.rate
    events = events.sort_values("start_s")
    rows = []
    for event in events.itertuples():
        keys = {"id": event.id, "trial": event.trial, "animal": event.animal}
        keys["label_set"] = event.label_set
        values = meter.measure(samples, event.start_s, event.end_s, spectra)
        rows.append({**keys, "kind": "burp", "spans": 1, **values})
        spans = list_null_spans(events, event.end_s - event.start_s, duration)
        if spans:
            measured = [meter.measure(samples, a, b, spectra) for a, b in spans]
            means = pd.DataFrame(measured).mean().to_dict()
            rows.append({**keys, "kind": "null", "spans": len(spans), **means})
    return pd.DataFrame(rows)


def list_null_spans(events: pd.DataFrame, length: float, duration: float) -> list:
    """
    Cut a window, outside its eructations, into spans of one length.

    Arguments:
        events: the eructations of the window, sorted by start_s.
        length: span length (s).
        duration: window length (s).

    Returns:
        (start, end) of each span; each stretch between eructations holds as
        many as fit, side by side, centered in the stretch.

    Example:
        >>> list_null_spans(events, 2.0, 20.0)[:2]
        [(0.37, 2.37), (2.37, 4.37)]
    """
    starts = [0.0, *events["end_s"]]
    ends = [*events["start_s"], duration]
    spans = []
    for start, end in zip(starts, ends):
        count = int((end - start) // length) if end > start else 0
        edge = start + (end - start - count * length) / 2
        spans += [(edge + k * length, edge + (k + 1) * length) for k in range(count)]
    return spans


def test_bands(table: pd.DataFrame, bands: list) -> pd.DataFrame:
    """
    Test eructations against their nulls by animal, with the Holm correction.

    Arguments:
        table: window_null rows.
        bands: band names.

    Returns:
        One row per quantity, label set and band: animals, mean_burp,
        mean_null, difference_mean, t, p, p_holm.

    Example:
        >>> len(test_bands(table, bands))
        54
    """
    keys = ["label_set", "kind", "animal"]
    rows = []
    for quantity in QUANTITIES:
        columns = [f"{quantity}_{band}" for band in bands]
        means = table.groupby(keys)[columns].mean()
        for label_set, part in means.groupby(level="label_set", sort=False):
            pairs = part.droplevel("label_set")
            for band, column in zip(bands, columns):
                wide = pairs[column].unstack("kind").dropna()
                differences = wide["burp"] - wide["null"]
                test = scipy.stats.ttest_1samp(differences, 0.0)
                rows.append(
                    {
                        "quantity": quantity,
                        "label_set": label_set,
                        "band": band,
                        "animals": len(wide),
                        "mean_burp": wide["burp"].mean(),
                        "mean_null": wide["null"].mean(),
                        "difference_mean": differences.mean(),
                        "t": float(test.statistic),
                        "p": float(test.pvalue),
                    }
                )
    tests = pd.DataFrame(rows)
    tests["p_holm"] = correct_holm(tests["p"])
    return tests


def correct_holm(values: pd.Series) -> pd.Series:
    """
    Correct p-values with the method of Holm.

    Arguments:
        values: p-values of one family; NaN is no test.

    Returns:
        Corrected p-values on the same index.

    Example:
        >>> correct_holm(pd.Series([0.01, 0.04, 0.03])).round(2).tolist()
        [0.03, 0.06, 0.06]
    """
    ordered = values.dropna().sort_values()
    factors = len(ordered) - np.arange(len(ordered))
    corrected = np.minimum(np.maximum.accumulate(ordered.to_numpy() * factors), 1.0)
    return pd.Series(corrected, index=ordered.index).reindex(values.index)


def shuffle_events(
    events: pd.DataFrame,
    windows: pd.DataFrame,
    gaps: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Move each label to a random free place inside its own window.

    Arguments:
        events: uri, start_s, end_s.
        windows: uri, duration_s.
        gaps: spans a moved label must not overlap.
        rng: random generator of the permutation.

    Returns:
        events with new start_s and end_s; lengths kept, no overlaps.

    Example:
        >>> len(shuffle_events(events, windows, gaps, np.random.default_rng(1)))
        322
    """
    durations = windows.set_index("uri")["duration_s"]
    taken = {
        uri: list(zip(rows["start_s"], rows["end_s"]))
        for uri, rows in gaps.groupby("uri")
    }
    starts = []
    for event in events.itertuples():
        length = event.end_s - event.start_s
        blocked = taken.setdefault(event.uri, [])
        duration = max(float(durations[event.uri]) - length, 0.0)
        for _ in range(1000):
            start = float(rng.uniform(0.0, duration))
            if all(start + length <= a or b <= start for a, b in blocked):
                break
        else:
            raise ValueError(f"no free place for a {length:.2f} s label")
        blocked.append((start, start + length))
        starts.append(start)
    lengths = events["end_s"] - events["start_s"]
    return events.assign(start_s=starts, end_s=np.array(starts) + lengths)


def embed_eructations(
    path_runs: Path, release: Release, config: dict, device: str
) -> dict:
    """
    Embed every eructation with the fold detector that never trained on its animal.

    Arguments:
        path_runs: folder of the runs.
        release: the release.
        config: the settings.
        device: torch device.

    Returns:
        {"embedding": model, id, group, label_set, animal, trial, vector, pc1,
        pc2, share_pc1, share_pc2; "silhouette": model, grouping, permutation
        (0 is the measured score), score}. SetAll also embeds one background
        span beside each eructation and one from a window without eructation.

    Example:
        >>> embed_eructations(Path("runs"), release, config, "cuda")["silhouette"].shape
        (13013, 4)
    """
    validation = config["validation"]
    rng = np.random.default_rng(validation["seed_shuffles"])
    maps, scores = [], []
    for model in config["models"]:
        tables = build_tables(release, model, config)
        spans = release.events.assign(group="eructation")
        if model == "SetAll":
            spans = pd.concat([spans, list_backgrounds(release, config)])
        folds = tables["windows"].set_index("uri")["fold"]
        spans = spans.assign(fold=spans["window"].map(folds).to_numpy())
        vectors = embed_spans(path_runs / model / "p0", spans, release, config, device)
        table = spans[["id", "group", "label_set", "animal", "trial"]].copy()
        table["vector"] = list(vectors)
        components, shares = project_vectors(vectors)
        table = table.assign(pc1=components[:, 0], pc2=components[:, 1])
        maps.append(table.assign(model=model, share_pc1=shares[0], share_pc2=shares[1]))
        distances = measure_distances(vectors)
        is_burp = (table["group"] == "eructation").to_numpy()
        groupings = {name: is_burp for name in ["label_set", "animal", "trial"]}
        if model == "SetAll":
            groupings["group"] = np.ones(len(table), dtype=bool)
        for grouping, rows in groupings.items():
            labels = pd.factorize(table.loc[rows, grouping])[0]
            values = score_shuffles(
                distances[np.ix_(rows, rows)], labels, validation["shuffles"], rng
            )
            scores.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "grouping": grouping,
                        "permutation": np.arange(len(values)),
                        "score": values,
                    }
                )
            )
    return {
        "embedding": pd.concat(maps, ignore_index=True),
        "silhouette": pd.concat(scores, ignore_index=True),
    }


def list_backgrounds(release: Release, config: dict) -> pd.DataFrame:
    """
    Pick one background span beside each eructation and one from an empty window.

    Arguments:
        release: the release.
        config: the settings (validation.seed_background).

    Returns:
        Spans with id, window, start_s, end_s, group "background", trial,
        animal and label_set "none". A beside span has the eructation's length
        and lies in its window, clear of every eructation; an empty span has
        the median length and lies in a window without eructation of its trial.

    Example:
        >>> list_backgrounds(release, config)["group"].unique().tolist()
        ['background']
    """
    rng = np.random.default_rng(config["validation"]["seed_background"])
    events, windows = release.events, release.windows.set_index("id")
    median = float((events["end_s"] - events["start_s"]).median())
    rows = []
    by_window = dict(tuple(events.groupby("window")))
    for event in events.itertuples():
        length = event.end_s - event.start_s
        blocked = list(
            zip(by_window[event.window]["start_s"], by_window[event.window]["end_s"])
        )
        duration = windows.loc[event.window, "duration_s"]
        starts = slide_spans(length, duration, blocked)
        if starts:
            start = float(rng.choice(starts))
            rows.append(
                (
                    f"{event.id}-beside",
                    event.window,
                    start,
                    start + length,
                    event.trial,
                    event.animal,
                )
            )
    for trial, part in events.groupby("trial"):
        is_empty = (windows["kind_source"] == "without") & (windows["trial"] == trial)
        pool = [
            (window, start)
            for window, row in windows[is_empty].iterrows()
            for start in slide_spans(median, row["duration_s"], [])
        ]
        picked = rng.choice(len(pool), size=min(len(part), len(pool)), replace=False)
        for number, place in enumerate(picked):
            window, start = pool[place]
            animal = windows.loc[window, "animal"]
            rows.append(
                (
                    f"{trial}-empty-{number}",
                    window,
                    start,
                    start + median,
                    trial,
                    animal,
                )
            )
    columns = ["id", "window", "start_s", "end_s", "trial", "animal"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(group="background", label_set="none")


def slide_spans(length: float, duration: float, blocked: list) -> list:
    """
    Cut a window end to end into spans and keep those clear of blocked spans.

    Arguments:
        length: span length (s).
        duration: window length (s).
        blocked: (start, end) spans to avoid.

    Returns:
        The starts of the kept spans (s).

    Example:
        >>> slide_spans(2.0, 9.0, [(4.5, 5.0)])
        [0.0, 2.0, 6.0]
    """
    if length <= 0:
        return []
    starts = [k * length for k in range(int((duration + 0.001) // length))]
    return [s for s in starts if not any(s < b and a < s + length for a, b in blocked)]


def embed_spans(
    path_model: Path, spans: pd.DataFrame, release: Release, config: dict, device: str
) -> np.ndarray:
    """
    Average the step vectors inside each span, through the detector of its fold.

    Arguments:
        path_model: runs/<model>/p0 with f<fold>/checkpoints/best.pt.
        spans: window, start_s, end_s, fold.
        release: the release (for the cached 16 kHz windows).
        config: the settings.
        device: torch device.

    Returns:
        (spans, width) float32 vectors of length 1.

    Example:
        >>> embed_spans(Path("runs/SetAll/p0"), spans, release, config, "cuda").shape
        (14676, 768)
    """
    import soundfile as sf
    import torch

    from model import FrameDetector, compute_mel

    sslam, frames = config["sslam"], config["train"]["chunk_frames"]
    steps = frames // sslam["patch"]
    chunk_s = steps * sslam["step_s"]
    detector = FrameDetector(sslam).eval().to(device)
    sums = np.zeros((len(spans), sslam["width"]))
    counts = np.zeros(len(spans))
    spans = spans.reset_index(drop=True)
    for fold, part in spans.groupby("fold"):
        path_best = path_model / f"f{fold}" / "checkpoints" / "best.pt"
        state = torch.load(path_best, map_location="cpu", weights_only=True)
        detector.load_state_dict(state)
        for row in part.itertuples():
            path_wav = release.path_wav(row.window)
            duration = sf.info(path_wav).duration
            for start_plan in plan_chunks(row.start_s, row.end_s, chunk_s):
                start = max(0.0, min(start_plan, duration - chunk_s))
                samples, rate = sf.read(
                    path_wav,
                    start=round(start * sslam["rate"]),
                    frames=round(chunk_s * sslam["rate"]),
                    dtype="float32",
                )
                samples = np.pad(samples, (0, round(chunk_s * rate) - len(samples)))
                mel = compute_mel(torch.from_numpy(samples), frames, sslam)
                with torch.no_grad():
                    vectors = (
                        detector.embed(mel[None].to(device))[0].float().cpu().numpy()
                    )
                inside = find_steps(
                    start, row.start_s, row.end_s, steps, sslam["step_s"]
                )
                inside &= (
                    start + sslam["step_s"] * (np.arange(steps) + 0.5) >= start_plan
                )
                sums[row.Index] += vectors[inside].sum(axis=0)
                counts[row.Index] += inside.sum()
    vectors = sums / np.maximum(counts, 1.0)[:, None]
    lengths = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return (vectors / lengths).astype(np.float32)


def plan_chunks(start: float, end: float, chunk_s: float) -> list:
    """
    Lay chunks over a span: one centered chunk, or chunks end to end if longer.

    Arguments:
        start: span start (s).
        end: span end (s).
        chunk_s: chunk length (s).

    Returns:
        Chunk starts (s), never below 0.

    Example:
        >>> plan_chunks(10.0, 12.0, 5.12)
        [8.44]
    """
    if end - start <= chunk_s:
        return [max(0.0, (start + end) / 2 - chunk_s / 2)]
    count = math.ceil((end - start) / chunk_s)
    return [start + chunk_s * k for k in range(count)]


def find_steps(
    start_chunk: float, start: float, end: float, count: int, step_s: float
) -> np.ndarray:
    """
    Mark the steps of a chunk whose middle lies in a span.

    Arguments:
        start_chunk: chunk start (s).
        start: span start (s).
        end: span end (s).
        count: steps in the chunk.
        step_s: step length (s).

    Returns:
        Boolean mask; a span too short for any middle gets its nearest step.

    Example:
        >>> find_steps(38.44, 40.0, 40.4, 32, 0.16).nonzero()[0]
        array([10, 11])
    """
    middles = start_chunk + step_s * (np.arange(count) + 0.5)
    inside = (middles >= start) & (middles <= end)
    if not inside.any() and end - start <= count * step_s:
        inside[np.abs(middles - (start + end) / 2).argmin()] = True
    return inside


def project_vectors(vectors: np.ndarray) -> tuple:
    """
    Project vectors on their first two principal components.

    Arguments:
        vectors: (n, width).

    Returns:
        (components (n, 2), share of the variance of each).

    Example:
        >>> project_vectors(vectors)[0].shape
        (4892, 2)
    """
    centered = vectors - vectors.mean(axis=0)
    _, values, directions = np.linalg.svd(centered, full_matrices=False)
    return centered @ directions[:2].T, (values**2 / (values**2).sum())[:2]


def measure_distances(vectors: np.ndarray) -> np.ndarray:
    """
    Give the cosine distance between every two vectors.

    Arguments:
        vectors: (n, width).

    Returns:
        (n, n) float32, 0 on the diagonal.

    Example:
        >>> measure_distances(np.array([[1.0, 0.0], [0.0, 2.0]]))
        array([[0., 1.],
               [1., 0.]], dtype=float32)
    """
    units = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    distances = (1 - units @ units.T).astype(np.float32)
    np.fill_diagonal(distances, 0)
    return distances


def score_shuffles(
    distances: np.ndarray, labels: np.ndarray, shuffles: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Score the groups, then the groups with shuffled labels.

    Arguments:
        distances: from measure_distances.
        labels: group number of each vector.
        shuffles: number of shuffles.
        rng: random generator.

    Returns:
        shuffles + 1 silhouette scores, the measured score first.

    Example:
        >>> score_shuffles(distances, labels, 2, np.random.default_rng(1)).round(3)
        array([ 0.912, -0.001,  0.   ])
    """
    scores = [score_groups(distances, labels[:, None])]
    for first in range(0, shuffles, BATCH_SHUFFLE):
        count = min(BATCH_SHUFFLE, shuffles - first)
        shuffled = np.stack([rng.permutation(labels) for _ in range(count)])
        scores.append(score_groups(distances, shuffled.T))
    return np.concatenate(scores)


def score_groups(distances: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Give the silhouette score of several labelings at once.

    Arguments:
        distances: (n, n).
        labels: (n, labelings) group numbers.

    Returns:
        One mean silhouette per labeling.

    Example:
        >>> score_groups(distances, np.array([[0, 0, 1, 1]]).T).round(2)
        array([0.95])
    """
    spans, labelings = labels.shape
    groups = int(labels.max()) + 1
    is_group = labels[:, :, None] == np.arange(groups)
    counts = is_group.sum(axis=0)
    sums = distances @ is_group.reshape(spans, -1).astype(distances.dtype)
    sums = sums.reshape(spans, labelings, groups)
    size_own = (counts[None] * is_group).sum(axis=2)
    own = (sums * is_group).sum(axis=2) / (size_own - 1)
    means = np.where(is_group, np.inf, sums / counts[None])
    other = means.min(axis=2)
    return ((other - own) / np.maximum(own, other)).mean(axis=0)


def measure_examples(
    path_runs: Path, path_out: Path, release: Release, config: dict, device: str
) -> pd.DataFrame:
    """
    Read the last-layer attention of Model_SetAll on the example eructations.

    Arguments:
        path_runs: folder of the runs.
        path_out: folder with embedding.parquet (for the typical eructations).
        release: the release.
        config: the settings (validation.attention_examples).
        device: torch device.

    Returns:
        One row per example: id, kind (example, or typical of a label set),
        fold, start_chunk_s, start_s, end_s (in the chunk), probabilities,
        attention (steps x bands, flattened) and share_inside.

    Example:
        >>> measure_examples(Path("runs"), Path("out"), release, config, "cuda")["kind"].iloc[-1]
        'example'
    """
    import soundfile as sf
    import torch

    from model import FrameDetector, compute_mel

    sslam, frames = config["sslam"], config["train"]["chunk_frames"]
    steps, bands = frames // sslam["patch"], sslam["mel_bins"] // sslam["patch"]
    chunk_s = steps * sslam["step_s"]
    picks = pick_typical(path_out / "embedding.parquet")
    picks += [(name, "example") for name in config["validation"]["attention_examples"]]
    events = release.events.set_index("id")
    folds = build_tables(release, "SetAll", config)["windows"].set_index("uri")["fold"]
    detector = FrameDetector(sslam).eval()
    rows = []
    for name, kind in picks:
        event = events.loc[name]
        fold = int(folds[event["window"]])
        path_best = path_runs / "SetAll" / "p0" / f"f{fold}" / "checkpoints" / "best.pt"
        detector.load_state_dict(
            torch.load(path_best, map_location="cpu", weights_only=True)
        )
        path_wav = release.path_wav(event["window"])
        room = max(sf.info(path_wav).duration - chunk_s, 0.0)
        middle = (event["start_s"] + event["end_s"]) / 2
        start_chunk = float(np.clip(middle - chunk_s / 2, 0.0, room))
        count = round(chunk_s * sslam["rate"])
        samples, _ = sf.read(
            path_wav,
            start=round(start_chunk * sslam["rate"]),
            frames=count,
            dtype="float32",
        )
        samples = np.pad(samples, (0, count - len(samples)))
        mel = compute_mel(torch.from_numpy(samples), frames, sslam)
        logits, attention = detector.to(device).attend(mel[None].to(device))
        middles = start_chunk + sslam["step_s"] * (np.arange(steps) + 0.5)
        is_step = (middles >= event["start_s"]) & (middles <= event["end_s"])
        is_inside = np.repeat(is_step, bands)
        weights = attention.cpu()[torch.from_numpy(is_inside)].mean(dim=0).numpy()
        rows.append(
            {
                "id": name,
                "kind": kind,
                "label_set": event["label_set"],
                "fold": fold,
                "start_chunk_s": start_chunk,
                "start_s": event["start_s"] - start_chunk,
                "end_s": event["end_s"] - start_chunk,
                "probabilities": torch.sigmoid(logits).cpu().numpy(),
                "attention": weights,
                "share_inside": float(weights[is_inside].sum() / weights.sum()),
            }
        )
    return pd.DataFrame(rows)


def pick_typical(path_embedding: Path) -> list:
    """
    Pick, per label set, the eructation nearest the mean SetAll vector.

    Arguments:
        path_embedding: embedding.parquet; missing gives no pick.

    Returns:
        [(id, "typical <label set>"), ...].

    Example:
        >>> pick_typical(Path("out/embedding.parquet"))[0]
        ('SetRef-000123-01', 'typical SetRef')
    """
    if not path_embedding.exists():
        return []
    table = pd.read_parquet(path_embedding)
    table = table[(table["model"] == "SetAll") & (table["group"] == "eructation")]
    picks = []
    for label_set, rows in table.groupby("label_set", sort=False):
        units = np.stack(rows["vector"].to_numpy())
        place = int(np.argmax(units @ units.mean(axis=0)))
        picks.append((rows["id"].iloc[place], f"typical {label_set}"))
    return picks


if __name__ == "__main__":
    main()
