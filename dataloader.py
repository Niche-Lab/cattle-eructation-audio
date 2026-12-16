"""
Load the Hugging Face release, assign folds, and feed the detector.

Before running:
    The release is on the Hub (config.yaml data.dataset) or in data.local_dir.
    A label-set file (SetRef, Set24, Set26) holds one row per reviewed window
    (trial, sex and time_realworld are left out below):
                   id animal          time_realworld         type  \
    10  SetRef-000011   c2K4 2024-05-12 03:09:27.340  window_burp
    11  SetRef-000012   c2K4 2024-05-12 03:10:11.040  window_burp
    12  SetRef-000013   c2K4 2024-05-12 03:10:47.540  window_burp
                                 event                  audio
    10                [[13.46, 14.45]]  {'bytes': b'fLaC...'}
    11                [[26.11, 26.57]]  {'bytes': b'fLaC...'}
    12  [[3.39, 5.62], [24.93, 26.26]]  {'bytes': b'fLaC...'}
    A window carries its sound, and time_realworld is the clock time at its
    start. event lists the onset and offset of every eructation of the label
    set of the file marked in the window, in s from the start of the window
    and in order of onset: the label set of an eructation is the file it is
    in. A window of type window_background has no eructation and an empty
    list. The length of a window is the length of its sound. A window of
    SetRef that also holds Set24 eructations is a second time in Set24, with
    the same animal, time_realworld and sound, and lists its Set24
    eructations there:
                 id animal          time_realworld         type          event
    3  Set24-000004   c2K4 2024-05-12 03:10:11.040  window_burp  [[1.34, 2.4]]
    Such a twin row is not a window of its own: its eructations belong to the
    window of SetRef (find_twins).

Goal:
    Cache every window at 16 kHz and print or search the folds by animal.

Outcome:
    data.cache/<window id>.wav, and with --folds a CSV of trial, animal, fold.

Example:
    $ python dataloader.py \
        --config config.yaml \
        --prepare
    6275 windows, 4892 eructations
"""

import argparse
import io
import itertools
import math
from functools import cached_property
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
import yaml
from torch.utils.data import DataLoader

TYPE_WINDOW_BURP = "window_burp"
TYPE_WINDOW_BACKGROUND = "window_background"
TYPES_WINDOW = [TYPE_WINDOW_BURP, TYPE_WINDOW_BACKGROUND]
KIND_HELD = "held"
# the columns that every release file starts with
COLUMNS_HEAD = ["id", "trial", "animal", "sex", "time_realworld"]
# the columns of a label-set file (SetRef, Set24, Set26), in order; the label
# set of an eructation is the file it is in
COLUMNS_LABEL = [*COLUMNS_HEAD, "type", "event", "audio"]
# the columns of a file of detections (Infer24, Infer26), in order; their audio
# takes gigabytes, so read these files with the columns you need and without it
COLUMNS_INFER = [*COLUMNS_HEAD, "event", "confidence_score", "audio"]
# the columns of Recordings, the table of the one-hour recordings, in order
COLUMNS_RECORDING = [*COLUMNS_HEAD, "duration_s"]
# the columns of a window row that hold one value per event of the window
COLUMNS_EVENT = ["confidence_score"]
# two rows of two label-set files with the same values here are one window
COLUMNS_TWIN = ["animal", "time_realworld"]
RATE_RELEASE = 8000
FLOOR_LEVEL = 1e-10
# the fold search evens these totals per trial; the last two give the mean level
MEASURES = ["windows_with", "events", "seconds_with", "seconds_without"]
MEASURES += ["seconds_loud", "level_seconds", "seconds_all"]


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
        "--cache", "-k", type=Path,
        default=None,
        help="folder of the 16 kHz windows",
    )
    p.add_argument(
        "--prepare", "-p",
        action="store_true",
        help="write the 16 kHz copy of every window",
    )
    p.add_argument(
        "--folds", "-f", type=Path,
        default=None,
        help="CSV that receives the fold of each animal",
    )
    p.add_argument(
        "--search-folds", "-s",
        action="store_true",
        help="search balanced folds instead of reading folds.table",
    )
    p.add_argument(
        "--workers", "-w", type=int,
        default=8,
        help="processes that decode audio",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Load the release, cache the windows, and print the folds.

    Example:
        $ python dataloader.py \
            --config config.yaml
        6275 windows, 4892 eructations
        fold 1: c3204 c3227 c3228 c3243 c3277 | 240N 246N
    """
    args = parse_args()
    overrides = {"data.local_dir": args.local_dir, "data.cache": args.cache}
    config = load_config(args.config, overrides)
    release = Release(config)
    print(f"{len(release.windows)} windows, {len(release.events)} eructations")
    if args.prepare:
        print(f"wrote {release.prepare(args.workers)} windows to {release.cache}")
    table_fold = list_folds(release, config, args.search_folds, args.workers)
    print_folds(table_fold)
    if args.folds:
        args.folds.parent.mkdir(parents=True, exist_ok=True)
        table_fold.to_csv(args.folds, index=False)


def load_config(path_config: Path, overrides: dict | None = None) -> dict:
    """
    Read config.yaml and apply overrides.

    Arguments:
        path_config: the YAML file.
        overrides: {"section.key": value}; a None value is ignored.

    Returns:
        The settings as nested dicts.

    Example:
        >>> load_config(Path("config.yaml"), {"train.epochs": 2})["train"]["epochs"]
        2
    """
    config = yaml.safe_load(Path(path_config).read_text())
    for name, value in (overrides or {}).items():
        if value is not None:
            section, key = name.split(".")
            config[section][key] = value
    return config


def list_folds(
    release: "Release", config: dict, is_search: bool, workers: int
) -> pd.DataFrame:
    """
    Give each animal its fold: from folds.table, or searched anew.

    Arguments:
        release: the release.
        config: the settings.
        is_search: search balanced folds instead of reading the table.
        workers: processes that decode audio for the window levels.

    Returns:
        One row per animal: trial, animal, fold.

    Example:
        >>> list_folds(release, config, False, 8).head(1)
             trial animal  fold
        0  Trial24  c3204     1
    """
    windows = release.windows
    if is_search:
        levels = release.measure_levels(workers)
        table_animal = count_animals(windows, release.events, levels)
        table_fold = search_folds(table_animal, config)
    else:
        table_fold = windows[["trial", "animal"]].drop_duplicates()
        table_fold["fold"] = table_fold["animal"].map(read_folds(config))
    table_fold = table_fold[["trial", "animal", "fold"]]
    return table_fold.sort_values(["fold", "trial", "animal"], ignore_index=True)


def print_folds(table_fold: pd.DataFrame) -> None:
    """
    Print the animals of each fold, one trial after the other.

    Arguments:
        table_fold: trial, animal, fold.

    Example:
        >>> print_folds(table_fold)
        fold 1: c3204 c3227 c3228 c3243 c3277 | 240N 246N
    """
    for fold, rows in table_fold.groupby("fold"):
        trials = sorted(rows["trial"].unique())
        names = [" ".join(rows.loc[rows["trial"] == t, "animal"]) for t in trials]
        print(f"fold {fold}: " + " | ".join(names))


def read_file(config: dict, name: str, columns: list | None = None) -> pd.DataFrame:
    """
    Read one release file from data.local_dir or the Hub.

    Arguments:
        config: the settings.
        name: SetRef, Set24, Set26, Infer24, Infer26 or Recordings.
        columns: the columns to read; None reads all. Name the columns of
            Infer24 and Infer26 and leave audio out: their sound takes
            gigabytes.

    Returns:
        The rows of the file.

    Example:
        >>> read_file(config, "SetRef", ["id", "type"]).head(3)
                      id         type
        0  SetRef-000001  window_burp
        1  SetRef-000002  window_burp
        2  SetRef-000003  window_burp
    """
    data = config["data"]
    if data.get("local_dir"):
        path = Path(data["local_dir"]) / "data" / f"{name}.parquet"
    elif columns and "audio" not in columns:
        # without the sound, only the named columns travel from the Hub
        revision = data.get("revision") or "main"
        path = f"hf://datasets/{data['dataset']}@{revision}/data/{name}.parquet"
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            data["dataset"],
            f"data/{name}.parquet",
            repo_type="dataset",
            revision=data.get("revision"),
        )
    return pd.read_parquet(path, columns=columns)


class Release:
    """
    The reviewed windows and the labeled eructations of the release.

    Make it with `Release(config)`. `rows` has the rows of the label-set files
    as they are, with `file`, the name of their file; `twins` names the rows
    that repeat a window of an earlier file; `windows` has one row per window
    with its `duration_s`, the length of its sound; `events` has one row per
    eructation with `window`, the id of the window that holds it, `start_s`
    and `end_s` in seconds from the start of that window, and its
    `label_set`, the file it is in. `audio(id)` decodes a window at 8 kHz and
    `path_wav(id)` is its 16 kHz copy, written by `prepare`.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self.sets = config["data"]["label_sets"]
        self.cache = Path(config["data"]["cache"])

    @cached_property
    def rows(self) -> pd.DataFrame:
        """
        Every row of the three label-set files, without audio.

        Returns:
            The columns of COLUMNS_LABEL except audio, with file, the name of
            the file of the row, in the order of data.label_sets.

        Example:
            >>> release.rows[["id", "time_realworld", "type", "event", "file"]].head(3)
                          id          time_realworld         type             event    file
            0  SetRef-000001 2024-05-11 14:46:30.000  window_burp  [[10.85, 12.86]]  SetRef
            1  SetRef-000002 2024-05-11 15:25:05.140  window_burp   [[14.71, 15.3]]  SetRef
            2  SetRef-000003 2024-05-12 02:08:12.840  window_burp  [[20.45, 22.85]]  SetRef
        """
        columns = [name for name in COLUMNS_LABEL if name != "audio"]
        parts = [
            read_file(self.config, name, columns).assign(file=name)
            for name in self.sets
        ]
        return pd.concat(parts, ignore_index=True)

    @cached_property
    def twins(self) -> dict:
        """
        The rows that repeat a window of an earlier file, from find_twins.

        Returns:
            {id of the twin row: id of its window}.

        Example:
            >>> release.twins["Set24-000004"]
            'SetRef-000012'
        """
        return find_twins(self.rows)

    @cached_property
    def windows(self) -> pd.DataFrame:
        """
        The reviewed windows, with kind_source (with or without) and duration_s.

        Returns:
            One row per window, in the order of the rows: the rows without
            the twins and without event, kind_source from type, and
            duration_s, the length of the sound of the window (s).

        Example:
            >>> release.windows[["id", "file", "kind_source", "duration_s"]].head(3)
                          id    file kind_source  duration_s
            0  SetRef-000001  SetRef        with    20.04250
            1  SetRef-000002  SetRef        with    20.79475
            2  SetRef-000003  SetRef        with    40.53975
        """
        is_twin = self.rows["id"].isin(self.twins)
        windows = self.rows[~is_twin].drop(columns="event").reset_index(drop=True)
        is_burp = windows["type"] == TYPE_WINDOW_BURP
        windows["kind_source"] = np.where(is_burp, "with", "without")
        windows["duration_s"] = [
            measure_duration(self.sounds[window]) for window in windows["id"]
        ]
        return windows

    @cached_property
    def events(self) -> pd.DataFrame:
        """
        The labeled eructations with label_set and their window.

        Returns:
            One row per eructation, from unpack_events, in the order of the
            rows and of the onsets in each row: id, trial, animal, sex,
            time_realworld (clock time of the onset), window, start_s, end_s
            and label_set (the file of its row). The window of an eructation
            of a twin row is the window that the twin repeats.

        Example:
            >>> release.events[["id", "window", "start_s", "end_s", "label_set"]].iloc[322:325]
                              id         window  start_s  end_s label_set
            322  Set24-000003-01   Set24-000003    12.03  12.94     Set24
            323  Set24-000004-01  SetRef-000012     1.34   2.40     Set24
            324  Set24-000005-01   Set24-000005    13.86  16.15     Set24
            >>> release.events["label_set"].value_counts()["SetRef"]
            322
        """
        events = unpack_events(self.rows.drop(columns="type"))
        events["window"] = events["window"].map(lambda name: self.twins.get(name, name))
        return events.rename(columns={"file": "label_set"})

    @cached_property
    def sounds(self) -> dict:
        """
        The FLAC of every window, by window id.

        Returns:
            {id: {"bytes": ..., "path": ...}}; a twin row repeats the sound of
            its window and is left out.

        Example:
            >>> len(release.sounds)
            6275
        """
        parts = [read_file(self.config, name, ["id", "audio"]) for name in self.sets]
        table = pd.concat(parts, ignore_index=True)
        table = table[~table["id"].isin(self.twins)]
        return dict(zip(table["id"], table["audio"]))

    def audio(self, window: str) -> np.ndarray:
        """
        Decode one window at 8 kHz.

        Arguments:
            window: the window id.

        Returns:
            Float samples.

        Example:
            >>> release.audio("SetRef-000001").shape
            (160340,)
        """
        return decode_sound(self.sounds[window])

    def path_wav(self, window: str) -> Path:
        """
        Give the cached 16 kHz file of one window.

        Arguments:
            window: the window id.

        Returns:
            data.cache/<id>.wav.

        Example:
            >>> release.path_wav("SetRef-000001").name
            'SetRef-000001.wav'
        """
        return self.cache / f"{window}.wav"

    def prepare(self, workers: int = 8) -> int:
        """
        Write the missing 16 kHz copies.

        Arguments:
            workers: processes that resample.

        Returns:
            The number of files written.

        Example:
            >>> release.prepare(8)
            6275
        """
        todo = [w for w in self.windows["id"] if not self.path_wav(w).exists()]
        if todo:
            self.cache.mkdir(parents=True, exist_ok=True)
            rate = self.config["sslam"]["rate"]
            jobs = [(self.sounds[w], self.path_wav(w), rate) for w in todo]
            with Pool(workers) as pool:
                pool.starmap(write_resampled, jobs, chunksize=16)
        return len(todo)

    def measure_levels(self, workers: int = 8) -> pd.Series:
        """
        Measure the mean power of every window.

        Arguments:
            workers: processes that decode.

        Returns:
            dB re full scale, by window id.

        Example:
            >>> release.measure_levels(8).iloc[0].round(1)
            -59.0
        """
        sounds = [self.sounds[w] for w in self.windows["id"]]
        with Pool(workers) as pool:
            values = pool.map(measure_level, sounds)
        return pd.Series(values, index=self.windows["id"].to_numpy())


def decode_sound(sound: dict, rate: int | None = RATE_RELEASE) -> np.ndarray:
    """
    Decode the FLAC bytes of one window to mono samples.

    Arguments:
        sound: an audio cell of the release, with bytes.
        rate: resample to this rate (Hz) when the file differs; None keeps it.

    Returns:
        Mono float32 samples.

    Example:
        >>> decode_sound(release.sounds["SetRef-000001"]).dtype
        dtype('float32')
    """
    samples, rate_file = sf.read(io.BytesIO(sound["bytes"]), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate is not None and rate_file != rate:
        samples = soxr.resample(samples, rate_file, rate).astype(np.float32)
    return samples


def write_resampled(sound: dict, path_wav: Path, rate: int) -> None:
    """
    Resample one window and write it as 16-bit WAV.

    Arguments:
        sound: an audio cell of the release.
        path_wav: the file to write.
        rate: the target rate (Hz).

    Example:
        >>> write_resampled(sound, Path("cache/SetRef-000001.wav"), 16000)
    """
    samples = decode_sound(sound, rate)
    sf.write(path_wav, np.clip(samples, -1.0, 1.0), rate, subtype="PCM_16")


def measure_level(sound: dict) -> float:
    """
    Give the mean power of one window in dB re full scale.

    Arguments:
        sound: an audio cell of the release.

    Returns:
        The level (dB).

    Example:
        >>> round(measure_level(sound), 1)
        -59.0
    """
    power = (decode_sound(sound, None).astype(float) ** 2).mean()
    return float(10 * np.log10(power + FLOOR_LEVEL))


def measure_duration(sound: dict) -> float:
    """
    Give the length of the sound of one window, read from its FLAC header.

    Arguments:
        sound: an audio cell of the release, with bytes.

    Returns:
        The length (s): the number of samples over the sample rate. No sample
        is decoded.

    Example:
        >>> measure_duration(release.sounds["SetRef-000001"])
        20.0425
    """
    return float(sf.info(io.BytesIO(sound["bytes"])).duration)


def unpack_events(rows: pd.DataFrame) -> pd.DataFrame:
    """
    Give one row per event of window rows: an eructation or a detection.

    Arguments:
        rows: window rows of a label-set file or of an Infer file, with id and
            event, the list of the [onset, offset] of every event in the
            window (s from the start of the window). confidence_score, when
            it is there, holds one value per event.

    Returns:
        One row per event, in the order of the rows and of the events in each
        row: id (the id of the row, a hyphen and the 2-digit number of the
        event in the row), the other columns of the row, window (the id of
        the row), start_s and end_s (s from the start of the window), and
        confidence_score as one value. time_realworld becomes the clock time
        of the onset, rounded to 10 ms, when the rows hold a clock time. A
        row whose event is not a list of pairs, or whose confidence_score
        does not hold one value per event, raises ValueError. This function,
        pack_events and find_twins are the only code that knows how the rows
        keep their events.

    Example:
        >>> rows[["id", "time_realworld", "event", "file"]].iloc[11:14]
                       id          time_realworld                           event    file
        11  SetRef-000012 2024-05-12 03:10:11.040                [[26.11, 26.57]]  SetRef
        12  SetRef-000013 2024-05-12 03:10:47.540  [[3.39, 5.62], [24.93, 26.26]]  SetRef
        13  SetRef-000014 2024-05-12 03:11:33.430                [[14.27, 14.65]]  SetRef
        >>> unpack_events(rows).iloc[11:14]
                          id          time_realworld    file         window  start_s  end_s
        11  SetRef-000012-01 2024-05-12 03:10:37.150  SetRef  SetRef-000012    26.11  26.57
        12  SetRef-000013-01 2024-05-12 03:10:50.930  SetRef  SetRef-000013     3.39   5.62
        13  SetRef-000013-02 2024-05-12 03:11:12.470  SetRef  SetRef-000013    24.93  26.26
    """
    counts = rows["event"].str.len()
    if counts.isna().any():
        raise ValueError("event must hold a list of [onset, offset] in every row")
    counts = counts.to_numpy(dtype=int)
    spans = [span for cell in rows["event"] for span in cell]
    spans = np.array(spans, dtype=float).reshape(-1, 2)
    if len(spans) != counts.sum():
        raise ValueError("event must hold a list of [onset, offset] in every row")
    names = [name for name in COLUMNS_EVENT if name in rows.columns]
    places = np.repeat(np.arange(len(rows)), counts)
    firsts = np.repeat(np.cumsum(counts) - counts, counts)
    numbers = np.arange(len(places)) - firsts + 1
    events = rows.drop(columns=["event", *names]).iloc[places].reset_index(drop=True)
    events["window"] = events["id"]
    events["id"] = [f"{w}-{n:02d}" for w, n in zip(events["window"], numbers)]
    events["start_s"], events["end_s"] = spans[:, 0], spans[:, 1]
    for name in names:
        if (rows[name].str.len() != counts).any():
            raise ValueError(f"{name} must hold one value per event of its row")
        events[name] = [value for cell in rows[name] for value in cell]
    clocks = events.get("time_realworld")
    if clocks is not None and pd.api.types.is_datetime64_any_dtype(clocks):
        onsets = clocks + pd.to_timedelta(events["start_s"], unit="s")
        events["time_realworld"] = onsets.dt.round("10ms")
    return events


def pack_events(
    starts: np.ndarray | list, ends: np.ndarray | list, origin_s: float = 0.0
) -> list:
    """
    Write the event cell of one window row from the events of the window.

    Arguments:
        starts: onset of each event of the window, in order of onset (s).
        ends: offset of each event (s).
        origin_s: start of the window, on the time line of the onsets (s).

    Returns:
        The [onset, offset] of each event in s from the start of the window,
        rounded to 10 ms; no event gives an empty list. unpack_events reads
        the cell back.

    Example:
        >>> pack_events([258.081, 262.5], [258.562, 263.0], 248.32)
        [[9.76, 10.24], [14.18, 14.68]]
    """
    return [
        [round(float(start) - origin_s, 2), round(float(end) - origin_s, 2)]
        for start, end in zip(starts, ends)
    ]


def find_twins(rows: pd.DataFrame) -> dict:
    """
    Find the rows that repeat a window of an earlier label-set file.

    Arguments:
        rows: the rows of the label-set files, one file after the other, with
            id, animal, time_realworld and file.

    Returns:
        {id of the twin row: id of its window}. A twin is a row with the
        animal and the time_realworld of a row of an earlier file: both are
        the same window with the same sound, and the twin lists the
        eructations of the label set of its own file. A twin is not a window
        of its own; its eructations belong to the window of the earlier file.
        A row without a clock time is no twin.

    Example:
        >>> rows[["id", "animal", "time_realworld", "event", "file"]].iloc[[11, 314, 315]]
                        id animal          time_realworld             event    file
        11   SetRef-000012   c2K4 2024-05-12 03:10:11.040  [[26.11, 26.57]]  SetRef
        314   Set24-000003   c2K4 2024-05-12 03:09:49.310  [[12.03, 12.94]]   Set24
        315   Set24-000004   c2K4 2024-05-12 03:10:11.040     [[1.34, 2.4]]   Set24
        >>> find_twins(rows)["Set24-000004"]
        'SetRef-000012'
    """
    firsts = rows.dropna(subset=COLUMNS_TWIN).drop_duplicates(COLUMNS_TWIN)
    firsts = firsts[[*COLUMNS_TWIN, "id", "file"]]
    pairs = rows[[*COLUMNS_TWIN, "id", "file"]].merge(
        firsts, on=COLUMNS_TWIN, suffixes=("", "_first")
    )
    pairs = pairs[pairs["file"] != pairs["file_first"]]
    return dict(zip(pairs["id"], pairs["id_first"]))


def read_folds(config: dict) -> dict:
    """
    Map each animal to its fold in folds.table.

    Arguments:
        config: the settings.

    Returns:
        {animal: fold}.

    Example:
        >>> read_folds(config)["c3204"]
        1
    """
    return {
        animal: int(fold)
        for fold, animals in config["folds"]["table"].items()
        for animal in animals
    }


def balance_reference(
    events: pd.DataFrame, windows: pd.DataFrame, folds: dict, count: int
) -> dict:
    """
    Re-split the Trial24 animals so the folds hold even SetRef eructations.

    Arguments:
        events: eructations with animal and label_set.
        windows: windows with trial and animal.
        folds: {animal: fold}; Trial26 animals keep theirs.
        count: number of folds.

    Returns:
        {animal: fold}. Animals with SetRef eructations go, most first, to the
        fold with the fewest so far; the others to the fold with fewest animals.

    Example:
        >>> balance_reference(events, windows, read_folds(config), 6)["c3232"]
        1
    """
    folds = dict(folds)
    counts = events[events["label_set"] == "SetRef"].groupby("animal").size()
    animals = sorted(windows.loc[windows["trial"] == "Trial24", "animal"].unique())
    animals.sort(key=lambda animal: -counts.get(animal, 0))
    burps = dict.fromkeys(range(1, count + 1), 0)
    members = dict.fromkeys(range(1, count + 1), 0)
    for animal in animals:
        number = int(counts.get(animal, 0))
        first, second = (burps, members) if number else (members, burps)
        fold = min(burps, key=lambda item: (first[item], second[item], item))
        burps[fold] += number
        members[fold] += 1
        folds[animal] = fold
    return folds


def build_tables(release: Release, model: str, config: dict) -> dict:
    """
    Build the windows, events and gaps one detector trains and is tested on.

    Arguments:
        release: the release.
        model: SetRef, Set24, Set26 or SetAll (config.yaml models).
        config: the settings.

    Returns:
        {"windows", "events", "gaps", "events_all"}. windows has uri, fold,
        kind (with, without or held) and path_wav; events holds the eructations
        the model learns; gaps the other eructations in its windows, cut out of
        training; events_all every eructation, for scoring.

    Example:
        >>> build_tables(release, "Set26", config)["windows"]["kind"].value_counts()["with"]
        1204
    """
    sets = config["models"][model]
    windows = release.windows.copy()
    events_all = release.events.rename(columns={"window": "uri"})
    count = config["folds"]["count"]
    folds = read_folds(config)
    if model == "SetRef" and config["folds"].get("balance_reference", True):
        folds = balance_reference(release.events, windows, folds, count)
    missing = set(windows["animal"]) - set(folds)
    if missing:
        raise ValueError(f"no fold for animals: {sorted(missing)}")
    windows["fold"] = windows["animal"].map(folds)
    windows["uri"] = windows["id"]
    windows["path_wav"] = [str(release.path_wav(w)) for w in windows["id"]]
    is_set = events_all["label_set"].isin(sets)
    trials = {config["data"]["label_sets"][name] for name in sets}
    is_with = windows["uri"].isin(events_all.loc[is_set, "uri"])
    is_without = (windows["kind_source"] == "without") & windows["trial"].isin(trials)
    kinds = pd.Series(KIND_HELD, index=windows.index)
    windows["kind"] = kinds.mask(is_without, "without").mask(is_with, "with")
    is_cut = events_all["uri"].isin(windows.loc[is_with, "uri"]) & ~is_set
    return {
        "windows": windows,
        "events": events_all[is_set].reset_index(drop=True),
        "gaps": events_all.loc[is_cut, ["uri", "start_s", "end_s"]],
        "events_all": events_all,
    }


def split_folds(windows: pd.DataFrame, fold: int, count: int) -> dict:
    """
    Split the windows of one iteration: the next fold validates, four train.

    Arguments:
        windows: windows with fold and kind.
        fold: the test fold.
        count: number of folds.

    Returns:
        {"train", "validation", "test"}; train and validation hold the windows
        with and without eructation, test every window of the test fold.

    Example:
        >>> len(split_folds(windows, 1, 6)["test"])
        1018
    """
    fold_validation = fold % count + 1
    is_input = windows["kind"].isin(["with", "without"])
    is_test = windows["fold"] == fold
    is_validation = windows["fold"] == fold_validation
    return {
        "train": windows[is_input & ~is_test & ~is_validation],
        "validation": windows[is_input & is_validation],
        "test": windows[is_test],
    }


def list_regions(windows: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """
    Cut the gaps out of each window.

    Arguments:
        windows: windows with uri, path_wav, duration_s.
        gaps: uri, start_s, end_s.

    Returns:
        One row per region: uri, path_wav, start_s, end_s.

    Example:
        >>> list_regions(windows, gaps[:0]).head(1)
                     uri       path_wav  start_s  end_s
        0  SetRef-000001  cache/...wav      0.0  20.04
    """
    gaps_by_uri = {
        uri: sorted(zip(rows["start_s"], rows["end_s"]))
        for uri, rows in gaps.groupby("uri")
    }
    regions = []
    for window in windows.itertuples():
        start = 0.0
        for start_gap, end_gap in gaps_by_uri.get(window.uri, []):
            if start_gap > start:
                regions.append((window.uri, window.path_wav, start, start_gap))
            start = max(start, end_gap)
        if window.duration_s > start:
            regions.append((window.uri, window.path_wav, start, window.duration_s))
    return pd.DataFrame(regions, columns=["uri", "path_wav", "start_s", "end_s"])


def group_events(events: pd.DataFrame) -> dict:
    """
    Group the events by window.

    Arguments:
        events: uri, start_s, end_s.

    Returns:
        {uri: array of (start_s, end_s)}.

    Example:
        >>> group_events(events)["SetRef-000001"]
        array([[10.85, 12.86]])
    """
    return {
        uri: rows[["start_s", "end_s"]].to_numpy(dtype=float)
        for uri, rows in events.groupby("uri")
    }


def label_steps(
    events: np.ndarray | None, start_s: float, step_s: float, count: int
) -> np.ndarray:
    """
    Label time steps: 1 where events cover at least half of the step.

    Arguments:
        events: (start, end) rows in s, or None.
        start_s: start of the first step (s).
        step_s: step length (s).
        count: number of steps.

    Returns:
        float32 array of 0 and 1.

    Example:
        >>> label_steps(np.array([[0.3, 0.7]]), 0.0, 0.16, 6)
        array([0., 0., 1., 1., 0., 0.], dtype=float32)
    """
    covered = np.zeros(count)
    if events is None:
        return covered.astype(np.float32)
    edges = start_s + step_s * np.arange(count + 1)
    for start_event, end_event in events:
        overlap = np.minimum(edges[1:], end_event) - np.maximum(edges[:-1], start_event)
        covered += np.clip(overlap, 0.0, None)
    return (covered >= step_s / 2).astype(np.float32)


def list_chunks(regions: pd.DataFrame, chunk_s: float, hop_s: float) -> pd.DataFrame:
    """
    Lay chunks over each region every hop_s until the region is covered.

    Arguments:
        regions: uri, path_wav, start_s, end_s.
        chunk_s: chunk length (s).
        hop_s: distance between chunk starts (s).

    Returns:
        One row per chunk: uri, path_wav, start_s (chunk start), end_s (region end).

    Example:
        >>> list_chunks(regions.head(1), 5.12, 2.56)["start_s"].round(2).tolist()
        [0.0, 2.56, 5.12, 7.68, 10.24, 12.8, 15.36]
    """
    chunks = []
    for region in regions.itertuples():
        count = math.ceil((region.end_s - region.start_s - (chunk_s - hop_s)) / hop_s)
        for place in range(max(count, 1)):
            start_s = region.start_s + place * hop_s
            chunks.append((region.uri, region.path_wav, start_s, region.end_s))
    return pd.DataFrame(chunks, columns=["uri", "path_wav", "start_s", "end_s"])


class DetectorData:
    """
    The tables, folds and loaders of one detector.

    Make it with `DetectorData(config, "Set24")`. `split(fold)` gives the
    windows of each part and `loader(fold, part)` a DataLoader of 5.12 s chunks
    with frame labels: random chunks for train, chunks laid end to end for
    validation, and chunks every detect.hop_s for test. Replace `events`
    (label shift) before making a loader to train on moved labels.
    """

    def __init__(
        self, config: dict, model: str, release: Release | None = None
    ) -> None:
        self.config = config
        self.model = model
        self.release = release or Release(config)
        tables = build_tables(self.release, model, config)
        self.windows = tables["windows"]
        self.events = tables["events"]
        self.gaps = tables["gaps"]
        self.events_all = tables["events_all"]
        self.steps = config["train"]["chunk_frames"] // config["sslam"]["patch"]
        self.chunk_s = self.steps * config["sslam"]["step_s"]

    def split(self, fold: int) -> dict:
        """
        Split the windows for one test fold.

        Arguments:
            fold: the test fold.

        Returns:
            {"train", "validation", "test"} window tables.

        Example:
            >>> {k: len(v) for k, v in data.split(1).items()}["test"]
            1018
        """
        return split_folds(self.windows, fold, self.config["folds"]["count"])

    def list_parts(self, fold: int, part: str) -> pd.DataFrame:
        """
        Give the chunks of one part; for train, the regions chunks are drawn from.

        Arguments:
            fold: the test fold.
            part: train, validation or test.

        Returns:
            Rows of uri, path_wav, start_s, end_s.

        Example:
            >>> data.list_parts(1, "test")["start_s"].iloc[1]
            2.56
        """
        windows = self.split(fold)[part]
        if part == "test":
            regions = list_regions(windows, self.gaps[:0])
            return list_chunks(regions, self.chunk_s, self.config["detect"]["hop_s"])
        regions = list_regions(windows, self.gaps)
        if part == "validation":
            return list_chunks(regions, self.chunk_s, self.chunk_s)
        return regions

    def loader(self, fold: int, part: str, workers: int | None = None) -> DataLoader:
        """
        Make the DataLoader of one part.

        Arguments:
            fold: the test fold.
            part: train, validation or test.
            workers: loader processes; None takes train.workers.

        Returns:
            A DataLoader of (mel, labels, mask, index).

        Example:
            >>> next(iter(data.loader(1, "train")))[0].shape
            torch.Size([48, 1, 512, 128])
        """
        from dataset import ChunkSet

        train = self.config["train"]
        table = self.list_parts(fold, part)
        count_random = 0
        if part == "train":
            lengths = table["end_s"] - table["start_s"]
            count_random = int(lengths.sum() / self.chunk_s)
            table = table[lengths >= self.chunk_s]
        chunk_set = ChunkSet(
            table,
            group_events(self.events),
            self.config["sslam"],
            train["chunk_frames"],
            count_random,
        )
        return DataLoader(
            chunk_set,
            batch_size=train["batch"] if part == "train" else train["batch"] * 2,
            num_workers=train["workers"] if workers is None else workers,
            drop_last=part == "train",
        )


def count_animals(
    windows: pd.DataFrame, events: pd.DataFrame, levels: pd.Series
) -> pd.DataFrame:
    """
    Sum the totals of each animal that the fold search evens.

    Arguments:
        windows: windows with id, trial, animal, kind_source, duration_s.
        events: eructations with window.
        levels: dB of each window, by id.

    Returns:
        One row per animal: trial, animal and the columns of MEASURES.

    Example:
        >>> count_animals(windows, events, levels)["events"].sum()
        4892
    """
    is_with = windows["kind_source"] == "with"
    counts = windows["id"].map(events.groupby("window").size()).fillna(0)
    level = windows["id"].map(levels)
    median = level.groupby(windows["trial"]).transform("median")
    duration = windows["duration_s"]
    table = windows[["trial", "animal"]].assign(
        windows_with=is_with.astype(int),
        events=counts.where(is_with, 0),
        seconds_with=duration.where(is_with, 0.0),
        seconds_without=duration.where(~is_with, 0.0),
        seconds_loud=duration.where(level > median, 0.0),
        level_seconds=level * duration,
        seconds_all=duration,
    )
    return table.groupby(["trial", "animal"])[MEASURES].sum().reset_index()


def search_folds(table_animal: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Search folds: split each trial evenly, then match the groups of the trials.

    Arguments:
        table_animal: one row per animal with trial and MEASURES.
        config: the settings (folds.count, folds.search).

    Returns:
        table_animal with fold.

    Example:
        >>> search_folds(table_animal, config)["fold"].value_counts().tolist()
        [7, 7, 7, 7, 7, 7]
    """
    search, count = config["folds"]["search"], config["folds"]["count"]
    scale_db = search["level_scale_db"]
    rng = np.random.default_rng(search["seed"])
    table = table_animal.sort_values(["trial", "animal"], ignore_index=True)
    table["fold"] = 0
    totals = np.zeros((count, len(MEASURES)))
    for trial in sorted(table["trial"].unique()):
        is_trial = (table["trial"] == trial).to_numpy()
        values = table.loc[is_trial, MEASURES].to_numpy(dtype=float)
        groups = search_split(values, count, search["restarts"], scale_db, rng)
        sums = np.array([values[groups == i].sum(axis=0) for i in range(count)])
        order = match_groups(totals, sums, scale_db)
        table.loc[is_trial, "fold"] = order[groups] + 1
        totals[order] += sums
    return table


def search_split(
    values: np.ndarray,
    count: int,
    restarts: int,
    scale_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Split rows into groups with even sums, by restarts of pairwise swaps.

    Arguments:
        values: animals by MEASURES.
        count: number of groups.
        restarts: random starts.
        scale_db: level difference that weighs like a 100% difference.
        rng: random generator.

    Returns:
        The group (0 to count - 1) of each row; the sizes of the groups differ
        by one at most.

    Example:
        >>> search_split(np.ones((12, 7)), 6, 2, 20.0, np.random.default_rng(0)).shape
        (12,)
    """
    if len(values) < count:
        raise ValueError(f"{len(values)} animals do not fill {count} folds")
    start = np.sort(np.arange(len(values)) % count)
    pairs = list(itertools.combinations(range(len(values)), 2))
    best, score_best = start, np.inf
    for _ in range(restarts):
        groups = rng.permutation(start)
        sums = np.array([values[groups == i].sum(axis=0) for i in range(count)])
        score = measure_uneven(sums, scale_db)
        is_improved = True
        while is_improved:
            is_improved = False
            for one, other in pairs:
                if groups[one] == groups[other]:
                    continue
                sums_trial = sums.copy()
                shift = values[other] - values[one]
                sums_trial[groups[one]] += shift
                sums_trial[groups[other]] -= shift
                score_trial = measure_uneven(sums_trial, scale_db)
                if score_trial < score - 1e-12:
                    groups[one], groups[other] = groups[other], groups[one]
                    sums, score, is_improved = sums_trial, score_trial, True
        if score < score_best:
            best, score_best = groups.copy(), score
    return best


def match_groups(totals: np.ndarray, sums: np.ndarray, scale_db: float) -> np.ndarray:
    """
    Order the groups of one trial so the fold totals stay even.

    Arguments:
        totals: folds by MEASURES, what the folds hold so far.
        sums: groups by MEASURES, what each group adds.
        scale_db: see measure_uneven.

    Returns:
        The fold index of each group; every order is tried.

    Example:
        >>> match_groups(np.zeros((6, 7)), np.ones((6, 7)), 20.0)
        array([0, 1, 2, 3, 4, 5])
    """
    count = len(sums)
    if not totals.any():
        return np.arange(count)
    orders = [np.array(order) for order in itertools.permutations(range(count))]
    scores = []
    for order in orders:
        combined = totals.copy()
        combined[order] += sums
        scores.append(measure_uneven(combined, scale_db))
    return orders[int(np.argmin(scores))]


def measure_uneven(sums: np.ndarray, scale_db: float) -> float:
    """
    Score how far fold sums are from even.

    Arguments:
        sums: folds by MEASURES; the last two columns give the mean level.
        scale_db: level difference that weighs like a 100% difference.

    Returns:
        Sum of squared relative distances from the mean, plus the level term.

    Example:
        >>> measure_uneven(np.array([[10.0, -120.0, 2.0], [10.0, -120.0, 2.0]]), 20.0)
        0.0
    """
    totals = sums[:, :-2]
    mean = totals.mean(axis=0)
    uneven = (((totals - mean) / mean) ** 2).sum()
    level = sums[:, -2] / sums[:, -1]
    level_all = sums[:, -2].sum() / sums[:, -1].sum()
    return float(uneven + (((level - level_all) / scale_db) ** 2).sum())


if __name__ == "__main__":
    main()
