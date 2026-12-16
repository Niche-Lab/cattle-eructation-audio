"""
Run a trained detector over whole sound files and write the windows around its detections.

Before running:
    A checkpoint from train.py (checkpoints/best.pt) and your own WAV or FLAC
    files. The one-hour recordings of the two trials are not part of the
    release; Infer24 and Infer26 hold the windows cut around the detections
    made on them, and Recordings lists the recordings. --clock is a CSV with
    the clock time at the start of each sound file, named without its
    extension:
      sound           time_start
    0   rec  2026-06-03 10:00:00

Goal:
    One row per window in the columns of Infer24 and Infer26. Each detection
    is put at the center of detect.window_s (20 s) of its sound file; a span
    that would leave the file is moved inside it, and spans that overlap or
    touch are merged into one window, which is then longer.

Outcome:
    --out, the columns of Infer24 and Infer26. time_realworld is the clock
    time at the start of the window, event lists the onset and offset of each
    detection in s from the start of the window, confidence_score the highest
    step probability of each detection, and audio is the FLAC of the window,
    8 kHz mono, 16-bit:
                 id trial animal sex time_realworld  \
    0  Infer-000001                             NaT
    1  Infer-000002                             NaT
    2  Infer-000003                             NaT
                                 event  confidence_score  \
    0                  [[9.76, 10.24]]          [0.7377]
    1  [[9.68, 10.32], [15.12, 15.76]]  [0.9597, 0.8012]
    2                  [[9.76, 10.24]]          [0.6769]
                                                   audio
    0  {'bytes': b'fLaC...', 'path': 'Infer-000001.flac'}
    1  {'bytes': b'fLaC...', 'path': 'Infer-000002.flac'}
    2  {'bytes': b'fLaC...', 'path': 'Infer-000003.flac'}
    With --recordings also one row per sound file in the columns of
    Recordings (id, trial, animal, sex, time_realworld, duration_s) and sound,
    the name of the file. With --places also one row per window with the
    place of the window in its sound file: id, sound, start_s, end_s.

Example:
    $ python inference.py \
        --config config.yaml \
        --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt \
        --audio recordings/ \
        --out detections.parquet
    2 recordings, 2 windows, 3 detections
"""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

from dataloader import (
    COLUMNS_INFER,
    COLUMNS_RECORDING,
    load_config,
    pack_events,
)
from evaluate import detect_events
from model import FrameDetector, compute_mel

SUFFIXES_AUDIO = {".wav", ".flac"}
# a window as cut_windows gives it: its sound file, its span in that file (s),
# and its event, confidence_score and FLAC bytes
COLUMNS_CUT = ["sound", "start_s", "end_s", "event", "confidence_score", "audio"]
# the table of --places: where each window lies in its sound file
COLUMNS_PLACE = ["id", "sound", "start_s", "end_s"]
# the Arrow types of the Infer files, so that a table without rows has them too
SCHEMA_INFER = pa.schema(
    [
        ("id", pa.string()),
        ("trial", pa.string()),
        ("animal", pa.string()),
        ("sex", pa.string()),
        ("time_realworld", pa.timestamp("ns")),
        ("event", pa.list_(pa.list_(pa.float64()))),
        ("confidence_score", pa.list_(pa.float64())),
        ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ]
)
# the sound of a window is written as whole numbers of 16 bits
LEVEL_MIN, LEVEL_MAX = -32768, 32767


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--config", "-c", type=Path,
        default=Path("config.yaml"),
        help="settings file",
    )
    p.add_argument(
        "--checkpoint", "-k", type=Path,
        required=True,
        help="checkpoints/best.pt of a run",
    )
    p.add_argument(
        "--audio", "-a", type=Path,
        required=True,
        help="a WAV or FLAC file, or a folder of them",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=Path("detections.parquet"),
        help="windows around the detections, in the Infer24/Infer26 columns",
    )
    p.add_argument(
        "--recordings", "-r", type=Path,
        default=None,
        help="optional table of the sound files, in the Recordings columns and sound",
    )
    p.add_argument(
        "--places", "-p", type=Path,
        default=None,
        help="optional table of the windows: id, sound, start_s, end_s",
    )
    p.add_argument(
        "--clock", "-t", type=Path,
        default=None,
        help="optional CSV with sound (a sound file name) and time_start",
    )
    p.add_argument(
        "--trial", "-g", type=str,
        default="",
        help="value of the trial column",
    )
    p.add_argument(
        "--animal", "-m", type=str,
        default="",
        help="value of the animal column",
    )
    p.add_argument(
        "--sex", "-x", type=str,
        default="",
        help="value of the sex column",
    )
    p.add_argument(
        "--device", "-d", type=str,
        default="cuda",
        help="torch device",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Detect eructations in every sound file, cut the windows, and write the tables.

    Example:
        $ python inference.py \
            --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt \
            --audio recording.wav
        1 recordings, 1 windows, 1 detections
    """
    args = parse_args()
    config = load_config(args.config)
    detector = load_detector(args.checkpoint, config, args.device)
    paths = list_recordings(args.audio)
    rows, lengths = [], []
    for path in paths:
        found, duration_s = detect_windows(detector, path, config, args.device)
        rows += found
        lengths.append((path.stem, duration_s))
    windows = pd.DataFrame(rows, columns=COLUMNS_CUT)
    table = format_windows(windows, args)
    write_windows(table, args.out)
    if args.recordings:
        format_recordings(lengths, args).to_parquet(args.recordings, index=False)
    if args.places:
        list_places(windows, table).to_parquet(args.places, index=False)
    count = int(table["event"].str.len().sum())
    print(f"{len(paths)} recordings, {len(table)} windows, {count} detections")


def load_detector(
    path_checkpoint: Path, config: dict, device: str, rate_drop_path: float = 0.0
) -> FrameDetector:
    """
    Build the detector and load a trained checkpoint.

    Arguments:
        path_checkpoint: checkpoints/best.pt.
        config: the settings.
        device: torch device.
        rate_drop_path: share of the layers dropped at random in training;
            0 for a detector that only predicts, train.drop_path for one that
            a training starts from.

    Returns:
        The detector in eval mode.

    Example:
        >>> load_detector(Path("runs/SetAll/p0/f1/checkpoints/best.pt"), config, "cuda").training
        False
    """
    detector = FrameDetector(config["sslam"], rate_drop_path)
    state = torch.load(path_checkpoint, map_location="cpu", weights_only=True)
    detector.load_state_dict(state)
    return detector.eval().to(device)


def list_recordings(path_audio: Path) -> list:
    """
    List the sound files of a file or a folder.

    Arguments:
        path_audio: a sound file or a folder.

    Returns:
        Sorted paths of WAV and FLAC files.

    Example:
        >>> list_recordings(Path("recordings"))[:1]
        [PosixPath('recordings/recording.wav')]
    """
    if path_audio.is_file():
        return [path_audio]
    return sorted(
        p for p in path_audio.rglob("*") if p.suffix.lower() in SUFFIXES_AUDIO
    )


def detect_windows(
    detector: FrameDetector, path_audio: Path, config: dict, device: str
) -> tuple:
    """
    Detect the eructations of one sound file and cut the windows around them.

    Arguments:
        detector: the trained detector.
        path_audio: the sound file.
        config: the settings (sslam, detect, data.rate).
        device: torch device.

    Returns:
        (windows, duration_s): the rows of cut_windows, one dict per window,
        and the length of the sound file (s).

    Example:
        >>> windows, duration_s = detect_windows(detector, Path("rec.wav"), config, "cuda")
        >>> len(windows), duration_s
        (2, 3600.0)
    """
    probabilities, duration_s = predict_recording(detector, path_audio, config, device)
    step_s = config["sslam"]["step_s"]
    spans, scores = detect_events(
        probabilities, step_s / 2, step_s, duration_s, config["detect"]
    )
    return cut_windows(path_audio, spans, scores, duration_s, config), duration_s


def predict_recording(
    detector: FrameDetector, path_audio: Path, config: dict, device: str
) -> tuple:
    """
    Give the probability of each 160 ms step of one sound file.

    Arguments:
        detector: the trained detector.
        path_audio: the sound file, or its bytes in a file object.
        config: the settings.
        device: torch device.

    Returns:
        (probabilities, duration in s); chunks every detect.hop_s are averaged.

    Example:
        >>> predict_recording(detector, path, config, "cuda")[0].shape
        (22500,)
    """
    sslam, train = config["sslam"], config["train"]
    rate, frames = sslam["rate"], train["chunk_frames"]
    steps = frames // sslam["patch"]
    count_samples = int(steps * sslam["step_s"] * rate)
    samples, rate_file = sf.read(path_audio, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.mean(axis=1))
    if rate_file != rate:
        audio = torchaudio.functional.resample(audio, rate_file, rate)
    duration_s = len(audio) / rate
    starts = np.arange(0.0, duration_s, config["detect"]["hop_s"])
    count = int(np.ceil(duration_s / sslam["step_s"]))
    sums, counts = np.zeros(count + steps), np.zeros(count + steps)
    is_cuda = device.startswith("cuda")
    for first in range(0, len(starts), train["batch"] * 4):
        batch = starts[first : first + train["batch"] * 4]
        mels = []
        for start_s in batch:
            begin = int(round(start_s * rate))
            part = audio[begin : begin + count_samples]
            part = torch.nn.functional.pad(part, (0, count_samples - len(part)))
            mels.append(compute_mel(part, frames, sslam))
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.float16, enabled=is_cuda),
        ):
            values = (
                torch.sigmoid(detector(torch.stack(mels).to(device)).float())
                .cpu()
                .numpy()
            )
        for start_s, row in zip(batch, values):
            place = int(round(start_s / sslam["step_s"]))
            sums[place : place + steps] += row
            counts[place : place + steps] += 1
    return sums[:count] / np.maximum(counts[:count], 1), duration_s


def cut_windows(
    path_audio: Path,
    spans: np.ndarray,
    scores: np.ndarray,
    duration_s: float,
    config: dict,
) -> list:
    """
    Cut the windows of one sound file around its detections.

    Arguments:
        path_audio: the sound file.
        spans: (n, 2) onset and offset of each detection, in order of onset
            (s from the start of the sound file).
        scores: the highest step probability of each detection.
        duration_s: length of the sound file (s).
        config: the settings (detect.window_s, data.rate).

    Returns:
        One dict per window, in the keys of COLUMNS_CUT: sound (the name of
        the sound file without its extension), start_s and end_s (the span of
        the window in the sound file, from merge_spans), event (the
        detections of the window, from dataloader.pack_events), confidence_score
        (one value per detection, rounded to 4 decimals) and audio (the FLAC
        bytes of the window, from encode_windows).

    Example:
        >>> spans, scores = np.array([[258.08, 258.56]]), np.array([0.7377])
        >>> window = cut_windows(Path("rec.wav"), spans, scores, 3600.0, config)[0]
        >>> {name: window[name] for name in COLUMNS_CUT[:5]}
        {'sound': 'rec', 'start_s': 248.32, 'end_s': 268.32,
        'event': [[9.76, 10.24]], 'confidence_score': [0.7377]}
    """
    rate = config["data"]["rate"]
    starts, ends = spans[:, 0], spans[:, 1]
    merged = merge_spans(starts, ends, duration_s, config["detect"]["window_s"], rate)
    places = [(start_s, end_s) for start_s, end_s, _ in merged]
    sounds = encode_windows(path_audio, places, rate)
    windows = []
    for (start_s, end_s, members), sound in zip(merged, sounds):
        windows.append(
            {
                "sound": Path(path_audio).stem,
                "start_s": start_s,
                "end_s": end_s,
                "event": pack_events(starts[members], ends[members], start_s),
                "confidence_score": [round(float(s), 4) for s in scores[members]],
                "audio": sound,
            }
        )
    return windows


def merge_spans(
    starts: np.ndarray,
    ends: np.ndarray,
    duration_s: float,
    length_s: float,
    rate: int,
) -> list:
    """
    Put each detection of one sound file at the center of a span and merge the overlaps.

    Arguments:
        starts: the onset of each detection, in order (s from the start of
            the sound file).
        ends: the offset of each detection.
        duration_s: the length of the sound file (s).
        length_s: the length of the span around one detection (s).
        rate: the spans are rounded to whole samples at this rate (Hz).

    Returns:
        One (start, end, members) per window: its span in the sound file and
        the positions of its detections. A span that would leave the sound
        file is moved inside it, and a sound file shorter than the span gives
        the whole file; spans that overlap or touch become one window, which
        is then longer than the span. This is the rule that made the windows
        of Infer24 and Infer26.

    Example:
        >>> merge_spans(np.array([100.0, 105.0, 200.0]), np.array([101.0, 106.0, 201.0]), 3600.0, 20.0, 8000)
        [(90.5, 115.5, [0, 1]), (190.5, 210.5, [2])]
    """
    centers = (starts + ends) / 2
    lefts = np.clip(centers - length_s / 2, 0.0, None)
    rights = np.minimum(lefts + length_s, duration_s)
    lefts = np.clip(rights - length_s, 0.0, None)
    lefts = np.round(lefts * rate) / rate
    rights = np.round(rights * rate) / rate
    windows = []
    for index in range(len(starts)):
        if windows and lefts[index] <= windows[-1][1]:
            left, right, members = windows[-1]
            windows[-1] = (left, max(right, rights[index]), [*members, index])
        else:
            windows.append((lefts[index], rights[index], [index]))
    return [(float(left), float(right), members) for left, right, members in windows]


def encode_windows(path_audio: Path, spans: list, rate: int) -> list:
    """
    Read windows of one sound file and encode each as FLAC.

    Arguments:
        path_audio: the sound file.
        spans: the (start, end) of each window (s from the start of the file).
        rate: the sample rate of the windows (Hz).

    Returns:
        The FLAC bytes of each window, mono and 16-bit at the rate. A sound
        file of one channel at that rate keeps its samples; a file of more
        channels is averaged over the channels, and one at another rate is
        resampled.

    Example:
        >>> sounds = encode_windows(Path("rec.wav"), [(248.32, 268.32)], 8000)
        >>> sf.info(io.BytesIO(sounds[0])).frames
        160000
    """
    sounds = []
    with sf.SoundFile(path_audio) as source:
        rate_file = source.samplerate
        for start_s, end_s in spans:
            source.seek(round(start_s * rate_file))
            count = round((end_s - start_s) * rate_file)
            samples = source.read(count, dtype="int16", always_2d=True)
            if samples.shape[1] > 1 or rate_file != rate:
                level = samples.mean(axis=1)
                if rate_file != rate:
                    level = resample_poly(level, rate, rate_file)
                level = np.clip(np.round(level), LEVEL_MIN, LEVEL_MAX)
                samples = level.astype("int16")
            buffer = io.BytesIO()
            sf.write(buffer, samples, rate, format="FLAC", subtype="PCM_16")
            sounds.append(buffer.getvalue())
    return sounds


def format_windows(windows: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """
    Put the windows in the columns of the Infer files.

    Arguments:
        windows: one row per window in the columns of COLUMNS_CUT, the rows of
            cut_windows of every sound file.
        args: the options (trial, animal, sex, clock).

    Returns:
        One row per window, numbered from 1, in the columns of COLUMNS_INFER.
        time_realworld is the clock time at the start of the window, rounded
        to 10 ms, when --clock gives the start of its sound file, else null.
        The path of audio is the id with .flac.

    Example:
        >>> windows[COLUMNS_CUT[:5]].head(3)
          sound  start_s  end_s                            event  confidence_score
        0   rec   248.32 268.32                  [[9.76, 10.24]]          [0.7377]
        1   rec   437.36 462.88  [[9.68, 10.32], [15.12, 15.76]]  [0.9597, 0.8012]
        2   rec   535.04 555.04                  [[9.76, 10.24]]          [0.6769]
        >>> format_windows(windows, args)[["id", "time_realworld", "event"]].head(3)
                     id time_realworld                            event
        0  Infer-000001            NaT                  [[9.76, 10.24]]
        1  Infer-000002            NaT  [[9.68, 10.32], [15.12, 15.76]]
        2  Infer-000003            NaT                  [[9.76, 10.24]]
    """
    ids = [f"Infer-{number:06d}" for number in range(1, len(windows) + 1)]
    starts = pd.to_datetime(windows["sound"].map(read_clock(args.clock)))
    offsets = pd.to_timedelta(windows["start_s"].astype(float), unit="s")
    cells = {
        "id": ids,
        "trial": args.trial,
        "animal": args.animal,
        "sex": args.sex,
        "time_realworld": (starts + offsets).dt.round("10ms"),
        "event": windows["event"],
        "confidence_score": windows["confidence_score"],
        "audio": [
            {"bytes": sound, "path": f"{name}.flac"}
            for sound, name in zip(windows["audio"], ids)
        ],
    }
    return pd.DataFrame(cells)[COLUMNS_INFER]


def read_clock(path_clock: Path | None) -> dict:
    """
    Read the clock time at the start of each sound file.

    Arguments:
        path_clock: CSV with sound (the name of a sound file without its
            extension) and time_start; None gives no clock time.

    Returns:
        {sound: Timestamp}.

    Example:
        >>> read_clock(Path("clock.csv"))
        {'rec': Timestamp('2026-06-03 10:00:00')}
    """
    if not path_clock:
        return {}
    clock = pd.read_csv(path_clock, parse_dates=["time_start"])
    return dict(zip(clock["sound"].astype(str), clock["time_start"]))


def write_windows(table: pd.DataFrame, path_out: Path) -> None:
    """
    Write the windows as a Parquet file with the types of the Infer files.

    Arguments:
        table: the rows of format_windows.
        path_out: the file to write; its folder is made.

    Example:
        >>> write_windows(table, Path("detections.parquet"))
    """
    path_out.parent.mkdir(parents=True, exist_ok=True)
    cells = {name: table[name].tolist() for name in SCHEMA_INFER.names}
    clocks = cells["time_realworld"]
    cells["time_realworld"] = [None if pd.isna(clock) else clock for clock in clocks]
    pq.write_table(pa.Table.from_pydict(cells, schema=SCHEMA_INFER), path_out)


def format_recordings(lengths: list, args: argparse.Namespace) -> pd.DataFrame:
    """
    Put the sound files in the columns of Recordings.

    Arguments:
        lengths: (sound file name, length in s) of each sound file.
        args: the options (trial, animal, sex, clock).

    Returns:
        One row per sound file, numbered from 1, in the columns of
        COLUMNS_RECORDING and sound, the name of the file. time_realworld is
        the clock time at the start of the file when --clock gives it, else
        null. figure_4.average_hours takes these rows as its recordings.

    Example:
        >>> format_recordings([("rec", 3600.0)], args)
                         id trial animal sex time_realworld  duration_s sound
        0  Recording-000001                             NaT      3600.0   rec
    """
    table = pd.DataFrame(lengths, columns=["sound", "duration_s"])
    starts = pd.to_datetime(table["sound"].map(read_clock(args.clock)))
    cells = {
        "id": [f"Recording-{number:06d}" for number in range(1, len(table) + 1)],
        "trial": args.trial,
        "animal": args.animal,
        "sex": args.sex,
        "time_realworld": starts.dt.round("10ms"),
        "duration_s": table["duration_s"].astype(float).round(2),
        "sound": table["sound"],
    }
    return pd.DataFrame(cells)[[*COLUMNS_RECORDING, "sound"]]


def list_places(windows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """
    Give the place of each window in its sound file, which the Infer columns do not hold.

    Arguments:
        windows: one row per window with sound, start_s and end_s.
        table: the same windows from format_windows, with id.

    Returns:
        One row per window: id, sound (the name of its sound file) and
        start_s and end_s (its span in that file, s).

    Example:
        >>> list_places(windows, table).head(3)
                     id sound  start_s   end_s
        0  Infer-000001   rec   248.32  268.32
        1  Infer-000002   rec   437.36  462.88
        2  Infer-000003   rec   535.04  555.04
    """
    return windows.assign(id=table["id"].to_numpy())[COLUMNS_PLACE]


if __name__ == "__main__":
    main()
