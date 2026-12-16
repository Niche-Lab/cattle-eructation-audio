"""
Run a trained detector over whole sound files and write its detections.

Before running:
    A checkpoint from train.py (checkpoints/best.pt) and your own WAV or FLAC
    files. The one-hour recordings of the two trials are not part of the
    release; Infer24 and Infer26 hold the detections made on them.

Goal:
    One row per detection in the columns of Infer24 and Infer26.

Outcome:
    --out, the columns of the release without audio; window names the sound
    file and event is in s from the start of that file:
                 id trial animal sex time_realworld            type window  \
    0  Infer-000001                             NaT  burp_inference    rec
    1  Infer-000002                             NaT  burp_inference    rec
    2  Infer-000003                             NaT  burp_inference    rec
                  event  confidence_score
    0  [258.08, 258.56]            0.7377
    1  [447.04, 447.68]            0.9597
    2   [544.8, 545.28]            0.6769
    With --recordings also one row per sound file: window, duration_s,
    detections.

Example:
    $ python inference.py \
        --config config.yaml \
        --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt \
        --audio recordings/ \
        --out detections.parquet
    2 recordings, 2 detections
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

from dataloader import COLUMNS_RELEASE, TYPE_DETECTION, load_config, place_detections
from evaluate import detect_events
from model import FrameDetector, compute_mel

SUFFIXES_AUDIO = {".wav", ".flac"}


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
        help="detections in the Infer24/Infer26 columns",
    )
    p.add_argument(
        "--recordings", "-r", type=Path,
        default=None,
        help="optional table of the sound files: window, duration_s, detections",
    )
    p.add_argument(
        "--clock", "-t", type=Path,
        default=None,
        help="optional CSV with window (a sound file name) and time_start",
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
    Detect eructations in every sound file and write the tables.

    Example:
        $ python inference.py \
            --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt \
            --audio recording.wav
        1 recordings, 1 detections
    """
    args = parse_args()
    config = load_config(args.config)
    detector = load_detector(args.checkpoint, config, args.device)
    paths = list_recordings(args.audio)
    rows, recordings = [], []
    for path in paths:
        probabilities, duration_s = predict_recording(
            detector, path, config, args.device
        )
        step_s = config["sslam"]["step_s"]
        spans, scores = detect_events(
            probabilities, step_s / 2, step_s, duration_s, config["detect"]
        )
        rows += [(path.stem, a, b, s) for (a, b), s in zip(spans, scores)]
        recordings.append((path.stem, duration_s, len(spans)))
    table = format_detections(rows, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    if args.recordings:
        columns = ["window", "duration_s", "detections"]
        pd.DataFrame(recordings, columns=columns).to_parquet(
            args.recordings, index=False
        )
    print(f"{len(paths)} recordings, {len(table)} detections")


def load_detector(path_checkpoint: Path, config: dict, device: str) -> FrameDetector:
    """
    Build the detector and load a trained checkpoint.

    Arguments:
        path_checkpoint: checkpoints/best.pt.
        config: the settings.
        device: torch device.

    Returns:
        The detector in eval mode.

    Example:
        >>> load_detector(Path("runs/SetAll/p0/f1/checkpoints/best.pt"), config, "cuda").training
        False
    """
    detector = FrameDetector(config["sslam"])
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


def format_detections(rows: list, args: argparse.Namespace) -> pd.DataFrame:
    """
    Put the detections in the columns of the Infer files.

    Arguments:
        rows: (sound file name, start_s, end_s, score) per detection, with
            start_s and end_s in s from the start of the sound file.
        args: the options (trial, animal, sex, clock).

    Returns:
        One row per detection, numbered from 1, in the columns of
        COLUMNS_RELEASE; dataloader.place_detections fills window and event.
        time_realworld is the clock time at the start of the detection when
        --clock gives the start of its sound file, else null.

    Example:
        >>> format_detections([("rec", 1.0, 1.6, 0.97)], args).iloc[0].tolist()[4:]
        [NaT, 'burp_inference', 'rec', [1.0, 1.6], 0.97]
    """
    table = pd.DataFrame(rows, columns=["sound", "start_s", "end_s", "score"])
    starts = pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns]")
    if args.clock:
        clock = pd.read_csv(args.clock, parse_dates=["time_start"])
        mapping = dict(zip(clock["window"], clock["time_start"]))
        starts = table["sound"].map(mapping)
    offsets = pd.to_timedelta(table["start_s"], unit="s")
    cells = {
        "id": [f"Infer-{n:06d}" for n in range(1, len(table) + 1)],
        "trial": args.trial,
        "animal": args.animal,
        "sex": args.sex,
        "time_realworld": (starts + offsets).dt.round("10ms"),
        "type": TYPE_DETECTION,
        "confidence_score": table["score"].astype("float64").round(4),
    }
    cells |= place_detections(table["sound"], table["start_s"], table["end_s"])
    return pd.DataFrame(cells)[COLUMNS_RELEASE]


if __name__ == "__main__":
    main()
