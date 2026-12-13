"""
Run a trained detector over whole recordings and write its detections.

Before running:
    A checkpoint from train.py (checkpoints/best.pt) and WAV or FLAC recordings.

Goal:
    One row per detection in the columns of Infer24 and Infer26.

Outcome:
    --out: id, trial, animal, sex, recording, time_realworld, type, event,
    confidence_score; with --recordings also one row per recording.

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

from dataloader import load_config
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
        help="a WAV or FLAC recording, or a folder of them",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=Path("detections.parquet"),
        help="detections in the Infer24/Infer26 columns",
    )
    p.add_argument(
        "--recordings", "-r", type=Path,
        default=None,
        help="optional table of recordings: recording, duration_s, detections",
    )
    p.add_argument(
        "--clock", "-t", type=Path,
        default=None,
        help="optional CSV with recording and time_start, for time_realworld",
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
    Detect eructations in every recording and write the tables.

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
        columns = ["recording", "duration_s", "detections"]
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
    List the recordings of a file or a folder.

    Arguments:
        path_audio: a recording or a folder.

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
    Give the probability of each 160 ms step of one recording.

    Arguments:
        detector: the trained detector.
        path_audio: the recording.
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
        rows: (recording, start_s, end_s, score) per detection.
        args: the options (trial, animal, sex, clock).

    Returns:
        One row per detection, numbered from 1.

    Example:
        >>> format_detections([("rec", 1.0, 1.6, 0.97)], args)["event"].iloc[0]
        [1.0, 1.6]
    """
    table = pd.DataFrame(rows, columns=["recording", "start_s", "end_s", "score"])
    starts = pd.Series(pd.NaT, index=table.index, dtype="datetime64[ns]")
    if args.clock:
        clock = pd.read_csv(args.clock, parse_dates=["time_start"])
        mapping = dict(zip(clock["recording"], clock["time_start"]))
        starts = table["recording"].map(mapping)
    offsets = pd.to_timedelta(table["start_s"], unit="s")
    return pd.DataFrame(
        {
            "id": [f"Infer-{n:06d}" for n in range(1, len(table) + 1)],
            "trial": args.trial,
            "animal": args.animal,
            "sex": args.sex,
            "recording": table["recording"],
            "time_realworld": (starts + offsets).dt.round("10ms"),
            "type": "burp_inference",
            "event": [
                [round(a, 2), round(b, 2)]
                for a, b in zip(table["start_s"], table["end_s"])
            ],
            "confidence_score": table["score"].astype("float64").round(4),
        }
    )


if __name__ == "__main__":
    main()
