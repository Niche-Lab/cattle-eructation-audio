"""
Serve the eructation detector over HTTP: info, train, eval and detect.

Before running:
    The .venv has the `api` extra of pyproject.toml (fastapi, uvicorn). Every
    path in a request is a path on the machine of the server; in the Docker
    image that is a path inside the mounted data folder. An annotation file is
    a Parquet file with the columns of the release (sex, time_realworld and
    confidence_score are left out below) and, optionally, split:
                  id    trial animal          type         window  \
    0  SetRef-000001  Trial24   c2K4   window_burp  SetRef-000001
    1  SetRef-000002  Trial24   c2K4  burp_labeled  SetRef-000001
    2  SetRef-000003  Trial24   c2K4   window_burp  SetRef-000003
                event                  audio
    0    [0.0, 20.04]  {'bytes': b'fLaC...'}
    1  [10.85, 12.86]                   None
    2    [0.0, 20.79]  {'bytes': b'fLaC...'}
    A window row names itself in window and carries the sound; an eructation
    row names the window that holds it, and its event is in s from the start
    of that window. An eructation whose window is not a row of the file is
    left out. /detect reads your own sound files: the one-hour recordings of
    the two trials are not part of the release.
    Environment: ERUCTATION_WEIGHTS names a local file that stands for
    Model_SetAll in place of the download, ERUCTATION_CONFIG another settings
    file, ERUCTATION_DEVICE the torch device (default cuda when there is one).
    ERUCTATION_DATA names the data folder: when it is set, a request path
    outside that folder is refused; the Docker image sets it to /data. The API
    has no login, so serve it to your own machine only.

Goal:
    Four endpoints over the functions of train.py, evaluate.py and inference.py.

Outcome:
    GET /info, POST /train, POST /eval and POST /detect answer in JSON. /detect
    gives one row per detection in the columns of Infer24 and Infer26; window
    names the sound file and event is in s from the start of that file:
                 id trial animal sex time_realworld            type window  \
    0  Infer-000001                             NaT  burp_inference    rec
    1  Infer-000002                             NaT  burp_inference    rec
    2  Infer-000003                             NaT  burp_inference    rec
                  event  confidence_score
    0  [258.08, 258.56]            0.7377
    1  [447.04, 447.68]            0.9597
    2   [544.8, 545.28]            0.6769

Example:
    $ python api.py \
        --port 8000
    $ curl -s localhost:8000/info
    {"version":"0.1.0","weights":"Model_SetAll","label_sets":["SetRef","Set24",
    "Set26"],"sound":{...},"chunk_s":5.12,"step_s":0.16,"conf":0.5}
"""

import argparse
import io
import json
import os
import re
import shutil
import threading
import tomllib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dataloader import (
    COLUMNS_LABEL,
    TYPES_WINDOW,
    DetectorData,
    Release,
    group_events,
    list_folds,
    load_config,
    unpack_events,
)
from evaluate import detect_events, match_windows, measure_run
from inference import (
    SUFFIXES_AUDIO,
    format_detections,
    list_recordings,
    load_detector,
    predict_recording,
)
from model import FrameDetector
from train import train_model

ROOT = Path(__file__).resolve().parent
NAME_WEIGHTS = "Model_SetAll"
# the detector of /train in config models; its label sets are the trials of the file
NAME_MODEL = "annotations"
COLUMNS_ANNOTATION = [*COLUMNS_LABEL, "audio"]
# split_folds tests on FOLD_TEST, validates on the next fold and trains on the rest
FOLD_TEST = 1
FOLDS_SPLIT = {"test": 1, "val": 2, "train": 3}
PARTS = {"train": "train", "val": "validation", "test": "test"}
PARTS_SCORED = ["val", "test"]
KINDS_WINDOW = ["with", "without"]
FOLDS_MIN = 3
FOLDS_MAX = 8
# the environment variable that names the data folder of the request paths
NAME_ROOT = "ERUCTATION_DATA"
# an id names the 16 kHz copy of its window, so it must be a plain file name
PATTERN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# loader processes pass their batches through shared memory; with the 64 MB that
# Docker gives by default the training hangs, so it then runs without them
PATH_SHARED = "/dev/shm"
BYTES_SHARED_MIN = 2**30
LOCK_MODEL = threading.Lock()

app = FastAPI(title="cattle-eructation-audio")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--host", "-a", type=str,
        default="0.0.0.0",
        help="address the server listens on",
    )
    p.add_argument(
        "--port", "-p", type=int,
        default=8000,
        help="port the server listens on",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Start the server.

    Example:
        $ python api.py \
            --port 8000
        INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
    """
    args = parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


class TrainRequest(BaseModel):
    """
    The arguments of /train.

    Make it from the JSON body: `TrainRequest(annotations="/data/Set26.parquet")`.
    `k` is the number of folds by animal when the file has no column split
    (default folds.count); `out` is the folder that receives the weights
    (default paths.runs/<file name> beside the annotation file).
    """

    model_config = ConfigDict(extra="forbid")
    annotations: Path
    k: int | None = Field(default=None, ge=FOLDS_MIN, le=FOLDS_MAX)
    out: Path | None = None


class EvalRequest(BaseModel):
    """
    The arguments of /eval.

    Make it from the JSON body: `EvalRequest(annotations="/data/SetRef.parquet")`.
    `weights` is Model_SetAll or the path of a checkpoint; `conf` is the
    threshold of a detection (default detect.onset).
    """

    model_config = ConfigDict(extra="forbid")
    weights: str = NAME_WEIGHTS
    annotations: Path
    conf: float | None = Field(default=None, gt=0.0, lt=1.0)


class DetectRequest(BaseModel):
    """
    The arguments of /detect.

    Make it from the JSON body: `DetectRequest(audio="/data/recordings")`.
    `audio` is one WAV or FLAC file or a folder of them; `out` is a Parquet
    file that also receives the rows.
    """

    model_config = ConfigDict(extra="forbid")
    weights: str = NAME_WEIGHTS
    conf: float | None = Field(default=None, gt=0.0, lt=1.0)
    audio: Path
    out: Path | None = None


@app.get("/info")
def read_info() -> dict:
    """
    Describe the detector.

    Returns:
        version, weights, label_sets (what Model_SetAll learned), sound,
        chunk_s, step_s and conf (the default threshold).

    Example:
        >>> read_info()["chunk_s"]
        5.12
    """
    config = load_settings()
    sslam = config["sslam"]
    steps = config["train"]["chunk_frames"] // sslam["patch"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return {
        "version": project["version"],
        "weights": NAME_WEIGHTS,
        "label_sets": config["models"][NAME_WEIGHTS.removeprefix("Model_")],
        "sound": {
            "formats": sorted(suffix.strip(".") for suffix in SUFFIXES_AUDIO),
            "rate_hz": sslam["rate"],
            "channels": 1,
            "note": "other sample rates are resampled, channels are averaged",
        },
        "chunk_s": round(steps * sslam["step_s"], 2),
        "step_s": sslam["step_s"],
        "conf": config["detect"]["onset"],
    }


@app.post("/train")
def train_detector(request: TrainRequest) -> dict:
    """
    Train a detector on an annotation file and score it on val and test.

    Arguments:
        request: annotations, k and out.

    Returns:
        weights (path of the checkpoint), val and test (the scores of
        score_windows), epoch_best, epochs_run and windows (count per part).

    Example:
        >>> train_detector(TrainRequest(annotations="/data/Set26.parquet"))["weights"]
        '/data/runs/Set26/checkpoints/best.pt'
    """
    config = load_settings()
    table = read_annotations(request.annotations)
    path_runs = request.annotations.parent / config["paths"]["runs"]
    path_run = check_path(request.out or path_runs / request.annotations.stem)
    count = request.k or config["folds"]["count"]
    with LOCK_MODEL:
        return fit_detector(table, count, path_run, config, pick_device())


@app.post("/eval")
def score_detector(request: EvalRequest) -> dict:
    """
    Score a detector on every window of an annotation file.

    Arguments:
        request: weights, annotations and conf.

    Returns:
        The scores of score_windows.

    Example:
        >>> score_detector(EvalRequest(annotations="/data/SetRef.parquet"))["events"]
        322
    """
    config = set_threshold(load_settings(), request.conf)
    release = build_release(read_annotations(request.annotations), config)
    device = pick_device()
    with LOCK_MODEL:
        detector = load_weights(request.weights, config, device)
        return score_windows(detector, release, release.windows, config, device)


@app.post("/detect")
def detect_eructations(request: DetectRequest) -> dict:
    """
    Detect the eructations of one sound file or of a folder of sound files.

    Arguments:
        request: weights, conf, audio and out.

    Returns:
        recordings (number of sound files read) and count (number of
        detections), out (the Parquet file, or None) and detections: one row
        per detection in the columns of Infer24, from format_detections.

    Example:
        >>> detect_eructations(DetectRequest(audio="/data/rec.wav"))["detections"][0]
        {'id': 'Infer-000001', 'trial': '', 'animal': '', 'sex': '',
        'time_realworld': None, 'type': 'burp_inference', 'window': 'rec',
        'event': [258.08, 258.56], 'confidence_score': 0.7377}
    """
    config = set_threshold(load_settings(), request.conf)
    paths = find_recordings(request.audio)
    if request.out:
        check_path(request.out)
    device, step_s = pick_device(), config["sslam"]["step_s"]
    rows = []
    with LOCK_MODEL:
        detector = load_weights(request.weights, config, device)
        for path in paths:
            probabilities, duration_s = predict_recording(
                detector, path, config, device
            )
            spans, scores = detect_events(
                probabilities, step_s / 2, step_s, duration_s, config["detect"]
            )
            rows += [(path.stem, *span, score) for span, score in zip(spans, scores)]
    blank = SimpleNamespace(trial="", animal="", sex="", clock=None)
    table = format_detections(rows, blank)
    if request.out:
        request.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(request.out, index=False)
    return {
        "recordings": len(paths),
        "count": len(table),
        "out": str(request.out) if request.out else None,
        "detections": json.loads(table.to_json(orient="records", date_format="iso")),
    }


def load_settings() -> dict:
    """
    Read the settings file: ERUCTATION_CONFIG, or config.yaml beside this file.

    Returns:
        The settings as nested dicts.

    Example:
        >>> load_settings()["detect"]["onset"]
        0.5
    """
    return load_config(
        Path(os.environ.get("ERUCTATION_CONFIG") or ROOT / "config.yaml")
    )


def pick_device() -> str:
    """
    Give the torch device: ERUCTATION_DEVICE, or cuda when there is one.

    Returns:
        cuda or cpu, or the value of the variable.

    Example:
        >>> pick_device()
        'cuda'
    """
    name_cuda = "cuda" if torch.cuda.is_available() else "cpu"
    return os.environ.get("ERUCTATION_DEVICE") or name_cuda


def set_threshold(config: dict, conf: float | None) -> dict:
    """
    Put the threshold of a request in the settings.

    Arguments:
        config: the settings.
        conf: probability above which a detection starts; None keeps detect.onset.

    Returns:
        The settings; detect.offset is lowered to conf when conf is below it.

    Example:
        >>> set_threshold(config, 0.3)["detect"]["offset"]
        0.3
    """
    if conf is not None:
        detect = config["detect"]
        detect["onset"] = conf
        detect["offset"] = min(detect["offset"], conf)
    return config


def read_annotations(path_annotation: Path) -> pd.DataFrame:
    """
    Read an annotation file and check its columns.

    Arguments:
        path_annotation: Parquet file with the columns of the release.

    Returns:
        Every row of the file. A missing file answers 404; a file without the
        columns or without a window row, or with an id that is not a plain
        file name, answers 422.

    Example:
        >>> read_annotations(Path("/data/SetRef.parquet"))[["id", "type"]].head(3)
                      id          type
        0  SetRef-000001   window_burp
        1  SetRef-000002  burp_labeled
        2  SetRef-000003   window_burp
    """
    check_path(path_annotation)
    if not path_annotation.is_file():
        raise HTTPException(404, f"annotations not found: {path_annotation}")
    try:
        table = pd.read_parquet(path_annotation)
    except Exception as error:
        raise HTTPException(422, f"annotations are not Parquet: {error}") from error
    missing = [name for name in COLUMNS_ANNOTATION if name not in table.columns]
    if missing:
        raise HTTPException(422, f"annotations lack the columns {missing}")
    if not table["type"].isin(TYPES_WINDOW).any():
        raise HTTPException(422, f"annotations hold no row of type {TYPES_WINDOW}")
    if not table["id"].astype(str).str.fullmatch(PATTERN_ID).all():
        raise HTTPException(422, "an id holds letters, digits, '.', '_' and '-' only")
    return table


def find_recordings(path_audio: Path) -> list:
    """
    List the sound files of a request and check that there is one.

    Arguments:
        path_audio: one WAV or FLAC file, or a folder.

    Returns:
        Sorted paths. A missing path answers 404; a file of another kind or a
        folder without sound answers 422.

    Example:
        >>> find_recordings(Path("/data/recordings"))[:1]
        [PosixPath('/data/recordings/rec.wav')]
    """
    check_path(path_audio)
    if not path_audio.exists():
        raise HTTPException(404, f"audio not found: {path_audio}")
    paths = list_recordings(path_audio)
    if not all(path.suffix.lower() in SUFFIXES_AUDIO for path in paths) or not paths:
        raise HTTPException(422, f"audio holds no WAV or FLAC file: {path_audio}")
    return paths


def check_path(path: Path | str) -> Path:
    """
    Refuse a request path that lies outside the data folder.

    Arguments:
        path: a path of a request, to read or to write.

    Returns:
        The path. When ERUCTATION_DATA names the data folder, a path that
        resolves outside that folder answers 403; without the variable every
        path passes.

    Example:
        >>> check_path(Path("/data/SetRef.parquet"))
        PosixPath('/data/SetRef.parquet')
    """
    root = os.environ.get(NAME_ROOT)
    if root and not Path(path).resolve().is_relative_to(Path(root).resolve()):
        raise HTTPException(403, f"a path of a request must lie in {root}")
    return Path(path)


def fit_detector(
    table: pd.DataFrame, count: int, path_run: Path, config: dict, device: str
) -> dict:
    """
    Split the windows, fine-tune SSLAM, and score the best epoch on val and test.

    Arguments:
        table: the rows of read_annotations.
        count: folds by animal when the table has no column split.
        path_run: folder that receives checkpoints/best.pt and cache/.
        config: the settings.
        device: torch device.

    Returns:
        weights, epoch_best, epochs_run, windows, val and test.

    Example:
        >>> table[["id", "animal", "type", "split"]].head(3)
                     id animal          type  split
        0  Set26-000001   240N   window_burp  train
        1  Set26-000002   240N  burp_labeled  train
        2  Set26-000003   240N   window_burp  train
        >>> fit_detector(table, 6, Path("runs/Set26"), config, "cuda")["weights"]
        'runs/Set26/checkpoints/best.pt'
    """
    trials = sorted(table["trial"].unique())
    config["data"] |= {"label_sets": dict(zip(trials, trials))}
    config["data"] |= {"cache": str(path_run / "cache")}
    config["models"] = {NAME_MODEL: trials}
    has_split = "split" in table.columns
    config["folds"]["count"] = len(FOLDS_SPLIT) if has_split else count
    release = build_release(table, config)
    folds = plan_folds(release, config)
    config["folds"]["table"] = {FOLD_TEST: sorted(table["animal"].unique())}
    torch.manual_seed(config["train"]["seed"])
    data = DetectorData(config, NAME_MODEL, release)
    data.windows["fold"] = data.windows["id"].map(folds)
    splits = data.split(FOLD_TEST)
    for name, part in PARTS.items():
        events = data.events[data.events["uri"].isin(splits[part]["uri"])]
        if splits[part].empty or (events.empty and name != "test"):
            raise HTTPException(422, f"the {name} part holds no window or no event")
    release.prepare(config["train"]["workers"])
    if shutil.disk_usage(PATH_SHARED).total < BYTES_SHARED_MIN:
        print(f"{PATH_SHARED} is small: the batches are made in the main process")
        config["train"]["workers"] = 0
    record = train_model(data, FOLD_TEST, path_run, config, device)
    detector = load_detector(Path(record["path_best"]), config, device)
    answer = {"weights": record["path_best"]}
    answer |= {name: record[name] for name in ["epoch_best", "epochs_run"]}
    answer["windows"] = {name: len(splits[part]) for name, part in PARTS.items()}
    for name in PARTS_SCORED:
        windows = splits[PARTS[name]]
        answer[name] = score_windows(detector, release, windows, config, device)
    torch.cuda.empty_cache()
    return answer


def build_release(table: pd.DataFrame, config: dict) -> Release:
    """
    Put the rows of one annotation file in the Release of dataloader.py.

    Arguments:
        table: the rows of read_annotations.
        config: the settings (data.cache).

    Returns:
        A Release whose rows and sounds come from the table; the label set of
        a row is its trial. Its events are the eructations whose window is a
        window row of the table.

    Example:
        >>> table[["id", "type", "window", "event"]].head(3)
                      id          type         window           event
        0  SetRef-000001   window_burp  SetRef-000001    [0.0, 20.04]
        1  SetRef-000002  burp_labeled  SetRef-000001  [10.85, 12.86]
        2  SetRef-000003   window_burp  SetRef-000003    [0.0, 20.79]
        >>> build_release(table, config).events[["id", "window", "start_s"]].head(3)
                      id         window  start_s
        0  SetRef-000002  SetRef-000001    10.85
        1  SetRef-000004  SetRef-000003    14.71
        2  SetRef-000006  SetRef-000005    20.45
    """
    columns = [name for name in [*COLUMNS_LABEL, "split"] if name in table.columns]
    sounds = table.dropna(subset=["audio"])
    release = Release(config)
    release.rows = unpack_events(table[columns].assign(file=table["trial"]))
    release.sounds = dict(zip(sounds["id"], sounds["audio"]))
    return release


def plan_folds(release: Release, config: dict) -> dict:
    """
    Give every window its fold: from the column split, or searched by animal.

    Arguments:
        release: the annotation file.
        config: the settings (folds.count, folds.search).

    Returns:
        {window id: fold}. With split, test is fold 1, val 2 and train 3.
        Without it, dataloader.search_folds splits the animals. A split with
        another value or without one of the three answers 422, as does a trial
        with fewer animals than folds.

    Example:
        >>> plan_folds(release, config)["Set26-000001"]
        3
    """
    windows = release.windows
    if "split" in windows.columns:
        folds = windows["split"].map(FOLDS_SPLIT)
        if folds.isna().any() or folds.nunique() < len(FOLDS_SPLIT):
            names = list(FOLDS_SPLIT)
            raise HTTPException(422, f"split must hold {names} and nothing else")
        return dict(zip(windows["id"], folds.astype(int)))
    try:
        table_fold = list_folds(release, config, True, config["train"]["workers"])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    folds_animal = dict(zip(table_fold["animal"], table_fold["fold"]))
    return dict(zip(windows["id"], windows["animal"].map(folds_animal)))


def load_weights(weights: str, config: dict, device: str) -> FrameDetector:
    """
    Load the detector of a request; the last one stays in memory.

    Arguments:
        weights: Model_SetAll or the path of a checkpoint of train.py.
        config: the settings (weights).
        device: torch device.

    Returns:
        The detector in eval mode. Weights that do not load answer 422.

    Example:
        >>> load_weights("Model_SetAll", config, "cuda").training
        False
    """
    path_weights = find_weights(weights, config)
    try:
        return load_cached(str(path_weights), path_weights.stat().st_mtime, device)
    except Exception as error:
        raise HTTPException(422, f"weights could not be loaded: {error}") from error


def find_weights(weights: str, config: dict) -> Path:
    """
    Give the file of the weights; Model_SetAll is downloaded on first use.

    Arguments:
        weights: Model_SetAll or a path.
        config: the settings; weights names the Hugging Face repo and file.

    Returns:
        A local file. Model_SetAll is ERUCTATION_WEIGHTS when that variable is
        set. A missing file answers 404; a failed download answers 503.

    Example:
        >>> find_weights("Model_SetAll", config).name
        'model_SetAll_fold1.pt'
    """
    if weights == NAME_WEIGHTS and not os.environ.get("ERUCTATION_WEIGHTS"):
        from huggingface_hub import hf_hub_download

        source = config["weights"]
        try:
            path_hub = hf_hub_download(
                source["repo"], source["file"], revision=source.get("revision")
            )
        except Exception as error:
            message = f"{NAME_WEIGHTS} could not be downloaded from {source['repo']}"
            raise HTTPException(503, f"{message}: {error}") from error
        return Path(path_hub)
    if weights == NAME_WEIGHTS:
        weights = os.environ["ERUCTATION_WEIGHTS"]
    else:
        check_path(weights)
    if not Path(weights).is_file():
        raise HTTPException(404, f"weights not found: {weights}")
    return Path(weights)


@lru_cache(maxsize=1)
def load_cached(path_weights: str, time_modified: float, device: str) -> FrameDetector:
    """
    Load a checkpoint once and keep it until another one is asked for.

    Arguments:
        path_weights: the checkpoint.
        time_modified: its modification time, so a rewritten file is read again.
        device: torch device.

    Returns:
        The detector in eval mode.

    Example:
        >>> load_cached("runs/Set26/checkpoints/best.pt", 1.0, "cpu").training
        False
    """
    return load_detector(Path(path_weights), load_settings(), device)


def score_windows(
    detector: FrameDetector,
    release: Release,
    windows: pd.DataFrame,
    config: dict,
    device: str,
) -> dict:
    """
    Detect the eructations of the windows and match them with the labels.

    Arguments:
        detector: the trained detector.
        release: the annotation file, with sounds and events.
        windows: the windows to score: id, trial, kind_source, duration_s.
        config: the settings (detect).
        device: torch device.

    Returns:
        precision, recall, f1, rate_false_positive (share of the time of the
        windows without eructation inside detections; None when there is no
        such window), events, detections, true_positives, windows_with,
        windows_without, seconds_without and seconds_false.

    Example:
        >>> windows[["id", "trial", "kind_source", "duration_s"]].head(3)
                      id    trial kind_source  duration_s
        0  SetRef-000001  Trial24        with       20.04
        1  SetRef-000003  Trial24        with       20.79
        2  SetRef-000005  Trial24        with       40.54
        >>> score_windows(detector, release, windows, config, "cuda")["events"]
        322
    """
    step_s = config["sslam"]["step_s"]
    probabilities = [
        predict_recording(
            detector, io.BytesIO(release.sounds[window]["bytes"]), config, device
        )[0]
        for window in windows["id"]
    ]
    table_frame = windows[["id", "trial", "kind_source", "duration_s"]].assign(
        middle_first_s=step_s / 2, step_s=step_s, probabilities=probabilities
    )
    table_frame = table_frame.rename(columns={"id": "uri", "kind_source": "kind"})
    events = release.events.rename(columns={"window": "uri"})
    events = events[events["uri"].isin(table_frame["uri"])]
    detections, found = match_windows(table_frame, group_events(events), {}, config)
    pooled = measure_run(table_frame, detections, found, {}).iloc[-1]
    counts = table_frame["kind"].value_counts()
    names_count = ["events", "detections", "true_positives"]
    scores = {name: float(pooled[name]) for name in ["precision", "recall", "f1"]}
    scores["rate_false_positive"] = (
        float(pooled["rate_false_positive"]) if counts.get("without", 0) else None
    )
    scores |= {name: int(pooled[name]) for name in names_count}
    scores |= {f"windows_{kind}": int(counts.get(kind, 0)) for kind in KINDS_WINDOW}
    scores |= {
        name: float(pooled[name]) for name in ["seconds_without", "seconds_false"]
    }
    return scores


if __name__ == "__main__":
    main()
