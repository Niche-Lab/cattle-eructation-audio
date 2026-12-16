"""
Fine-tune SSLAM as an eructation detector on one label set and one fold.

Before running:
    dataloader.py --prepare has cached the 16 kHz windows; a GPU is free.

Goal:
    Train on four folds, pick the epoch by frame AUROC on the next fold, and
    predict every window of the test fold.

Outcome:
    <out>/<label set>/p<permutation>/f<fold>/: checkpoints/best.pt, train.json
    and frames.parquet (one row per test window, a probability per 160 ms).

Example:
    $ python train.py \
        --config config.yaml \
        --label-set Set24 \
        --fold 1 \
        --out runs
    train 2902 windows, validation 705 windows, test 1018 windows
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from dataloader import DetectorData, load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # fmt: off
    p.add_argument(
        "--config", "-c", type=Path,
        default=Path("config.yaml"),
        help="settings file",
    )
    p.add_argument(
        "--label-set", "-s", type=str,
        required=True, choices=["SetRef", "Set24", "Set26", "SetAll"],
        help="label set the detector learns; SetAll learns all three",
    )
    p.add_argument(
        "--fold", "-f", type=int,
        required=True,
        help="test fold, 1 to folds.count",
    )
    p.add_argument(
        "--out", "-o", type=Path,
        default=None,
        help="folder of the runs (default paths.runs)",
    )
    p.add_argument(
        "--permutation", "-p", type=int,
        default=0,
        help="0 trains on the labels; n > 0 on labels moved inside their windows",
    )
    p.add_argument(
        "--epochs", "-e", type=int,
        default=None,
        help="epochs (default train.epochs)",
    )
    p.add_argument(
        "--batch", "-b", type=int,
        default=None,
        help="batch size (default train.batch)",
    )
    p.add_argument(
        "--workers", "-w", type=int,
        default=None,
        help="loader processes (default train.workers)",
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
        help="torch device",
    )
    p.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="build the split and the loaders, print their sizes, train nothing",
    )
    # fmt: on
    return p.parse_args()


def main() -> None:
    """
    Split the windows, fine-tune, predict the test fold, and save the run.

    Example:
        $ python train.py \
            --label-set SetAll \
            --fold 1 \
            --dry-run
        train 4200 windows, validation 1057 windows, test 1018 windows
    """
    args = parse_args()
    overrides = {"paths.runs": args.out, "data.local_dir": args.local_dir}
    overrides |= {"train.epochs": args.epochs, "train.batch": args.batch}
    overrides |= {"train.workers": args.workers, "data.cache": args.cache}
    config = load_config(args.config, overrides)
    torch.manual_seed(config["train"]["seed"])
    data = DetectorData(config, args.label_set)
    if args.permutation:
        data.events = move_labels(data, args.label_set, args.permutation, config)
    splits = data.split(args.fold)
    print(", ".join(f"{name} {len(rows)} windows" for name, rows in splits.items()))
    if args.dry_run:
        show_loaders(data, args.fold)
        return
    path_run = name_run(
        Path(config["paths"]["runs"]), args.label_set, args.permutation, args.fold
    )
    written = data.release.prepare(config["train"]["workers"])
    if written:
        print(f"cached {written} windows")
    record = train_model(data, args.fold, path_run, config, args.device)
    frames = predict_windows(data, args.fold, path_run, config, args.device)
    frames.to_parquet(path_run / "frames.parquet", index=False)
    record.update(
        label_set=args.label_set,
        fold=args.fold,
        permutation=args.permutation,
        windows={name: len(rows) for name, rows in splits.items()},
        settings=config["train"],
    )
    (path_run / "train.json").write_text(json.dumps(record, indent=2))
    print(
        f"best epoch {record['epoch_best']} of {record['epochs_run']}, AUROC {record['score_best']:.4f}"
    )


def move_labels(
    data: DetectorData, label_set: str, permutation: int, config: dict
) -> pd.DataFrame:
    """
    Move every label of the detector to a random free place in its window.

    Arguments:
        data: the detector data.
        label_set: the detector.
        permutation: number of the permutation; with the detector it seeds the shift.
        config: the settings.

    Returns:
        The moved events.

    Example:
        >>> len(move_labels(data, "SetRef", 1, config))
        322
    """
    from evaluate import shuffle_events

    index = list(config["models"]).index(label_set)
    rng = np.random.default_rng([permutation, index])
    return shuffle_events(data.events, data.windows, data.gaps, rng)


def show_loaders(data: DetectorData, fold: int) -> None:
    """
    Print the size of each part and, when the windows are cached, one batch.

    Arguments:
        data: the detector data.
        fold: the test fold.

    Example:
        >>> show_loaders(data, 1)
        train: 2907 chunks or regions
    """
    for part in ["train", "validation", "test"]:
        print(f"{part}: {len(data.list_parts(fold, part))} chunks or regions")
    paths = data.windows["path_wav"].map(lambda p: Path(p).exists())
    print(f"cached windows: {int(paths.sum())} of {len(paths)}")
    if paths.all():
        mel, labels, mask, _ = next(iter(data.loader(fold, "validation", 0)))
        print(f"batch: mel {tuple(mel.shape)}, labels {tuple(labels.shape)}")
        print(f"positive steps: {int(labels[mask > 0].sum())} of {int(mask.sum())}")


def name_run(path_runs: Path, label_set: str, permutation: int, fold: int) -> Path:
    """
    Give the folder of one run.

    Arguments:
        path_runs: folder of the runs.
        label_set: the detector.
        permutation: 0 for the labels.
        fold: the test fold.

    Returns:
        <path_runs>/<label_set>/p<permutation>/f<fold>.

    Example:
        >>> name_run(Path("runs"), "Set24", 0, 3)
        PosixPath('runs/Set24/p0/f3')
    """
    return path_runs / label_set / f"p{permutation}" / f"f{fold}"


def train_model(
    data: DetectorData,
    fold: int,
    path_run: Path,
    config: dict,
    device: str,
    detector: torch.nn.Module | None = None,
) -> dict:
    """
    Fine-tune every layer and keep the weights of the best validation epoch.

    Arguments:
        data: the detector data.
        fold: the test fold.
        path_run: folder of the run.
        config: the settings (train).
        device: torch device.
        detector: the detector that the training starts from, a FrameDetector
            made with train.drop_path; None starts from the pre-trained SSLAM
            backbone and a new head.

    Returns:
        path_best, score_best, epoch_best, epochs_run, seconds_fit.

    Example:
        >>> train_model(data, 1, path_run, config, "cuda")["epoch_best"]
        18
    """
    from model import FrameDetector, group_parameters

    train = config["train"]
    if detector is None:
        detector = FrameDetector(config["sslam"], train["drop_path"])
    detector = detector.to(device)
    loader_train = data.loader(fold, "train")
    loader_validation = data.loader(fold, "validation")
    groups = group_parameters(
        detector, train["lr"], train["layer_decay"], train["weight_decay"]
    )
    optimizer = torch.optim.AdamW(groups, betas=tuple(train["betas"]))
    is_cuda = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)
    steps_all = train["epochs"] * len(loader_train)
    path_best = path_run / "checkpoints" / "best.pt"
    path_best.parent.mkdir(parents=True, exist_ok=True)
    record = {"path_best": str(path_best), "score_best": -1.0}
    time_start, step = time.time(), 0
    for epoch in range(1, train["epochs"] + 1):
        detector.train()
        losses = []
        for mel, labels, mask, _ in loader_train:
            scale = scale_rate(step, steps_all, train)
            for group in optimizer.param_groups:
                group["lr"] = group["rate_base"] * scale
            with torch.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                logits = detector(mel.to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float()[mask], labels.to(device)[mask]
            )
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            step += 1
        probabilities, labels, masks, _ = predict_chunks(
            detector, loader_validation, device
        )
        score = float(roc_auc_score(labels[masks], probabilities[masks]))
        if score > record["score_best"]:
            record.update(score_best=score, epoch_best=epoch)
            torch.save(detector.state_dict(), path_best)
        record.update(epochs_run=epoch, seconds_fit=time.time() - time_start)
        print(
            f"epoch {epoch}: loss {np.mean(losses):.4f}, AUROC {score:.4f}", flush=True
        )
    return record


def scale_rate(step: int, steps_all: int, train: dict) -> float:
    """
    Give the learning-rate factor: linear warm-up, then cosine to lr_min.

    Arguments:
        step: the step, from 0.
        steps_all: steps of the training.
        train: config.yaml train.

    Returns:
        A factor in (0, 1].

    Example:
        >>> round(scale_rate(500, 10000, config["train"]), 3)
        0.501
    """
    steps_warm = train["warmup"] * steps_all
    if step < steps_warm:
        return (step + 1) / steps_warm
    floor = train["lr_min"] / train["lr"]
    turn = (step - steps_warm) / max(steps_all - steps_warm, 1)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * turn))


def predict_chunks(
    detector: torch.nn.Module, loader: torch.utils.data.DataLoader, device: str
) -> tuple:
    """
    Predict every chunk of a loader.

    Arguments:
        detector: the model.
        loader: a DataLoader of fixed chunks.
        device: torch device.

    Returns:
        (probabilities, labels, masks, indexes), one row per chunk.

    Example:
        >>> predict_chunks(detector, loader, "cuda")[0].shape
        (3253, 32)
    """
    detector.eval()
    parts = []
    is_cuda = device.startswith("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
        for mel, labels, mask, index in loader:
            probabilities = torch.sigmoid(detector(mel.to(device)).float()).cpu()
            parts.append((probabilities, labels, mask, index))
    return tuple(np.concatenate([part[item] for part in parts]) for item in range(4))


def predict_windows(
    data: DetectorData, fold: int, path_run: Path, config: dict, device: str
) -> pd.DataFrame:
    """
    Predict each 160 ms step of every test window; overlapping chunks are averaged.

    Arguments:
        data: the detector data.
        fold: the test fold.
        path_run: folder of the run, with checkpoints/best.pt.
        config: the settings.
        device: torch device.

    Returns:
        One row per window: uri, middle_first_s, step_s, probabilities.

    Example:
        >>> predict_windows(data, 1, path_run, config, "cuda")["step_s"].iloc[0]
        0.16
    """
    from model import FrameDetector

    detector = FrameDetector(config["sslam"]).to(device)
    path_best = path_run / "checkpoints" / "best.pt"
    state = torch.load(path_best, map_location=device, weights_only=True)
    detector.load_state_dict(state)
    table = data.list_parts(fold, "test")
    probabilities, _, _, indexes = predict_chunks(
        detector, data.loader(fold, "test"), device
    )
    table = table.iloc[indexes].assign(row=np.arange(len(indexes)))
    step_s, steps = config["sslam"]["step_s"], data.steps
    rows = []
    for uri, part in table.groupby("uri", sort=False):
        count = math.ceil(part["end_s"].iloc[0] / step_s)
        sums, counts = np.zeros(count + steps), np.zeros(count + steps)
        for chunk in part.itertuples():
            first = int(round(chunk.start_s / step_s))
            sums[first : first + steps] += probabilities[chunk.row]
            counts[first : first + steps] += 1
        means = (sums[:count] / counts[:count]).astype("float32")
        rows.append((uri, step_s / 2, step_s, means))
    return pd.DataFrame(
        rows, columns=["uri", "middle_first_s", "step_s", "probabilities"]
    )


if __name__ == "__main__":
    main()
