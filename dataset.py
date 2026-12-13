"""
The PyTorch Dataset of 5.12 s chunks with the label of each 160 ms step.
"""

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from dataloader import label_steps
from model import compute_mel


class ChunkSet(Dataset):
    """
    Chunks of the cached 16 kHz windows, each with its step labels.

    Make it with `ChunkSet(table, events_by_uri, sslam, frames)` to read one
    chunk at each row's start_s (validation, test), or add `count_random` to
    draw that many chunks per epoch at random places of the regions (train).
    An item is (mel, labels, mask of steps before end_s, row index).
    """

    def __init__(
        self,
        table: pd.DataFrame,
        events_by_uri: dict,
        sslam: dict,
        frames: int,
        count_random: int = 0,
    ) -> None:
        self.uris = list(table["uri"])
        self.paths = list(table["path_wav"])
        self.starts = table["start_s"].to_numpy(dtype=float)
        self.ends = table["end_s"].to_numpy(dtype=float)
        self.events_by_uri = events_by_uri
        self.sslam = sslam
        self.frames = frames
        self.steps = frames // sslam["patch"]
        self.chunk_s = self.steps * sslam["step_s"]
        self.samples = int(self.chunk_s * sslam["rate"])
        self.count_random = count_random
        self.weights = torch.from_numpy(self.ends - self.starts)

    def __len__(self) -> int:
        return self.count_random or len(self.uris)

    def __getitem__(self, index: int) -> tuple:
        start_s = self.starts[index % len(self.uris)]
        if self.count_random:
            index = int(torch.multinomial(self.weights, 1))
            room_s = self.ends[index] - self.starts[index] - self.chunk_s
            start_s = self.starts[index] + float(torch.rand(1)) * room_s
        samples, _ = sf.read(
            self.paths[index],
            start=int(round(start_s * self.sslam["rate"])),
            frames=self.samples,
            dtype="float32",
        )
        samples = np.pad(samples, (0, self.samples - len(samples)))
        mel = compute_mel(torch.from_numpy(samples), self.frames, self.sslam)
        step_s = self.sslam["step_s"]
        events = self.events_by_uri.get(self.uris[index])
        labels = label_steps(events, start_s, step_s, self.steps)
        middles = start_s + step_s * (np.arange(self.steps) + 0.5)
        mask = middles < self.ends[index]
        return mel, torch.from_numpy(labels), torch.from_numpy(mask), index
