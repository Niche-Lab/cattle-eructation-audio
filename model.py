"""
SSLAM as a frame-level eructation detector.

The backbone and its weights come from the Hugging Face model sslam.repo at
sslam.revision (MIT license); a linear head gives one logit per 160 ms step.
"""

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torchaudio
from safetensors.torch import load_file
from torch import nn

NAME_PACKAGE = "sslam_upstream"


def compute_mel(samples: torch.Tensor, frames: int, sslam: dict) -> torch.Tensor:
    """
    Turn 16 kHz audio into the normalized log-mel input of SSLAM.

    Arguments:
        samples: mono audio at sslam.rate, shape (samples,).
        frames: mel frames of the result; padded with zeros or cut.
        sslam: config.yaml sslam.

    Returns:
        Tensor of shape (1, frames, mel_bins).

    Example:
        >>> compute_mel(torch.zeros(81920), 512, config["sslam"]).shape
        torch.Size([1, 512, 128])
    """
    samples = samples - samples.mean()
    mel = torchaudio.compliance.kaldi.fbank(
        samples.unsqueeze(0),
        htk_compat=True,
        sample_frequency=sslam["rate"],
        use_energy=False,
        window_type="hanning",
        num_mel_bins=sslam["mel_bins"],
        dither=0.0,
        frame_shift=10,
    )
    if mel.shape[0] < frames:
        mel = nn.functional.pad(mel, (0, 0, 0, frames - mel.shape[0]))
    mel = mel[:frames]
    return ((mel - sslam["mel_mean"]) / (sslam["mel_std"] * 2)).unsqueeze(0)


def fetch_weights(sslam: dict) -> Path:
    """
    Download the upstream SSLAM folder once and give its path.

    Arguments:
        sslam: config.yaml sslam, with repo and revision.

    Returns:
        The local folder with config.json, the model code and model.safetensors.

    Example:
        >>> fetch_weights(config["sslam"]).name
        'af71a4b50473c14efdfaeeffc8636e37692576f7'
    """
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(sslam["repo"], revision=sslam["revision"]))


def load_backbone(path_weights: Path, rate_drop_path: float) -> nn.Module:
    """
    Build the upstream EAT backbone and load the SSLAM weights.

    Arguments:
        path_weights: the folder of fetch_weights.
        rate_drop_path: drop path rate of the last layer.

    Returns:
        The backbone with pre-trained weights.

    Example:
        >>> load_backbone(path, 0.1).extract_features(torch.zeros(1, 1, 512, 128)).shape
        torch.Size([1, 257, 768])
    """
    settings = json.loads((path_weights / "config.json").read_text())
    settings["end_drop_path_rate"] = rate_drop_path
    if NAME_PACKAGE not in sys.modules:
        spec = importlib.machinery.ModuleSpec(NAME_PACKAGE, None, is_package=True)
        spec.submodule_search_locations = [str(path_weights)]
        package = importlib.util.module_from_spec(spec)
        sys.modules[NAME_PACKAGE] = package
    code = importlib.import_module(f"{NAME_PACKAGE}.eat_model")
    backbone = code.EAT(SimpleNamespace(**settings))
    weights = load_file(path_weights / "model.safetensors")
    weights = {name.removeprefix("model."): value for name, value in weights.items()}
    backbone.load_state_dict(weights)
    return backbone


class FrameDetector(nn.Module):
    """
    The SSLAM backbone with one output per 160 ms time step.

    Make it with `FrameDetector(config["sslam"], rate_drop_path)`. `forward`
    gives the logit of each step, `embed` the 768-d vector of each step, and
    `attend` the last-layer attention.
    """

    def __init__(self, sslam: dict, rate_drop_path: float = 0.0) -> None:
        super().__init__()
        self.sslam = sslam
        self.backbone = load_backbone(fetch_weights(sslam), rate_drop_path)
        self.head = nn.Linear(sslam["width"], 1)

    def embed(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Give one vector per step: the mean of the tokens of its mel bands.

        Arguments:
            mel: (batch, 1, frames, mel_bins) from compute_mel.

        Returns:
            (batch, frames / patch, width).

        Example:
            >>> detector.embed(torch.zeros(2, 1, 512, 128)).shape
            torch.Size([2, 32, 768])
        """
        patch, bins = self.sslam["patch"], self.sslam["mel_bins"]
        tokens = self.backbone.extract_features(mel)[:, 1:]
        steps = mel.shape[2] // patch
        shape = (mel.shape[0], steps, bins // patch, self.sslam["width"])
        return tokens.reshape(shape).mean(dim=2)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Give the logit of an eructation at each step.

        Arguments:
            mel: (batch, 1, frames, mel_bins).

        Returns:
            (batch, frames / patch).

        Example:
            >>> detector(torch.zeros(2, 1, 512, 128)).shape
            torch.Size([2, 32])
        """
        return self.head(self.embed(mel)).squeeze(-1)

    def attend(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run one chunk and read the head-averaged attention of the last layer.

        Arguments:
            mel: (1, 1, frames, mel_bins).

        Returns:
            The logits (steps,) and the attention (tokens, tokens) without the
            class token, tokens ordered step by step, bands low to high.

        Example:
            >>> detector.attend(torch.zeros(1, 1, 512, 128))[1].shape
            torch.Size([256, 256])
        """
        layers = []
        dropout = self.backbone.blocks[-1].attn.attn_drop
        hook = dropout.register_forward_hook(
            lambda module, inputs, output: layers.append(inputs[0][0].mean(dim=0))
        )
        with torch.no_grad():
            logits = self(mel)[0]
        hook.remove()
        return logits, layers[0][1:, 1:]


def group_parameters(
    detector: FrameDetector, rate: float, decay_layer: float, decay_weight: float
) -> list[dict]:
    """
    Group the parameters with layer-wise learning-rate decay.

    Arguments:
        detector: the model.
        rate: learning rate of the head.
        decay_layer: each layer learns at this share of the layer above.
        decay_weight: weight decay; biases and norms get none.

    Returns:
        Optimizer groups with params, lr, rate_base and weight_decay.

    Example:
        >>> max(g["lr"] for g in group_parameters(detector, 5e-5, 0.65, 0.05))
        5e-05
    """
    layers = detector.sslam["layers"]
    groups = {}
    for name, parameter in detector.named_parameters():
        layer = layers + 1
        if name.startswith("backbone.blocks."):
            layer = int(name.split(".")[2]) + 1
        elif name.startswith("backbone."):
            layer = 0
        is_plain = parameter.ndim == 1 or name.endswith("extra_tokens")
        key = (layer, is_plain)
        if key not in groups:
            rate_group = rate * decay_layer ** (layers + 1 - layer)
            groups[key] = {
                "params": [],
                "lr": rate_group,
                "rate_base": rate_group,
                "weight_decay": 0.0 if is_plain else decay_weight,
            }
        if parameter.requires_grad:
            groups[key]["params"].append(parameter)
    return [group for group in groups.values() if group["params"]]
