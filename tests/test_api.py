"""
Checks of the API without a GPU or network: info, argument validation, and
detect and eval with a stand-in detector.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

pytest.importorskip("fastapi", reason="the api extra of pyproject.toml is missing")

from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import api  # noqa: E402

CLIENT = TestClient(api.app)
RATE = 8000
SECONDS = 12
# the columns of an Infer file of the release without audio, written out so
# that a change of the code cannot move them
COLUMNS_DETECTION = ["id", "trial", "animal", "sex", "time_realworld"]
COLUMNS_DETECTION += ["event", "confidence_score"]


def make_sound() -> np.ndarray:
    """
    Give 12 s of quiet noise at 8 kHz.
    """
    return np.random.default_rng(0).normal(0.0, 0.01, RATE * SECONDS).astype("float32")


def write_annotations(path_out: Path, **columns: object) -> Path:
    """
    Write a file with one window that holds one eructation, and one window without.
    """
    buffer = io.BytesIO()
    sf.write(buffer, make_sound(), RATE, format="FLAC")
    sound = {"bytes": buffer.getvalue(), "path": None}
    table = pd.DataFrame(
        {
            "id": ["Set-000001", "Set-000002"],
            "trial": "Trial26",
            "animal": "240N",
            "sex": "Steer",
            "time_realworld": pd.Timestamp("2026-06-03 10:00:00"),
            "type": ["window_burp", "window_background"],
            "event": [[[0.5, 11.5]], []],
            "audio": [sound, sound],
        }
    ).assign(**columns)
    table.to_parquet(path_out, index=False)
    return path_out


@pytest.fixture
def detector_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Replace the detector with one that hears an eructation at every step, on CPU.
    """

    def give_logits(mel: torch.Tensor) -> torch.Tensor:
        return torch.full((mel.shape[0], mel.shape[2] // 16), 5.0)

    monkeypatch.setenv("ERUCTATION_DEVICE", "cpu")
    monkeypatch.setattr(api, "load_weights", lambda *arguments: give_logits)


def test_info_gives_the_fields_of_the_detector() -> None:
    """
    Info names the version, the label sets, the sound, the chunk, the step and conf.
    """
    answer = CLIENT.get("/info").json()
    assert answer["version"] == "0.1.0"
    assert answer["weights"] == "Model_SetAll"
    assert answer["label_sets"] == ["SetRef", "Set24", "Set26"]
    assert answer["sound"]["formats"] == ["flac", "wav"]
    assert (answer["chunk_s"], answer["step_s"], answer["conf"]) == (5.12, 0.16, 0.5)


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        ("/train", {}),
        ("/train", {"annotations": "a.parquet", "k": 2}),
        ("/train", {"annotations": "a.parquet", "folds": 6}),
        ("/eval", {"weights": "best.pt"}),
        ("/eval", {"annotations": "a.parquet", "conf": 1.5}),
        ("/detect", {"conf": 0.5}),
        ("/detect", {"audio": "a.wav", "conf": 0.0}),
    ],
)
def test_wrong_arguments_answer_422(endpoint: str, body: dict) -> None:
    """
    A missing, unknown or out-of-range argument is refused before any work.
    """
    assert CLIENT.post(endpoint, json=body).status_code == 422


def test_missing_files_answer_404(tmp_path: Path) -> None:
    """
    A path that does not exist answers 404 and names the argument.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    bodies = {
        "/train": {"annotations": str(tmp_path / "none.parquet")},
        "/detect": {"audio": str(tmp_path / "none.wav")},
        "/eval": {"annotations": str(path_annotation), "weights": "none.pt"},
    }
    names = {"/train": "annotations", "/detect": "audio", "/eval": "weights"}
    for endpoint, body in bodies.items():
        answer = CLIENT.post(endpoint, json=body)
        assert answer.status_code == 404
        assert answer.json()["detail"].startswith(f"{names[endpoint]} not found")


def test_annotations_without_the_release_columns_answer_422(tmp_path: Path) -> None:
    """
    An annotation file that lacks a column of the release is refused.
    """
    path_annotation = tmp_path / "short.parquet"
    pd.DataFrame({"id": ["a"], "type": ["window_burp"]}).to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "audio" in answer.json()["detail"]


def test_split_with_another_value_answers_422(tmp_path: Path) -> None:
    """
    Train refuses a column split that does not hold train, val and test.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet", split="dev")
    answer = CLIENT.post("/train", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "split" in answer.json()["detail"]


def test_audio_of_another_kind_answers_422(tmp_path: Path) -> None:
    """
    Detect refuses a file that is neither WAV nor FLAC.
    """
    path_text = tmp_path / "notes.txt"
    path_text.write_text("no sound")
    answer = CLIENT.post("/detect", json={"audio": str(path_text)})
    assert answer.status_code == 422


def test_detect_gives_the_columns_of_the_infer_files(
    tmp_path: Path, detector_loud: None
) -> None:
    """
    Detect returns one row per window in the Infer columns except audio, and writes them to out.
    """
    sf.write(tmp_path / "rec.wav", make_sound(), RATE)
    body = {"audio": str(tmp_path), "out": str(tmp_path / "out" / "rows.parquet")}
    answer = CLIENT.post("/detect", json=body).json()
    row = answer["detections"][0]
    assert (answer["recordings"], answer["windows"], answer["count"]) == (1, 1, 1)
    assert list(row) == COLUMNS_DETECTION
    assert row["event"] == [[0.0, float(SECONDS)]]
    assert row["confidence_score"] == [0.9933]
    assert (row["trial"], row["animal"], row["sex"]) == ("", "", "")
    assert row["time_realworld"] is None
    place = {"id": row["id"], "sound": "rec", "start_s": 0.0, "end_s": float(SECONDS)}
    assert answer["places"] == [place]
    written = pd.read_parquet(answer["out"])
    assert list(written.columns) == [*COLUMNS_DETECTION, "audio"]
    facts = sf.info(io.BytesIO(written["audio"].iloc[0]["bytes"]))
    assert (facts.samplerate, facts.channels, facts.duration) == (RATE, 1, SECONDS)


def test_eval_scores_the_windows(tmp_path: Path, detector_loud: None) -> None:
    """
    Eval matches detections with labels and measures the windows without eructation.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)}).json()
    assert (answer["events"], answer["detections"], answer["true_positives"]) == (
        1,
        1,
        1,
    )
    assert (answer["precision"], answer["recall"], answer["f1"]) == (1.0, 1.0, 1.0)
    assert (answer["windows_with"], answer["windows_without"]) == (1, 1)
    assert answer["rate_false_positive"] == 1.0


def test_eval_counts_every_eructation_of_a_window(
    tmp_path: Path, detector_loud: None
) -> None:
    """
    A window with two pairs in event holds two eructations, and one detection finds one.
    """
    events = [[[0.5, 11.5], [11.6, 11.9]], []]
    path_annotation = write_annotations(tmp_path / "set.parquet", event=events)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)}).json()
    assert (answer["events"], answer["true_positives"]) == (2, 1)
    assert answer["recall"] == 0.5


def test_annotations_with_one_row_per_eructation_answer_422(tmp_path: Path) -> None:
    """
    A file in the form of one row per eructation is refused, and the answer names type.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation)
    burp = table.iloc[[0]].assign(id="Set-000003", type="burp_labeled", audio=None)
    pd.concat([table, burp], ignore_index=True).to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "type" in answer.json()["detail"]


def test_an_event_that_is_not_a_list_of_pairs_answers_422(tmp_path: Path) -> None:
    """
    A flat [onset, offset] in event is refused, and the answer names event.
    """
    events = [[0.5, 11.5], [0.0, 12.0]]
    path_annotation = write_annotations(tmp_path / "set.parquet", event=events)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "event" in answer.json()["detail"]


def test_a_window_without_sound_answers_422(tmp_path: Path) -> None:
    """
    Every row is a window with its sound, so a row without audio is refused.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation)
    table.loc[1, "audio"] = None
    table.to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "audio" in answer.json()["detail"]


def test_train_takes_the_windows_without_eructation_of_every_trial(
    tmp_path: Path,
) -> None:
    """
    The annotation file is one label set, and each window is a window of its own.
    """
    ids = ["Set-000001", "Set-000002", "Set-000003"]
    trials = ["Trial24", "Trial24", "Trial26"]
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation).iloc[[0, 1, 1]]
    table = table.assign(id=ids, trial=trials).reset_index(drop=True)
    config = api.load_settings()
    config["data"] |= {"label_sets": {"Trial24": "Trial24", "Trial26": "Trial26"}}
    config["models"] = {api.NAME_MODEL: trials[1:]}
    config["folds"]["table"] = {1: ["240N"]}
    release = api.build_release(table, config)
    assert release.twins == {}
    assert release.events["label_set"].tolist() == ["Trial24"]
    assert release.events["window"].tolist() == ["Set-000001"]
    tables = api.DetectorData(config, api.NAME_MODEL, release)
    assert tables.windows["kind"].tolist() == ["with", "without", "without"]
    assert tables.windows["duration_s"].tolist() == [float(SECONDS)] * 3


class LoudDetector(torch.nn.Module):
    """
    A stand-in detector with one weight, level, that it gives as the logit of every step.
    """

    def __init__(self) -> None:
        super().__init__()
        self.level = torch.nn.Parameter(torch.tensor(5.0))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Give the level as the logit of each step of each chunk.
        """
        return self.level.expand(mel.shape[0], mel.shape[2] // 16)


@pytest.fixture
def training_seen(monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    Replace the training and the loader by stand-ins on CPU, and give what the training got.
    """
    seen = {}

    def load_stand_in(path_checkpoint: Path, *arguments: object) -> LoudDetector:
        detector = LoudDetector()
        detector.load_state_dict(torch.load(path_checkpoint, weights_only=True))
        return detector

    def train_stand_in(*arguments: object) -> dict:
        path_run, detector = arguments[2], arguments[5]
        seen["detector"] = detector
        path_best = path_run / "checkpoints" / "best.pt"
        path_best.parent.mkdir(parents=True)
        torch.save((detector or LoudDetector()).state_dict(), path_best)
        return {"path_best": str(path_best), "epoch_best": 1, "epochs_run": 1}

    monkeypatch.setenv("ERUCTATION_DEVICE", "cpu")
    monkeypatch.setattr(api, "load_detector", load_stand_in)
    monkeypatch.setattr(api, "train_model", train_stand_in)
    return seen


def write_parts(path_out: Path) -> Path:
    """
    Write a file with one window with an eructation in each of train, val and test.
    """
    table = pd.read_parquet(write_annotations(path_out)).iloc[[0, 0, 0]]
    ids = ["Set-000001", "Set-000002", "Set-000003"]
    table.assign(id=ids, split=["train", "val", "test"]).to_parquet(path_out)
    return path_out


def test_train_starts_from_the_pretrained_sslam_by_default(
    tmp_path: Path, training_seen: dict
) -> None:
    """
    Without weights the training gets no detector, so it builds the pre-trained SSLAM.
    """
    assert api.TrainRequest(annotations="a.parquet").weights == "SSLAM"
    path_annotation = write_parts(tmp_path / "set.parquet")
    answer = CLIENT.post("/train", json={"annotations": str(path_annotation)})
    assert answer.status_code == 200
    assert training_seen["detector"] is None
    path_best = tmp_path / "runs" / "set" / "checkpoints" / "best.pt"
    assert answer.json()["weights"] == str(path_best)
    assert answer.json()["windows"] == {"train": 1, "val": 1, "test": 1}
    assert answer.json()["test"]["true_positives"] == 1


def test_train_starts_from_the_checkpoint_of_weights(
    tmp_path: Path, training_seen: dict
) -> None:
    """
    With the path of a checkpoint the detector equals that checkpoint before the first step.
    """
    path_start = tmp_path / "start.pt"
    torch.save({"level": torch.tensor(3.0)}, path_start)
    path_annotation = write_parts(tmp_path / "set.parquet")
    body = {"annotations": str(path_annotation), "weights": str(path_start)}
    answer = CLIENT.post("/train", json=body)
    assert answer.status_code == 200
    state = training_seen["detector"].state_dict()
    assert list(state) == ["level"]
    assert state["level"].item() == 3.0


def test_train_with_missing_or_broken_weights_does_not_train(
    tmp_path: Path, training_seen: dict
) -> None:
    """
    A path of weights that does not exist answers 404, and a file that does not load 422.
    """
    path_annotation = write_parts(tmp_path / "set.parquet")
    body = {"annotations": str(path_annotation), "weights": str(tmp_path / "none.pt")}
    answer = CLIENT.post("/train", json=body)
    assert answer.status_code == 404
    assert answer.json()["detail"].startswith("weights not found")
    (tmp_path / "broken.pt").write_text("no weights")
    body["weights"] = str(tmp_path / "broken.pt")
    assert CLIENT.post("/train", json=body).status_code == 422
    assert training_seen == {}


def test_eval_without_background_windows_gives_no_rate(
    tmp_path: Path, detector_loud: None
) -> None:
    """
    The false positive rate is null when the file has no window without eructation.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation)
    table[table["type"] != "window_background"].to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)}).json()
    assert answer["windows_without"] == 0
    assert answer["rate_false_positive"] is None


def test_a_path_outside_the_data_folder_answers_403(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    With ERUCTATION_DATA set, a path to read or to write outside it is refused.
    """
    path_data = tmp_path / "data"
    path_data.mkdir()
    path_annotation = write_annotations(path_data / "set.parquet")
    path_outside = write_annotations(tmp_path / "set.parquet")
    sf.write(path_data / "rec.wav", make_sound(), RATE)
    monkeypatch.setenv("ERUCTATION_DATA", str(path_data))
    bodies = {
        "/eval": {"annotations": str(path_outside)},
        "/train": {"annotations": str(path_annotation), "out": str(tmp_path / "run")},
        "/detect": {"audio": str(path_data / ".." / "set.parquet")},
    }
    for endpoint, body in bodies.items():
        assert CLIENT.post(endpoint, json=body).status_code == 403
    body = {"audio": str(path_data), "out": str(tmp_path / "rows.parquet")}
    assert CLIENT.post("/detect", json=body).status_code == 403
    assert not (tmp_path / "rows.parquet").exists()


def test_an_id_that_is_not_a_file_name_answers_422(tmp_path: Path) -> None:
    """
    An id names the 16 kHz copy of its window, so an id with a folder is refused.
    """
    ids = ["../Set-000001", "Set-000002"]
    path_annotation = write_annotations(tmp_path / "set.parquet", id=ids)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "id" in answer.json()["detail"]
