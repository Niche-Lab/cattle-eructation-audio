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
# the columns of the release without audio, written out so that a change of the
# code cannot move them
COLUMNS_DETECTION = ["id", "trial", "animal", "sex", "time_realworld", "type"]
COLUMNS_DETECTION += ["window", "event", "confidence_score"]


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
            "id": ["Set-000001", "Set-000002", "Set-000003"],
            "trial": "Trial26",
            "animal": "240N",
            "sex": "Steer",
            "time_realworld": pd.Timestamp("2026-06-03 10:00:00"),
            "type": ["window_burp", "burp_labeled", "window_background"],
            "window": ["Set-000001", "Set-000001", "Set-000003"],
            "event": [[0.0, 12.0], [0.5, 11.5], [0.0, 12.0]],
            "confidence_score": np.nan,
            "audio": [sound, None, sound],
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


def test_detect_gives_the_columns_of_the_release(
    tmp_path: Path, detector_loud: None
) -> None:
    """
    Detect returns rows with exactly the release columns except audio, and writes them to out.
    """
    sf.write(tmp_path / "rec.wav", make_sound(), RATE)
    body = {"audio": str(tmp_path), "out": str(tmp_path / "out" / "rows.parquet")}
    answer = CLIENT.post("/detect", json=body).json()
    row = answer["detections"][0]
    assert (answer["recordings"], answer["count"]) == (1, 1)
    assert list(row) == COLUMNS_DETECTION
    assert (row["window"], row["type"]) == ("rec", "burp_inference")
    assert row["event"] == [0.0, float(SECONDS)]
    assert (row["trial"], row["animal"], row["sex"]) == ("", "", "")
    assert row["time_realworld"] is None
    assert list(pd.read_parquet(answer["out"]).columns) == COLUMNS_DETECTION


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


def test_eval_leaves_out_an_eructation_whose_window_is_not_in_the_file(
    tmp_path: Path, detector_loud: None
) -> None:
    """
    Eval counts the eructations that name a window row of the file, and no other.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation)
    stray = table[table["type"] == "burp_labeled"].assign(
        id="Set-000004", window="Other-000001"
    )
    pd.concat([table, stray], ignore_index=True).to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)}).json()
    assert (answer["events"], answer["true_positives"]) == (1, 1)


def test_annotations_with_the_old_columns_answer_422(tmp_path: Path) -> None:
    """
    A file with recording in place of window is refused, and the answer names window.
    """
    path_annotation = write_annotations(tmp_path / "set.parquet")
    table = pd.read_parquet(path_annotation).rename(columns={"window": "recording"})
    table.to_parquet(path_annotation)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "window" in answer.json()["detail"]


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
    ids = ["../Set-000001", "Set-000002", "Set-000003"]
    path_annotation = write_annotations(tmp_path / "set.parquet", id=ids)
    answer = CLIENT.post("/eval", json={"annotations": str(path_annotation)})
    assert answer.status_code == 422
    assert "id" in answer.json()["detail"]
