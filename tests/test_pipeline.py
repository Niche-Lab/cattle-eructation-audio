"""
Fast checks of folds, joins, frame labels, detection, matching, scoring and features.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dataloader  # noqa: E402
import evaluate  # noqa: E402

CONFIG = dataloader.load_config(ROOT / "config.yaml")
RATE = CONFIG["data"]["rate"]


def test_fold_table_has_six_balanced_folds() -> None:
    """
    Every fold holds five Trial24 and two Trial26 animals, 42 in all.
    """
    folds = dataloader.read_folds(CONFIG)
    assert len(folds) == 42
    for animals in CONFIG["folds"]["table"].values():
        assert sum(a.endswith("N") for a in animals) == 2
        assert len(animals) == 7


def test_band_names_are_text() -> None:
    """
    The octave band names stay text, so the feature columns read 20_160.
    """
    assert list(CONFIG["features"]["bands"])[0] == "20_160"


def test_decode_sound_resamples_to_the_release_rate() -> None:
    """
    A 16 kHz stereo window decodes to 8 kHz mono.
    """
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((16000, 2), dtype=np.float32), 16000, format="FLAC")
    samples = dataloader.decode_sound({"bytes": buffer.getvalue()})
    assert samples.shape == (8000,)


def test_search_split_gives_equal_groups() -> None:
    """
    The fold search returns groups of one size.
    """
    rng = np.random.default_rng(0)
    values = np.column_stack(
        [rng.uniform(1, 10, (12, 5)), np.full(12, -50.0), np.ones(12)]
    )
    groups = dataloader.search_split(values, 6, 3, 20.0, rng)
    assert np.bincount(groups).tolist() == [2] * 6


def test_measure_uneven_is_zero_when_even() -> None:
    """
    Equal fold sums score 0.
    """
    sums = np.array([[10.0, -120.0, 2.0], [10.0, -120.0, 2.0]])
    assert dataloader.measure_uneven(sums, 20.0) == 0.0


def test_balance_reference_spreads_setref() -> None:
    """
    Re-split Trial24 animals keep their SetRef eructations even across folds.
    """
    animals = [f"c{n}" for n in range(12)]
    windows = pd.DataFrame({"trial": "Trial24", "animal": animals})
    events = pd.DataFrame({"animal": animals, "label_set": "SetRef"})
    folds = dataloader.balance_reference(events, windows, {}, 6)
    assert sorted(pd.Series(folds).value_counts().tolist()) == [2] * 6


def test_join_events_uses_the_middle() -> None:
    """
    An eructation joins the window of its recording that holds its middle.
    """
    windows = pd.DataFrame(
        {
            "id": ["w1", "w2"],
            "recording": ["r", "r"],
            "start": [10.0, 40.0],
            "end": [30.0, 60.0],
        }
    )
    events = pd.DataFrame(
        {"id": ["e1"], "recording": ["r"], "start": [29.5], "end": [30.3]}
    )
    joined = dataloader.join_events(events, windows)
    assert joined["window"].tolist() == ["w1"]
    assert joined["start_s"].iloc[0] == pytest.approx(19.5)


def test_label_steps_marks_half_covered_steps() -> None:
    """
    A step is an event when events cover at least half of it.
    """
    labels = dataloader.label_steps(np.array([[0.3, 0.7]]), 0.0, 0.16, 6)
    assert labels.tolist() == [0, 0, 1, 1, 0, 0]


def test_list_chunks_covers_the_region() -> None:
    """
    Chunks every 2.56 s cover a 20.51 s region.
    """
    regions = pd.DataFrame(
        {"uri": ["a"], "path_wav": ["a.wav"], "start_s": [0.0], "end_s": [20.51]}
    )
    starts = dataloader.list_chunks(regions, 5.12, 2.56)["start_s"].round(2).tolist()
    assert starts[-1] + 5.12 >= 20.51
    assert len(starts) == 8


def test_detect_events_uses_hysteresis() -> None:
    """
    A detection opens above 0.50 and closes below 0.40.
    """
    spans, scores = evaluate.detect_events(
        np.array([0.1, 0.6, 0.45, 0.3, 0.1]), 0.08, 0.16, 0.8, CONFIG["detect"]
    )
    assert spans.round(2).tolist() == [[0.16, 0.48]]
    assert scores.tolist() == [0.6]


def test_detect_events_drops_short_detections() -> None:
    """
    A detection shorter than min_length_s is dropped.
    """
    detect = {**CONFIG["detect"], "min_length_s": 0.5}
    spans, _ = evaluate.detect_events(
        np.array([0.1, 0.9, 0.1]), 0.08, 0.16, 0.48, detect
    )
    assert len(spans) == 0


def test_match_events_is_one_to_one() -> None:
    """
    Each event matches one detection with IoU at least iou_min.
    """
    spans = np.array([[1.0, 2.0], [1.1, 2.1], [5.0, 6.0]])
    events = np.array([[1.2, 2.2]])
    ious, is_found = evaluate.match_events(spans, events, 0.3)
    assert (ious > 0).sum() == 1
    assert is_found.tolist() == [True]


def test_measure_run_counts_precision_recall_and_false_time() -> None:
    """
    Precision, recall and the false positive rate follow the counts.
    """
    frames = pd.DataFrame(
        {"trial": ["T", "T"], "kind": ["with", "without"], "duration_s": [20.0, 10.0]}
    )
    detections = pd.DataFrame(
        {
            "uri": ["a", "a", "b"],
            "trial": "T",
            "kind": ["with", "with", "without"],
            "start_s": [1.0, 5.0, 2.0],
            "end_s": [2.0, 6.0, 3.0],
            "is_true": [True, False, False],
        }
    )
    found = pd.DataFrame({"trial": ["T", "T"], "is_found": [True, False]})
    row = evaluate.measure_run(frames, detections, found, {}).iloc[0]
    assert row["precision"] == 0.5
    assert row["recall"] == 0.5
    assert row["rate_false_positive"] == pytest.approx(0.1)


def test_correct_holm() -> None:
    """
    Holm correction multiplies by the rank and keeps the order.
    """
    corrected = evaluate.correct_holm(pd.Series([0.01, 0.04, 0.03]))
    assert corrected.round(2).tolist() == [0.03, 0.06, 0.06]


def test_shuffle_events_keeps_lengths_and_avoids_overlap() -> None:
    """
    Moved labels keep their length, stay inside the window and do not overlap.
    """
    events = pd.DataFrame(
        {"uri": ["w"] * 3, "start_s": [1.0, 5.0, 9.0], "end_s": [2.0, 6.5, 10.0]}
    )
    windows = pd.DataFrame({"uri": ["w"], "duration_s": [20.0]})
    gaps = pd.DataFrame({"uri": ["w"], "start_s": [15.0], "end_s": [16.0]})
    moved = evaluate.shuffle_events(events, windows, gaps, np.random.default_rng(1))
    lengths = moved["end_s"] - moved["start_s"]
    assert np.allclose(lengths, events["end_s"] - events["start_s"])
    spans = sorted([*zip(moved["start_s"], moved["end_s"]), (15.0, 16.0)])
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert moved["end_s"].max() <= 20.0


def test_silhouette_of_separated_groups_is_high() -> None:
    """
    Two tight, distant groups give a silhouette near 1 and shuffles near 0.
    """
    rng = np.random.default_rng(0)
    vectors = np.vstack(
        [rng.normal([1, 0], 0.01, (20, 2)), rng.normal([0, 1], 0.01, (20, 2))]
    )
    labels = np.repeat([0, 1], 20)
    scores = evaluate.score_shuffles(
        evaluate.measure_distances(vectors), labels, 20, rng
    )
    assert scores[0] > 0.9
    assert np.abs(scores[1:]).max() < 0.3


def test_periodic_tone_is_periodic_and_noise_is_not() -> None:
    """
    A 60 Hz tone has periodic frames in 20-160 Hz; white noise has few.
    """
    meter = evaluate.FeatureMeter(CONFIG)
    times = np.arange(10 * RATE) / RATE
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, len(times))
    tone = noise + np.where(
        (times > 4) & (times < 6), 0.3 * np.sin(2 * np.pi * 60 * times), 0
    )
    burp = meter.measure(tone, 4.0, 6.0)
    quiet = meter.measure(noise, 4.0, 6.0)
    assert burp["periodic_20_160"] > 0.9
    assert quiet["periodic_20_160"] < 0.2
    assert burp["level_20_160"] > quiet["level_20_160"] + 10
    assert burp["share_20_160"] > 0.9


def test_null_spans_stay_outside_eructations() -> None:
    """
    Null spans have the eructation length and avoid every eructation.
    """
    events = pd.DataFrame({"start_s": [4.0, 12.0], "end_s": [6.0, 13.0]})
    spans = evaluate.list_null_spans(events, 2.0, 20.0)
    assert all(abs((b - a) - 2.0) < 1e-9 for a, b in spans)
    for a, b in spans:
        assert all(b <= s or e <= a for s, e in zip(events["start_s"], events["end_s"]))
