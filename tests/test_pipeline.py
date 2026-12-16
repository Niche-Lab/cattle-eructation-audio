"""
Fast checks of folds, joins, frame labels, detection, matching, scoring and features.
"""

import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import dataloader  # noqa: E402
import evaluate  # noqa: E402
import figure_3  # noqa: E402
import figure_4  # noqa: E402
import inference  # noqa: E402

CONFIG = dataloader.load_config(ROOT / "config.yaml")
RATE = CONFIG["data"]["rate"]
# the columns of a label-set file of the release, written out so that a change
# of the code cannot move them; the Infer files have no audio
COLUMNS_FILE = ["id", "trial", "animal", "sex", "time_realworld", "type"]
COLUMNS_FILE += ["window", "event", "confidence_score", "audio"]


def test_figure_3_names_three_types_and_cuts_a_panel_at_the_window_edge() -> None:
    """
    The three examples are in config, and a panel that starts before its window is cut.
    """
    examples = CONFIG["figures"]["type_examples"]
    assert [example["type"] for example in examples] == [
        "Both segments",
        "First segment alone",
        "Second segment alone",
    ]
    events = pd.DataFrame(
        {
            "trial": ["Trial24", "Trial24"],
            "animal": ["c1", "c2"],
            "sex": ["Heifer", "Heifer"],
            "time_realworld": [pd.Timestamp("2024-05-11 04:18:34.24")] * 2,
            "window": ["w1", "w2"],
            "start_s": [0.5, 9.0],
            "end_s": [1.5, 9.5],
        }
    )
    windows = pd.DataFrame({"id": ["w1", "w2"], "duration_s": [20.0, 20.0]})
    release = SimpleNamespace(events=events, windows=windows)
    example = {"type": "x", "animal": "c1", "segments": {}}
    example["time_realworld"] = "2024-05-11 04:18:34.24"
    burp = next(figure_3.find_examples(release, [example], 3.0).itertuples())
    assert burp.window == "w1"
    assert (burp.origin_s, burp.begin_s, burp.stop_s) == (-0.5, 0.0, 2.5)
    line = figure_3.describe_example("a", burp, 3.0)
    assert line.endswith("2.50 of 3.00 s (cut: 0.50 s at the start, 0.00 s at the end)")
    for change in ({"animal": "c3"}, {"time_realworld": "2024-05-11 04:18:35.24"}):
        with pytest.raises(SystemExit, match="no labeled eructation"):
            figure_3.find_examples(release, [example | change], 3.0)


def test_figure_4_puts_an_eructation_in_the_section_of_its_own_clock_hour() -> None:
    """
    The section of the day of an eructation is the clock hour at which it starts.
    """
    clocks = ["2024-05-11 05:59:59", "2024-05-11 06:00:00", "2026-06-03 01:30:00"]
    events = pd.DataFrame(
        {
            "trial": ["Trial24", "Trial24", "Trial26"],
            "animal": ["c1", "c1", "240N"],
            "time_realworld": pd.to_datetime(clocks),
        }
    )
    counts = figure_4.count_burps(events)
    assert counts["Trial24"].loc["c1"].to_dict() == {
        "06-10": 1,
        "10-14": 0,
        "14-18": 0,
        "18-22": 0,
        "22-02": 0,
        "02-06": 1,
    }
    assert counts["Trial26"].loc["240N", "22-02"] == 1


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


def test_search_split_takes_animals_that_do_not_divide() -> None:
    """
    Ten animals in six folds give groups of two and one; five animals are refused.
    """
    rng = np.random.default_rng(0)
    values = np.column_stack(
        [rng.uniform(1, 10, (10, 5)), np.full(10, -50.0), np.ones(10)]
    )
    groups = dataloader.search_split(values, 6, 3, 20.0, rng)
    assert sorted(np.bincount(groups, minlength=6).tolist()) == [1, 1, 2, 2, 2, 2]
    with pytest.raises(ValueError, match="do not fill"):
        dataloader.search_split(values[:5], 6, 3, 20.0, rng)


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


def write_release(path_release: Path) -> dict:
    """
    Write three small label-set files in the columns of the release and give the settings.
    """
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(RATE, dtype=np.float32), RATE, format="FLAC")
    rows = [
        ("SetRef-000001", "c3204", "window_burp", "SetRef-000001", [0.0, 20.0]),
        ("SetRef-000002", "c3204", "burp_labeled", "SetRef-000001", [3.0, 4.5]),
        ("Set24-000001", "c3204", "window_burp", "Set24-000001", [0.0, 21.5]),
        ("Set24-000002", "c3204", "burp_labeled", "Set24-000001", [7.25, 8.0]),
        ("Set24-000003", "c3204", "burp_labeled", "SetRef-000001", [12.5, 13.75]),
        ("Set24-000004", "c3204", "burp_labeled", "Set24-999999", [1.0, 2.0]),
        ("Set26-000001", "240N", "window_background", "Set26-000001", [0.0, 60.0]),
    ]
    table = pd.DataFrame(rows, columns=["id", "animal", "type", "window", "event"])
    table["trial"] = np.where(table["animal"] == "240N", "Trial26", "Trial24")
    table["sex"] = np.where(table["animal"] == "240N", "Steer", "Heifer")
    table["time_realworld"] = pd.Timestamp("2024-05-11 04:18:34")
    table["confidence_score"] = np.nan
    is_window = table["type"].isin(dataloader.TYPES_WINDOW)
    table["audio"] = [
        {"bytes": buffer.getvalue(), "path": f"{name}.flac"} if has_sound else None
        for name, has_sound in zip(table["id"], is_window)
    ]
    (path_release / "data").mkdir(parents=True)
    for name in CONFIG["data"]["label_sets"]:
        rows_file = table[table["id"].str.startswith(f"{name}-")]
        rows_file[COLUMNS_FILE].to_parquet(path_release / "data" / f"{name}.parquet")
    overrides = {"data.local_dir": str(path_release), "data.cache": str(path_release)}
    return dataloader.load_config(ROOT / "config.yaml", overrides)


def test_events_join_their_window_by_its_id_across_files(tmp_path: Path) -> None:
    """
    An eructation joins the window it names, in its own file or in another one.
    """
    release = dataloader.Release(write_release(tmp_path))
    events = release.events.set_index("id")
    assert events["window"].to_dict() == {
        "SetRef-000002": "SetRef-000001",
        "Set24-000002": "Set24-000001",
        "Set24-000003": "SetRef-000001",
    }
    assert events.loc["Set24-000003", "label_set"] == "Set24"
    places = events.loc["Set24-000003", ["start_s", "end_s"]].tolist()
    assert places == [12.5, 13.75]
    windows = release.windows.set_index("id")
    assert windows["duration_s"].to_dict() == {
        "SetRef-000001": 20.0,
        "Set24-000001": 21.5,
        "Set26-000001": 60.0,
    }
    assert "recording" not in release.rows.columns


def test_a_window_of_another_file_trains_the_set_of_its_eructation(
    tmp_path: Path,
) -> None:
    """
    Model_Set24 learns the SetRef window that holds a Set24 eructation, not its SetRef label.
    """
    config = write_release(tmp_path)
    tables = dataloader.build_tables(dataloader.Release(config), "Set24", config)
    kinds = tables["windows"].set_index("id")["kind"].to_dict()
    assert kinds == {
        "SetRef-000001": "with",
        "Set24-000001": "with",
        "Set26-000001": "held",
    }
    assert tables["events"]["uri"].tolist() == ["Set24-000001", "SetRef-000001"]
    assert tables["gaps"].to_dict("records") == [
        {"uri": "SetRef-000001", "start_s": 3.0, "end_s": 4.5}
    ]


def test_detection_rows_keep_the_sound_file_and_the_seconds_in_it(
    tmp_path: Path,
) -> None:
    """
    A detection row has the release columns; window names its sound file, event its seconds.
    """
    path_clock = tmp_path / "clock.csv"
    path_clock.write_text("window,time_start\nrec_a,2026-06-03 10:00:00\n")
    args = SimpleNamespace(trial="Trial26", animal="240N", sex="Steer")
    args.clock = path_clock
    rows = [("rec_a", 61.204, 62.0, 0.91234), ("rec_b", 5.0, 5.5, 0.5)]
    table = inference.format_detections(rows, args)
    assert list(table.columns) == COLUMNS_FILE[:-1]
    assert table["type"].unique().tolist() == ["burp_inference"]
    assert table["window"].tolist() == ["rec_a", "rec_b"]
    assert table["event"].tolist() == [[61.2, 62.0], [5.0, 5.5]]
    assert table["time_realworld"].iloc[0] == pd.Timestamp("2026-06-03 10:01:01.200")
    assert pd.isna(table["time_realworld"].iloc[1])
    places = dataloader.locate_detections(table)
    assert places["sound"].tolist() == ["rec_a", "rec_b"]
    assert places[["start_s", "end_s"]].to_numpy().tolist() == table["event"].tolist()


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
