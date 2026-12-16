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
# the columns of a label-set file and of an Infer file of the release, written
# out so that a change of the code cannot move them
COLUMNS_HEAD = ["id", "trial", "animal", "sex", "time_realworld"]
COLUMNS_LABEL = [*COLUMNS_HEAD, "type", "event", "audio"]
COLUMNS_INFER = [*COLUMNS_HEAD, "event", "confidence_score", "audio"]
# the seconds of sound of the three windows that write_release writes
LENGTHS = {"SetRef-000001": 20.0, "Set24-000001": 21.5, "Set26-000001": 60.0}
# the clock time of its four rows: Set24-000002 repeats the window SetRef-000001
CLOCKS = {
    "SetRef-000001": "2024-05-11 04:18:34",
    "Set24-000001": "2024-05-11 05:00:00",
    "Set24-000002": "2024-05-11 04:18:34",
    "Set26-000001": "2026-06-03 10:00:00",
}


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


def encode_sound(seconds: float, rate: int = RATE, channels: int = 1) -> bytes:
    """
    Give the FLAC bytes of quiet noise of one length.
    """
    count = round(seconds * rate)
    noise = np.random.default_rng(0).normal(0.0, 0.01, (count, channels))
    buffer = io.BytesIO()
    sf.write(buffer, noise.astype("float32"), rate, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def write_release(path_release: Path) -> dict:
    """
    Write three small label-set files in the columns of the release and give the settings.
    """
    rows = [
        ("SetRef-000001", "c3204", [[3.0, 4.5]]),
        ("Set24-000001", "c3204", [[7.25, 8.0]]),
        ("Set24-000002", "c3204", [[12.5, 13.75]]),
        ("Set26-000001", "240N", []),
    ]
    table = pd.DataFrame(rows, columns=["id", "animal", "event"])
    table["trial"] = np.where(table["animal"] == "240N", "Trial26", "Trial24")
    table["sex"] = np.where(table["animal"] == "240N", "Steer", "Heifer")
    table["time_realworld"] = pd.to_datetime(table["id"].map(CLOCKS))
    has_event = table["event"].str.len() > 0
    table["type"] = np.where(has_event, "window_burp", "window_background")
    table["audio"] = [
        {"bytes": encode_sound(LENGTHS.get(name, 20.0)), "path": f"{name}.flac"}
        for name in table["id"]
    ]
    (path_release / "data").mkdir(parents=True)
    for name in CONFIG["data"]["label_sets"]:
        rows_file = table[table["id"].str.startswith(f"{name}-")]
        rows_file[COLUMNS_LABEL].to_parquet(path_release / "data" / f"{name}.parquet")
    overrides = {"data.local_dir": str(path_release), "data.cache": str(path_release)}
    return dataloader.load_config(ROOT / "config.yaml", overrides)


def test_the_code_names_the_columns_of_the_release_files() -> None:
    """
    The column lists of the code are those of the label-set files and of the Infer files.
    """
    assert dataloader.COLUMNS_LABEL == COLUMNS_LABEL
    assert dataloader.COLUMNS_INFER == COLUMNS_INFER
    assert dataloader.COLUMNS_RECORDING == [*COLUMNS_HEAD, "duration_s"]


def test_an_eructation_has_the_label_set_of_its_file(tmp_path: Path) -> None:
    """
    A row gives one eructation per pair of its event, and the file names its label set.
    """
    release = dataloader.Release(write_release(tmp_path))
    events = release.events.set_index("id")
    assert events["label_set"].to_dict() == {
        "SetRef-000001-01": "SetRef",
        "Set24-000001-01": "Set24",
        "Set24-000002-01": "Set24",
    }
    places = events.loc["Set24-000002-01", ["start_s", "end_s"]].tolist()
    assert places == [12.5, 13.75]
    assert events.loc["Set24-000002-01", "animal"] == "c3204"
    onset = events.loc["Set24-000002-01", "time_realworld"]
    assert onset == pd.Timestamp("2024-05-11 04:18:46.500")
    assert "label_set" not in release.rows.columns


def test_a_twin_row_gives_its_eructations_to_the_window_it_repeats(
    tmp_path: Path,
) -> None:
    """
    A Set24 row with the animal and the clock time of a SetRef row is no window of its own.
    """
    release = dataloader.Release(write_release(tmp_path))
    assert release.twins == {"Set24-000002": "SetRef-000001"}
    assert release.events["window"].tolist() == [
        "SetRef-000001",
        "Set24-000001",
        "SetRef-000001",
    ]
    assert release.windows["id"].tolist() == list(LENGTHS)
    assert sorted(release.sounds) == sorted(LENGTHS)
    assert len(release.rows) == 4


def test_find_twins_matches_animal_and_clock_time_across_files() -> None:
    """
    Rows of one file, of another animal, or without a clock time are no twins.
    """
    clock = pd.Timestamp("2024-05-11 04:18:34")
    rows = pd.DataFrame(
        {
            "id": ["a1", "a2", "b1", "b2", "b3", "c1", "c2"],
            "animal": ["c1", "c1", "c1", "c2", "c1", "c1", "c3"],
            "time_realworld": [clock, clock, clock, clock, pd.NaT, clock, pd.NaT],
            "file": ["SetRef", "SetRef", "Set24", "Set24", "Set24", "Set26", "Set26"],
        }
    )
    assert dataloader.find_twins(rows) == {"b1": "a1", "c1": "a1"}
    assert dataloader.find_twins(rows[rows["file"] == "SetRef"]) == {}


def test_a_window_is_as_long_as_its_sound(tmp_path: Path) -> None:
    """
    The length of a window is read from the header of its FLAC, and its kind from type.
    """
    release = dataloader.Release(write_release(tmp_path))
    windows = release.windows.set_index("id")
    assert windows["duration_s"].to_dict() == LENGTHS
    assert windows["kind_source"].tolist() == ["with", "with", "without"]
    assert "event" not in windows.columns
    sound = {"bytes": encode_sound(1.5, rate=16000, channels=2)}
    assert dataloader.measure_duration(sound) == 1.5


def test_a_window_of_setref_trains_the_set_of_each_of_its_eructations(
    tmp_path: Path,
) -> None:
    """
    Model_Set24 learns the Set24 eructation of a SetRef window and cuts out its SetRef one.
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
    assert len(tables["events_all"]) == 3


def test_unpack_events_gives_one_row_per_event() -> None:
    """
    Each pair of event becomes a row with its window, its number and its own values.
    """
    rows = pd.DataFrame(
        {
            "id": ["Infer-000001", "Infer-000002", "Infer-000003"],
            "animal": ["c1", "c1", "c2"],
            "time_realworld": pd.to_datetime(["2026-06-03 10:00:00"] * 3),
            "event": [[[9.68, 10.32]], [], [[1.0, 1.5], [22.48, 23.44]]],
            "confidence_score": [[0.9995], [], [0.5, 0.75]],
        }
    )
    events = dataloader.unpack_events(rows)
    assert events["id"].tolist() == [
        "Infer-000001-01",
        "Infer-000003-01",
        "Infer-000003-02",
    ]
    assert events["window"].tolist() == ["Infer-000001"] + ["Infer-000003"] * 2
    assert events["animal"].tolist() == ["c1", "c2", "c2"]
    assert events[["start_s", "end_s"]].to_numpy().tolist() == [
        [9.68, 10.32],
        [1.0, 1.5],
        [22.48, 23.44],
    ]
    assert events["confidence_score"].tolist() == [0.9995, 0.5, 0.75]
    clocks = events["time_realworld"].dt.strftime("%H:%M:%S.%f").str[:-3].tolist()
    assert clocks == ["10:00:09.680", "10:00:01.000", "10:00:22.480"]
    assert "event" not in events.columns
    assert dataloader.unpack_events(rows.iloc[[1]]).empty


def test_unpack_events_reads_the_cells_of_a_parquet_file(tmp_path: Path) -> None:
    """
    The lists read back from Parquet, which are arrays, unpack like the lists written.
    """
    rows = pd.DataFrame(
        {
            "id": ["w1", "w2"],
            "event": [[[3.0, 4.5], [12.5, 13.75]], []],
            "confidence_score": [[0.5, 0.75], []],
        }
    )
    rows.to_parquet(tmp_path / "rows.parquet")
    events = dataloader.unpack_events(pd.read_parquet(tmp_path / "rows.parquet"))
    assert events["id"].tolist() == ["w1-01", "w1-02"]
    assert events["end_s"].tolist() == [4.5, 13.75]
    assert events["confidence_score"].tolist() == [0.5, 0.75]


def test_unpack_events_refuses_rows_that_do_not_hold_their_events() -> None:
    """
    A flat [onset, offset] of the one-row-per-event form and a short confidence_score raise.
    """
    flat = pd.DataFrame({"id": ["w1"], "event": [[10.85, 12.86]]})
    with pytest.raises(ValueError, match="event must hold"):
        dataloader.unpack_events(flat)
    short = pd.DataFrame({"id": ["w1"], "event": [[[1.0, 2.0], [3.0, 4.0]]]})
    short["confidence_score"] = [[0.5]]
    with pytest.raises(ValueError, match="confidence_score must hold one value"):
        dataloader.unpack_events(short)
    with pytest.raises(ValueError, match="event must hold"):
        dataloader.unpack_events(pd.DataFrame({"id": ["w1"], "event": [None]}))


def test_pack_events_writes_what_unpack_events_reads() -> None:
    """
    The cell holds the events in s from the start of the window, rounded to 10 ms.
    """
    starts, ends = np.array([258.081, 262.5]), np.array([258.562, 263.0])
    cell = dataloader.pack_events(starts, ends, 248.32)
    assert cell == [[9.76, 10.24], [14.18, 14.68]]
    assert dataloader.pack_events([], []) == []
    events = dataloader.unpack_events(pd.DataFrame({"id": ["w1"], "event": [cell]}))
    assert (events["start_s"] + 248.32).round(2).tolist() == [258.08, 262.5]


def test_merge_spans_centers_each_detection_and_merges_the_overlaps() -> None:
    """
    A detection sits at the center of 20 s; spans that overlap or touch become one window.
    """
    starts = np.array([100.0, 105.0, 200.0, 220.5, 300.0])
    ends = np.array([101.0, 106.0, 201.0, 220.5, 301.0])
    windows = inference.merge_spans(starts, ends, 3600.0, 20.0, RATE)
    assert windows == [
        (90.5, 115.5, [0, 1]),
        (190.5, 230.5, [2, 3]),
        (290.5, 310.5, [4]),
    ]
    assert inference.merge_spans(starts[:0], ends[:0], 3600.0, 20.0, RATE) == []
    moments = np.array([10.0, 30.01])
    apart = inference.merge_spans(moments, moments, 3600.0, 20.0, RATE)
    assert [window[2] for window in apart] == [[0], [1]]


def test_merge_spans_keeps_a_window_inside_its_sound_file() -> None:
    """
    A span that would leave the file is moved inside it, and a short file is one window.
    """
    starts, ends = np.array([2.0, 3596.0]), np.array([3.0, 3597.0])
    windows = inference.merge_spans(starts, ends, 3600.07, 20.0, RATE)
    assert windows == [(0.0, 20.0, [0]), (3580.07, 3600.07, [1])]
    short = inference.merge_spans(np.array([5.0]), np.array([6.0]), 12.0, 20.0, RATE)
    assert short == [(0.0, 12.0, [0])]


def test_merge_spans_rounds_a_window_to_whole_samples() -> None:
    """
    The two ends of a window fall on samples of the release rate.
    """
    starts, ends = np.array([100.00003]), np.array([100.50008])
    ((start, end, _),) = inference.merge_spans(starts, ends, 3600.0, 20.0, RATE)
    assert (start, end) == (90.25, 110.25)
    assert start * RATE == round(start * RATE)


def test_windows_of_a_sound_file_have_the_columns_of_the_infer_files(
    tmp_path: Path,
) -> None:
    """
    A row is a window with its detections in s from its start, its clock time and its FLAC.
    """
    path_sound = tmp_path / "rec_a.wav"
    sf.write(path_sound, np.zeros((16000 * 90, 2), dtype="float32"), 16000)
    path_clock = tmp_path / "clock.csv"
    path_clock.write_text("sound,time_start\nrec_a,2026-06-03 10:00:00\n")
    args = SimpleNamespace(trial="Trial26", animal="240N", sex="Steer")
    args.clock = path_clock
    spans = np.array([[1.0, 1.6], [30.0, 31.0], [44.9, 45.9], [88.0, 89.5]])
    scores = np.array([0.91234, 0.5, 0.6, 0.7])
    rows = inference.cut_windows(path_sound, spans, scores, 90.0, CONFIG)
    windows = pd.DataFrame(rows, columns=inference.COLUMNS_CUT)
    table = inference.format_windows(windows, args)
    assert list(table.columns) == COLUMNS_INFER
    assert table["id"].tolist() == ["Infer-000001", "Infer-000002", "Infer-000003"]
    assert table["event"].tolist() == [
        [[1.0, 1.6]],
        [[9.5, 10.5], [24.4, 25.4]],
        [[18.0, 19.5]],
    ]
    assert table["confidence_score"].tolist() == [[0.9123], [0.5, 0.6], [0.7]]
    assert table["animal"].unique().tolist() == ["240N"]
    clocks = table["time_realworld"].dt.strftime("%H:%M:%S.%f").str[:-3].tolist()
    assert clocks == ["10:00:00.000", "10:00:20.500", "10:01:10.000"]
    places = inference.list_places(windows, table).to_dict("records")
    assert places[1] == {
        "id": "Infer-000002",
        "sound": "rec_a",
        "start_s": 20.5,
        "end_s": 55.4,
    }
    lengths = []
    for sound in table["audio"]:
        facts = sf.info(io.BytesIO(sound["bytes"]))
        assert (facts.samplerate, facts.channels, facts.subtype) == (RATE, 1, "PCM_16")
        lengths.append(round(facts.duration, 3))
    assert lengths == [20.0, 34.9, 20.0]
    assert table["audio"].str["path"].tolist()[0] == "Infer-000001.flac"
    args.clock = None
    assert inference.format_windows(windows, args)["time_realworld"].isna().all()


def test_windows_are_written_with_the_types_of_the_infer_files(
    tmp_path: Path,
) -> None:
    """
    The Parquet file reads back as windows whose detections unpack, also without a row.
    """
    path_sound = tmp_path / "rec.flac"
    samples = np.random.default_rng(0).normal(0.0, 0.1, RATE * 30)
    sf.write(path_sound, samples.astype("float32"), RATE, subtype="PCM_16")
    blank = SimpleNamespace(trial="", animal="", sex="", clock=None)
    spans, scores = np.array([[12.0, 13.0]]), np.array([0.8])
    rows = inference.cut_windows(path_sound, spans, scores, 30.0, CONFIG)
    windows = pd.DataFrame(rows, columns=inference.COLUMNS_CUT)
    path_out = tmp_path / "out" / "rows.parquet"
    inference.write_windows(inference.format_windows(windows, blank), path_out)
    back = pd.read_parquet(path_out)
    assert list(back.columns) == COLUMNS_INFER
    detections = dataloader.unpack_events(back.drop(columns="audio"))
    assert detections[["start_s", "end_s"]].to_numpy().tolist() == [[9.5, 10.5]]
    assert detections["confidence_score"].tolist() == [0.8]
    kept, _ = sf.read(io.BytesIO(back["audio"].iloc[0]["bytes"]), dtype="int16")
    source, _ = sf.read(path_sound, dtype="int16")
    assert np.array_equal(kept, source[round(2.5 * RATE) : round(22.5 * RATE)])
    path_none = tmp_path / "none.parquet"
    inference.write_windows(inference.format_windows(windows[:0], blank), path_none)
    empty = pd.read_parquet(path_none)
    assert (len(empty), list(empty.columns)) == (0, COLUMNS_INFER)


def test_recordings_of_inference_have_the_columns_of_recordings(
    tmp_path: Path,
) -> None:
    """
    The table of the sound files has the Recordings columns, the clock time and the name.
    """
    path_clock = tmp_path / "clock.csv"
    path_clock.write_text("sound,time_start\nrec_a,2026-06-03 10:00:00\n")
    args = SimpleNamespace(trial="Trial26", animal="240N", sex="Steer")
    args.clock = path_clock
    table = inference.format_recordings([("rec_a", 3600.074), ("rec_b", 12.0)], args)
    assert list(table.columns) == [*dataloader.COLUMNS_RECORDING, "sound"]
    assert table["id"].tolist() == ["Recording-000001", "Recording-000002"]
    assert table["duration_s"].tolist() == [3600.07, 12.0]
    assert table["time_realworld"].iloc[0] == pd.Timestamp("2026-06-03 10:00:00")
    assert pd.isna(table["time_realworld"].iloc[1])


def test_figure_4_divides_the_detections_by_the_time_recorded() -> None:
    """
    A recording is cut at the clock hours, and an hour counts when it is recorded in full.
    """
    starts = ["2024-05-11 09:30:00", "2024-05-11 10:30:00", "2024-05-11 10:00:00"]
    recordings = pd.DataFrame(
        {
            "trial": "Trial24",
            "animal": ["c1", "c1", "c2"],
            "time_realworld": pd.to_datetime(starts),
            "duration_s": [3600.0, 3600.0, 3600.0],
        }
    )
    pieces = figure_4.spread_hours(recordings)
    assert pieces.groupby(["animal", "hour"])["recorded_s"].sum().to_dict() == {
        ("c1", 9): 1800.0,
        ("c1", 10): 3600.0,
        ("c1", 11): 1800.0,
        ("c2", 10): 3600.0,
    }
    clocks = ["09:45:00", "10:10:00", "10:20:00", "10:59:59", "11:05:00", "10:30:00"]
    detections = pd.DataFrame(
        {
            "trial": "Trial24",
            "animal": ["c1"] * 5 + ["c2"],
            "time_realworld": pd.to_datetime([f"2024-05-11 {c}" for c in clocks]),
        }
    )
    table = figure_4.average_hours(detections, recordings)
    assert table[["trial", "hour", "animals"]].to_dict("records") == [
        {"trial": "Trial24", "hour": 10, "animals": 2}
    ]
    assert table["mean_per_h"].iloc[0] == 2.0


def test_figure_4_reads_the_clock_time_of_a_detection_from_its_window(
    tmp_path: Path,
) -> None:
    """
    The clock time of a detection is the clock time of its window plus its onset.
    """
    clocks = ["2024-05-11 09:59:55", "2024-05-11 12:00:00"]
    table = pd.DataFrame(
        {
            "id": ["Infer24-000001", "Infer24-000002"],
            "trial": "Trial24",
            "animal": "c1",
            "sex": "Heifer",
            "time_realworld": pd.to_datetime(clocks),
            "event": [[[1.0, 1.5], [9.68, 10.32]], [[9.5, 10.5]]],
            "confidence_score": [[0.9, 0.8], [0.7]],
            "audio": [{"bytes": b"not read", "path": "a.flac"}] * 2,
        }
    )
    (tmp_path / "data").mkdir()
    table[COLUMNS_INFER].to_parquet(tmp_path / "data" / "Infer24.parquet")
    overrides = {"data.local_dir": str(tmp_path)}
    config = dataloader.load_config(ROOT / "config.yaml", overrides)
    config["data"]["infer_files"] = ["Infer24"]
    detections = figure_4.read_detections(config)
    assert "audio" not in detections.columns
    assert detections["time_realworld"].dt.hour.tolist() == [9, 10, 12]
    onset = detections["time_realworld"].iloc[1]
    assert onset == pd.Timestamp("2024-05-11 10:00:04.68")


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
