# cattle-eructation-audio

Code for the cattle eructation audio dataset on Hugging Face: [Niche-Squad/cattle-eructation-audio](https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio).
It loads the windows, splits the animals into folds, trains SSLAM frame detectors, runs the technical validation, detects eructations in your own sound files, and draws the figures.
All data are read from the Hugging Face release; every setting is in `config.yaml`.
The release holds the reviewed windows and the windows around the detections, each with its sound; the one-hour recordings of the two trials are not released.

## Datasets and models

| Dataset | Trial | Rows | Count |
|---|---|---|---|
| SetRef | Trial24 | reviewed windows with the eructations of Trial24 accepted by at least four of five raters | 312 windows, 322 eructations, 27 animals |
| Set24 | Trial24 | reviewed windows with the eructation labels of Trial24, and windows without eructation | 4,301 windows, 3,274 eructations, 30 animals |
| Set26 | Trial26 | reviewed windows with the eructation labels of Trial26, and windows without eructation | 1,673 windows, 1,296 eructations, 12 animals |
| Infer24 | Trial24 | windows around the detections of Model_SetAll on the one-hour recordings | 220,470 windows, 259,831 detections, 30 animals |
| Infer26 | Trial26 | windows around the detections of Model_SetAll on the one-hour recordings | 63,037 windows, 69,869 detections, 12 animals |
| Recordings | both | the one-hour recordings: start and length, no sound | 10,521 recordings, 42 animals |

Each row of the first five files is one window with its sound.

| Column | Type | Files | Meaning |
|---|---|---|---|
| `id` | text | all | Identifier of the window: the name of its file and a number, such as `Set24-000003`. |
| `trial` | text | all | `Trial24` or `Trial26`. |
| `animal` | text | all | Tag of the animal. |
| `sex` | text | all | `Heifer` or `Steer`. |
| `time_realworld` | timestamp | all | Clock time at the start of the window; in Recordings, at the start of the recording. |
| `type` | text | SetRef, Set24, Set26 | `window_burp` (reviewed window with eructation) or `window_background` (reviewed window without eructation). |
| `event` | list of two numbers | all but Recordings | Onset and offset of each eructation or detection in the window, in seconds from the start of the window; empty in a window without eructation. |
| `confidence_score` | list of numbers | Infer24, Infer26 | Score of each detection of `event`, in the same order: the highest probability of the detector at the 160 ms time steps of the detection, from 0.50 to 1. |
| `audio` | FLAC bytes and path | all but Recordings | Sound of the window at 8 kHz, with the path `<id>.flac`. |
| `duration_s` | number | Recordings | Length of the recording in seconds. |

Each of SetRef, Set24 and Set26 lists the eructations of its own label set.
Eleven windows hold eructations of SetRef and of Set24: they are rows of SetRef and rows of Set24, with the same animal, `time_realworld` and sound, and each row lists the eructations of its file.
`dataloader.py` counts such a window once (6,275 windows, 4,892 eructations).
A window of Infer24 or Infer26 is cut around detections: each detection lies at the center of 20 s of its recording, and spans that overlap are merged into one longer window.
Infer24 holds 26 GB and Infer26 6 GB; the code reads their columns without `audio`, so the sound is not downloaded.

| Model | Trained on |
|---|---|
| Model_SetRef | SetRef eructations; Trial24 windows without eructation |
| Model_Set24 | Set24 eructations; Trial24 windows without eructation |
| Model_Set26 | Set26 eructations; Trial26 windows without eructation |
| Model_SetAll | SetRef, Set24 and Set26 eructations; all windows without eructation |

Each model is trained six times, once per held-out fold (`folds.table` in `config.yaml`).
The backbone is SSLAM ([ta012/SSLAM_pretrain](https://huggingface.co/ta012/SSLAM_pretrain), MIT license), downloaded from Hugging Face at the pinned revision on first use.

## Usage

Install (Python 3.12).
`pyproject.toml` pins the exact version of every package that the code imports, torch and torchaudio included; the packages that these install in turn are not pinned.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"
```

Load one file of the release:

```python
import pandas as pd
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    "Niche-Squad/cattle-eructation-audio", "data/Set24.parquet", repo_type="dataset"
)
table = pd.read_parquet(path)  # audio column: FLAC bytes of each window
```

Cut one eructation out of the sound of its window; each item of `event` is its place in that sound:

```python
import io

import soundfile as sf

window = table[table["type"] == "window_burp"].iloc[0]
samples, rate = sf.read(io.BytesIO(window["audio"]["bytes"]))
onset, offset = window["event"][0]
clip = samples[round(onset * rate) : round(offset * rate)]
```

Read the detections of Infer26 without their sound:

```python
path = "hf://datasets/Niche-Squad/cattle-eructation-audio/data/Infer26.parquet"
columns = ["animal", "time_realworld", "event", "confidence_score"]
detections = pd.read_parquet(path, columns=columns)
```

Cache the 16 kHz windows and print the folds:

```bash
python dataloader.py --config config.yaml --prepare --folds out/folds.csv
```

Train one detector on one fold (`SetAll` trains on all three label sets; `--permutation N` trains on shifted labels; `--dry-run` checks the data without training):

```bash
python train.py --config config.yaml --label-set Set24 --fold 1 --out runs/
```

Each run writes its training settings and its result to `train.json` in its run folder.

Score the runs and run the technical validation (steps: `scores`, `features`, `embedding`, `attention`):

```bash
python evaluate.py --config config.yaml --runs runs/ --out out/ --steps scores,features,embedding,attention
```

Detect eructations in your own sound files (WAV or FLAC) with a trained detector.
The output has the columns of Infer24 and Infer26: one row per window of 20 s around the detections, with its sound, and `event` in seconds from the start of the window.
`--places` also writes where each window lies in its sound file (`id`, `sound`, `start_s`, `end_s`), `--recordings` writes one row per sound file in the columns of Recordings, and `--clock` takes a CSV with the clock time at the start of each sound file (`sound`, `time_start`), which fills `time_realworld`.

```bash
python inference.py --config config.yaml --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt --audio my_audio/ --out detections.parquet
```

Draw Figures 3 to 8 of the paper; Figures 1 and 2 are a drawing and a photo, not drawn by code.
`figure_3.py`, `figure_4.py` and `figure_5.py` need only the release; `figure_6.py`, `figure_7.py` and `figure_8.py` need the tables that `evaluate.py` writes in `out/`.

```bash
python figure_3.py --config config.yaml  # mel-spectrograms of the three types of eructation
python figure_4.py --config config.yaml  # eructations by animal and by section of the day in which they start, detections per hour
python figure_5.py --config config.yaml  # the three acoustic features on one eructation
python figure_6.py --config config.yaml  # features of eructations and window nulls in six octave bands
python figure_7.py --config config.yaml  # F1 of the four detectors, PC maps and silhouette tests
python figure_8.py --config config.yaml  # last-layer attention on example eructations
```

`make data train permute evaluate figures test` runs the whole pipeline with the settings in `config.yaml`.

## API

`api.py` serves the detector over HTTP from a Docker image.
The image holds the code and its pinned dependencies; it holds no weights and no data.

```bash
docker pull ghcr.io/niche-lab/cattle-eructation-audio:0.1.0
docker run --gpus all --shm-size=2g -p 127.0.0.1:8000:8000 -v $PWD/data:/data ghcr.io/niche-lab/cattle-eructation-audio:0.1.0
```

`docker build -t ghcr.io/niche-lab/cattle-eructation-audio:0.1.0 .` builds the image from this repository instead of pulling it.
If Docker refuses `--gpus all`, replace it with `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all`.
Every path in a request is a path inside the container, here under `/data`.
The image refuses a request path outside `/data`; the environment variable `ERUCTATION_DATA` names that folder.
The API has no login, so `-p 127.0.0.1:8000:8000` serves it to your own machine only.
Without `--gpus all` the API runs on the CPU.
Without `--shm-size=2g`, train makes its batches in the main process, which takes longer.
The first call that loads a detector downloads the SSLAM backbone.
The default weights, `Model_SetAll`, are the fold 1 detector, the first of its six versions; the first call that uses them downloads `model_SetAll_fold1.pt` from [Niche-Squad/cattle-eructation-detector](https://huggingface.co/Niche-Squad/cattle-eructation-detector).
Three environment variables change this: `ERUCTATION_WEIGHTS` names a local file that stands for `Model_SetAll`, `ERUCTATION_CONFIG` names another settings file, and `ERUCTATION_DEVICE` names the torch device.

| Endpoint | Argument | Type | Default | Meaning | Returns |
|---|---|---|---|---|---|
| `GET /info` | none | | | | Version of the detector, the label sets it learned, the sound it reads, the chunk length (5.12 s), the time step (160 ms) and the default threshold. |
| `POST /train` | `annotations` | path | required | Parquet file with the columns of SetRef, Set24 and Set26 (`id`, `trial`, `animal`, `sex`, `time_realworld`, `type`, `event`, `audio`): one row per window with its sound and its eructations; a column `split` (`train`, `val`, `test`) is used when present. | Path of the model weights, and precision, recall and F1 on val and test. |
| | `weights` | path | `SSLAM` | Model weights that the training starts from: `SSLAM` (the pre-trained SSLAM backbone), `Model_SetAll` (the released detector), or the path of a checkpoint of `train.py` or of `/train`. | |
| | `k` | integer | 6 | Number of folds by animal when the file has no column `split` (3 to 8). | |
| | `out` | path | `runs/<file name>` beside the file | Optional. Folder that receives `checkpoints/best.pt` and the 16 kHz copy of the windows. | |
| `POST /eval` | `annotations` | path | required | Parquet file with the columns of SetRef, Set24 and Set26. | Precision, recall, F1 and the false positive rate on the windows without eructation. |
| | `weights` | path | `Model_SetAll` | Model weights to score. | |
| | `conf` | number | 0.50 | Confidence threshold of a detection. | |
| `POST /detect` | `audio` | path | required | One sound file (WAV or FLAC) or a directory of sound files. | `detections`: one row per window with the columns of Infer24 and Infer26 except `audio`; also `places` (the sound file of each window and its span in that file), `recordings` (number of sound files read), `windows` (number of rows), `count` (number of detections) and `out`. |
| | `weights` | path | `Model_SetAll` | Model weights to run. | |
| | `conf` | number | 0.50 | Confidence threshold of a detection. | |
| | `out` | path | none | Optional. Parquet file that receives the rows with their sound. | |

```bash
curl localhost:8000/info
curl -X POST localhost:8000/train -H 'Content-Type: application/json' -d '{"annotations": "/data/Set26.parquet", "k": 6}'
curl -X POST localhost:8000/eval -H 'Content-Type: application/json' -d '{"annotations": "/data/SetRef.parquet", "conf": 0.5}'
curl -X POST localhost:8000/detect -H 'Content-Type: application/json' -d '{"audio": "/data/my_audio", "out": "/data/detections.parquet"}'
```

Train and eval read the eructations of a window from its `event`, in seconds from the start of its sound.
A file answers 422 when a `type` is not a window type, a window has no sound, or an id is there twice.
Train reads the column `split` of the rows.
It trains on `train` and reports the scores on `val` and `test`.
Without that column, train splits the animals into `k` folds with the fold search of `dataloader.py`: no animal falls in two folds, and the search evens the share of each trial and the number of eructations between the folds.
It then tests on fold 1, validates on fold 2, and trains on the other folds; every trial of the file needs at least `k` animals.
A detection starts where the probability rises above `conf` and ends where it falls below 0.40; a detection shorter than 0.10 s is dropped.
A detection is a true positive when its intersection over union with a labeled eructation is at least 0.30.
The false positive rate is the share of the time of the windows without eructation that lies inside detections, and it is `null` when the file has no such window.
Detect runs on your own sound files.
It puts each detection at the center of 20 s of its sound file and merges the spans that overlap, as in Infer24 and Infer26.
In its rows, `event` is in seconds from the start of the window, and `places` gives the sound file of each window, without its suffix, and the start and end of the window in that file.
It leaves `trial`, `animal` and `sex` empty and `time_realworld` null, because a sound file does not carry them.

Citation: see the dataset card at https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio.
License: MIT (see `LICENSE`).

<!-- gemma: 111999f3ec62 draft 2026-12-16 -->
