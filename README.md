# cattle-eructation-audio

Code for the cattle eructation audio dataset on Hugging Face: [Niche-Squad/cattle-eructation-audio](https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio).
It loads the windows, splits the animals into folds, trains SSLAM frame detectors, runs the technical validation, detects eructations in your own sound files, and draws the figures.
All data are read from the Hugging Face release; every setting is in `config.yaml`.
The release holds the reviewed windows as sound and the detections as rows; the one-hour recordings of the two trials are not released.

## Datasets and models

| Dataset | Trial | Events | Count |
|---|---|---|---|
| SetRef | Trial24 | eructations of Trial24 accepted by at least four of five raters (`burp_labeled`), in reviewed windows | 322 eructations, 312 windows, 27 animals |
| Set24 | Trial24 | eructation labels in reviewed windows, plus windows without eructation | 3,274 eructations, 4,290 windows, 30 animals |
| Set26 | Trial26 | eructation labels in reviewed windows, plus windows without eructation | 1,296 eructations, 1,673 windows, 12 animals |
| Infer24 | Trial24 | detections of Model_SetAll on the one-hour recordings (`burp_inference`) | 259,831 detections, 30 animals |
| Infer26 | Trial26 | detections of Model_SetAll on the one-hour recordings (`burp_inference`) | 69,869 detections, 12 animals |

Every file has the same columns, except that Infer24 and Infer26 have no `audio`.

| Column | Type | Meaning |
|---|---|---|
| `id` | text | Identifier of the row: the name of its file and a number, such as `Set24-000003`. |
| `trial` | text | `Trial24` or `Trial26`. |
| `animal` | text | Tag of the animal. |
| `sex` | text | `Heifer` or `Steer`. |
| `time_realworld` | timestamp | Clock time at the start of the event. |
| `type` | text | `window_burp` (reviewed window with eructation), `window_background` (reviewed window without eructation), `burp_labeled` (labeled eructation) or `burp_inference` (detection). |
| `window` | text | Identifier of the reviewed window that holds the event; a window names itself. For a detection, the name of the sound file it was found in, which in Infer24 and Infer26 is a one-hour recording. |
| `event` | two numbers | Onset and offset of the event, in seconds from the start of its window. |
| `confidence_score` | number | Score of a detection, from 0.50 to 1; empty in the other rows. |
| `audio` | FLAC bytes and path | Sound of a window at 8 kHz, with the path `<id>.flac`; empty in the eructation rows. |

The `event` of a window is 0 and the length of the window.
An eructation and its window are rows of the same file, except 33 eructations of Set24 whose window is a row of SetRef.
The `event` of a detection counts from the start of the sound file that `window` names.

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

Cut one eructation out of the sound of its window; its `event` is its place in that sound:

```python
import io

import soundfile as sf

windows = table.set_index("id")
burp = table[table["type"] == "burp_labeled"].iloc[0]
samples, rate = sf.read(io.BytesIO(windows.loc[burp["window"], "audio"]["bytes"]))
onset, offset = burp["event"]
clip = samples[round(onset * rate) : round(offset * rate)]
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
The output has the columns of Infer24 and Infer26: `window` is the name of the sound file without its suffix, and `event` is in seconds from the start of that file.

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
| `POST /train` | `annotations` | path | required | Parquet file with the columns of the release (`id`, `trial`, `animal`, `sex`, `time_realworld`, `type`, `window`, `event`, `confidence_score`, `audio`): window rows with their sound, and eructation rows that name their window; a column `split` (`train`, `val`, `test`) is used when present. | Path of the model weights, and precision, recall and F1 on val and test. |
| | `k` | integer | 6 | Number of folds by animal when the file has no column `split` (3 to 8). | |
| | `out` | path | `runs/<file name>` beside the file | Optional. Folder that receives `checkpoints/best.pt` and the 16 kHz copy of the windows. | |
| `POST /eval` | `weights` | path | `Model_SetAll` | Model weights to score. | Precision, recall, F1 and the false positive rate on the windows without eructation. |
| | `annotations` | path | required | Parquet file with the columns of the release. | |
| | `conf` | number | 0.50 | Confidence threshold of a detection. | |
| `POST /detect` | `weights` | path | `Model_SetAll` | Model weights to run. | `detections`: one row per detection with the columns of the release except `audio`, of type `burp_inference`; also `recordings` (number of sound files read), `count` (number of detections) and `out`. |
| | `conf` | number | 0.50 | Confidence threshold of a detection. | |
| | `audio` | path | required | One sound file (WAV or FLAC) or a directory of sound files. | |
| | `out` | path | none | Optional. Parquet file that also receives the rows. | |

```bash
curl localhost:8000/info
curl -X POST localhost:8000/train -H 'Content-Type: application/json' -d '{"annotations": "/data/Set26.parquet", "k": 6}'
curl -X POST localhost:8000/eval -H 'Content-Type: application/json' -d '{"annotations": "/data/SetRef.parquet", "conf": 0.5}'
curl -X POST localhost:8000/detect -H 'Content-Type: application/json' -d '{"audio": "/data/my_audio", "out": "/data/detections.parquet"}'
```

Train and eval join an eructation to the window row that it names in `window`, and read its place in the sound of that window from `event`.
An eructation whose window is not a row of the file is left out; this happens to the 33 eructations of Set24 whose window is a row of SetRef when `Set24.parquet` is sent alone.
Train reads the column `split` of the window rows; an eructation follows its window.
It trains on `train` and reports the scores on `val` and `test`.
Without that column, train splits the animals into `k` folds with the fold search of `dataloader.py`: no animal falls in two folds, and the search evens the share of each trial and the number of eructations between the folds.
It then tests on fold 1, validates on fold 2, and trains on the other folds; every trial of the file needs at least `k` animals.
A detection starts where the probability rises above `conf` and ends where it falls below 0.40; a detection shorter than 0.10 s is dropped.
A detection is a true positive when its intersection over union with a labeled eructation is at least 0.30.
The false positive rate is the share of the time of the windows without eructation that lies inside detections, and it is `null` when the file has no such window.
Detect runs on your own sound files.
In its rows, `window` is the name of the sound file without its suffix and `event` is in seconds from the start of that file.
It leaves `trial`, `animal` and `sex` empty and `time_realworld` null, because a sound file does not carry them.

Citation: see the dataset card at https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio.
License: MIT (see `LICENSE`).
