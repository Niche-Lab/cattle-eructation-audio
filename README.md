# cattle-eructation-audio

Code for the cattle eructation audio dataset on Hugging Face: [Niche-Squad/cattle-eructation-audio](https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio).
It splits the animals into folds, trains SSLAM frame detectors, runs the technical validation, and draws the figures.
All data are read from the Hugging Face release; every setting is in `config.yaml`.

## Datasets and models

| Dataset | Trial | Events | Count |
|---|---|---|---|
| SetRef | Trial24 | reference eructation labels (`burp_labeled`) in reviewed windows | 314 eructations, 298 windows, 27 animals |
| Set24 | Trial24 | eructation labels in reviewed windows, plus windows without eructation | 3,217 eructations, 4,230 windows, 30 animals |
| Set26 | Trial26 | eructation labels in reviewed windows, plus windows without eructation | 1,290 eructations, 1,669 windows, 12 animals |
| Infer24 | Trial24 | detections of Model_SetAll on the full recordings (`burp_inference`) | 248,797 detections, 30 animals |
| Infer26 | Trial26 | detections of Model_SetAll on the full recordings (`burp_inference`) | 67,896 detections, 12 animals |

| Model | Trained on |
|---|---|
| Model_SetRef | SetRef eructations; Trial24 windows without eructation |
| Model_Set24 | Set24 eructations; Trial24 windows without eructation |
| Model_Set26 | Set26 eructations; Trial26 windows without eructation |
| Model_SetAll | SetRef, Set24 and Set26 eructations; all windows without eructation |

Each model is trained six times, once per held-out fold (`folds.table` in `config.yaml`).
The backbone is SSLAM ([ta012/SSLAM_pretrain](https://huggingface.co/ta012/SSLAM_pretrain), MIT license), downloaded from Hugging Face at the pinned revision on first use.

## Usage

Install (Python 3.12):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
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

Cache the 16 kHz windows and print the folds:

```bash
python dataloader.py --config config.yaml --prepare --folds out/folds.csv
```

Train one detector on one fold (`SetAll` trains on all three label sets; `--permutation N` trains on shifted labels; `--dry-run` checks the data without training):

```bash
python train.py --config config.yaml --label-set Set24 --fold 1 --out runs/
```

Score the runs and run the technical validation (steps: `scores`, `features`, `embedding`, `attention`):

```bash
python evaluate.py --config config.yaml --runs runs/ --out out/ --steps scores,features,embedding,attention
```

Detect eructations in new recordings with a trained detector (writes the Infer24/Infer26 columns):

```bash
python inference.py --config config.yaml --checkpoint runs/SetAll/p0/f1/checkpoints/best.pt --audio recordings/ --out detections.parquet --trial Trial24
```

Figures (read `out/`):

```bash
python figure_3.py --config config.yaml  # labels by animal and time of day, detections per hour
python figure_4.py --config config.yaml  # the three acoustic features on one eructation
python figure_5.py --config config.yaml  # features of eructations and window nulls in six octave bands
python figure_6.py --config config.yaml  # F1 of the four detectors, PC maps and silhouette tests
python figure_7.py --config config.yaml  # last-layer attention on example eructations
```

`make data train permute evaluate figures test` runs the whole pipeline with the settings in `config.yaml`.

Citation: see the dataset card at https://huggingface.co/datasets/Niche-Squad/cattle-eructation-audio.
License: MIT (see `LICENSE`).
