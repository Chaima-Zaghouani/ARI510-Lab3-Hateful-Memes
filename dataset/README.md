# Dataset — Hateful Memes

This directory documents the dataset used in **ARI 510 Lab 3: Multimodal Hateful Meme Classification**. The original images and annotations are **not redistributed** in this GitHub repository.

## Dataset source

- **Dataset download used in the notebook:** [Hateful Memes data on Hugging Face](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data)
- **Original challenge:** [Hateful Memes Challenge](https://www.drivendata.org/competitions/64/hateful-memes/)

The dataset contains memes combining images and text, with binary labels: **0 = not hateful** and **1 = hateful**. Some examples contain offensive or disturbing content.

## Splits used

| Split | Annotation file | Examples | Not hateful (0) | Hateful (1) |
|---|---|---:|---:|---:|
| Training | `train.jsonl` | 8,500 | 5,481 | 3,019 |
| Development | `dev_seen.jsonl` | 500 | 253 | 247 |
| Test | `test_seen.jsonl` | 1,000 | 510 | 490 |
| **Total** | | **10,000** | **6,244** | **3,756** |

These are the splits evaluated in this project; they should not be confused with the dataset's separate `dev_unseen` or `test_unseen` files.

## Download in Google Colab

The project notebook uses the Hugging Face Hub to download the data into a local `hateful_memes/` folder:

```python
!pip install -q huggingface_hub

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="cs5242-hateful-memes/hateful-memes-data",
    repo_type="dataset",
    local_dir="hateful_memes",
    ignore_patterns=["data/**"],
)
```

The notebook then reads the annotations:

```python
import os
import pandas as pd

DATA = "hateful_memes"

def load_split(filename):
    df = pd.read_json(os.path.join(DATA, filename), lines=True)
    df["path"] = df["img"].apply(lambda p: os.path.join(DATA, p))
    return df

train = load_split("train.jsonl")
dev = load_split("dev_seen.jsonl")
test = load_split("test_seen.jsonl")
```

Images are referenced by the `img` field in each JSONL record, typically under `hateful_memes/img/`. The local download is temporary in Colab; the notebook saves extracted BERT and ResNet-18 embeddings to Google Drive for reuse.

## Use in this project

- **Text:** 768-dimensional BERT embeddings.
- **Images:** 512-dimensional ResNet-18 embeddings.
- **Early fusion:** concatenated 1,280-dimensional text and image features.
- **Late fusion:** combinations of predictions from separately trained text and image classifiers.

The test split is reserved for final evaluation, not for training or selecting fusion weights.

## Data access, licensing, and responsible use

The dataset is linked rather than copied into this repository. Consult the [dataset repository](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data) and the [original challenge](https://www.drivendata.org/competitions/64/hateful-memes/) for current access conditions, licenses, and permitted uses before downloading or redistributing any files. Do not assume that the license for this project's code also applies to the dataset.

**Content warning:** Some memes contain hateful, discriminatory, or otherwise offensive material. They are used here strictly for academic classification research and error analysis.

## Related files

- [`../code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb) — data loading, feature extraction, training, and evaluation.
- [`../results/`](../results/) — figures and evaluation tables.
- [`../report/report.md`](../report/report.md) — experimental methodology and discussion.

