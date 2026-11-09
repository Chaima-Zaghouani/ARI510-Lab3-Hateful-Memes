# Code — Hateful Memes Multimodal Classification

This folder contains the Google Colab notebook for **ARI 510 Lab 3: Hateful Memes Multimodal Classification**.

## Notebook

**[`Lab3_Hateful_Memes.ipynb`](Lab3_Hateful_Memes.ipynb)** implements the complete experimental workflow using pretrained BERT text embeddings and ResNet-18 image embeddings. It includes dataset exploration, a human baseline, training and evaluation of three neural classifiers, two late-fusion approaches, a weighted-fusion experiment, and quantitative and visual error analysis.

## Experiments included

| Notebook section | Contents |
|---|---|
| Starter setup | Download the dataset; load the train, development, and test splits; compute or reload pretrained embeddings |
| Part 0 | Label distribution, sample memes, and a 20-example human baseline |
| Part 1 | Text-only classifier using 768-dimensional BERT features |
| Part 2 | Image-only classifier using 512-dimensional ResNet-18 features |
| Part 3 | Early fusion using concatenated 1,280-dimensional features |
| Part 4 | Equal-weight late fusion of text and image prediction probabilities |
| Part 5 | Graduate-level experiment comparing seven late-fusion weight combinations |
| Part 6 | Development-set comparison of all five approaches |
| Part 7 | Final evaluation of all five approaches on the held-out test set |
| Part 8 | Quantitative error analysis and visual inspection of representative memes |
| Part 9 | Final discussion, reflection, and limitations |

## Requirements

- Google Colab (GPU recommended for embedding extraction)
- Python with PyTorch, torchvision, transformers, pandas, NumPy, Matplotlib, scikit-learn, Pillow, and `huggingface_hub`
- Google Drive storage for embeddings, model checkpoints, and results
- Internet access for the initial dataset download and pretrained model weights

The notebook installs `huggingface_hub` in its dataset setup cell. Other packages must be available in the Colab environment or installed if missing.

## How to run

1. Open [`Lab3_Hateful_Memes.ipynb`](Lab3_Hateful_Memes.ipynb) in Google Colab and connect to a runtime (GPU recommended).
2. Run the initial setup cells to download the Hateful Memes dataset and load `train.jsonl`, `dev_seen.jsonl`, and `test_seen.jsonl`.
3. Mount Google Drive. Generate and save the complete BERT and ResNet-18 embeddings once by running the embedding section with `SUBSET = None`.
4. For later sessions, use the notebook's **Section 6** to reload the previously saved embeddings rather than recomputing them. Ensure the classifier definition and other required setup cells have been executed before dependent experiments.
5. Run Parts 0–9 in order. Training sections save checkpoints; later evaluation sections load those checkpoints and saved prediction files.
6. Review the figures and CSV outputs in Google Drive. The test set is reserved for final evaluation, not model selection.

**Important:** The notebook uses fixed Google Drive paths under `/content/drive/MyDrive/`. Adjust them if your Drive layout differs. It is a sequential experiment notebook, not a standalone script; later cells depend on variables and files produced by earlier cells.

## Data splits

| Split | Examples |
|---|---:|
| Training | 8,500 |
| Development | 500 |
| Test | 1,000 |

Class labels: `0` = not hateful; `1` = hateful. Dataset source and access details are documented in [`../dataset/README.md`](../dataset/README.md) once that file is added.

## Model and training configuration

The three trainable classifiers use a fully connected layer with 128 hidden units, ReLU activation, and one binary output logit. The notebook uses binary cross-entropy with logits, Adam optimization, a learning rate of `0.001`, batch size `64`, up to `30` epochs, and early stopping with patience `5` based on development loss. The experiments use seed `42`.

Late fusion combines probabilities from the separately trained text-only and image-only classifiers. The weighted-fusion experiment selects weights using development-set hateful-class F1; it does not train an additional neural network.

## Saved outputs

The notebook writes files to these Google Drive directories:

```text
MyDrive/
├── lab3_embeddings/                 # Saved text/image embeddings and split metadata
└── lab3_results/
    ├── models/                      # Best classifier checkpoints
    ├── training_history/            # Training metrics by epoch
    ├── sanity_checks/               # Small-subset overfitting results
    ├── human_baseline/              # Manual baseline predictions and metrics
    ├── fusion_features/             # Concatenated early-fusion features
    ├── evaluations/                 # Dev/test metrics, predictions, and comparisons
    └── figures/                     # Plots, confusion matrices, and error examples
```

The GitHub repository's `results/` folder contains selected figures and summary tables; it does not need to contain the full dataset, large embeddings, or checkpoint files.

## Final test results

| Approach | Accuracy | Hateful-class F1 | ROC-AUC |
|---|---:|---:|---:|
| Text-only | 0.6190 | 0.5279 | 0.6788 |
| Image-only | 0.5090 | 0.0354 | 0.5532 |
| **Early fusion** | **0.6200** | **0.5433** | 0.6733 |
| Late fusion (equal weights) | 0.5990 | 0.4312 | **0.6863** |
| Late fusion (development-selected weights) | 0.6190 | 0.5279 | 0.6788 |

Early fusion obtained the highest hateful-class F1. The development-selected late-fusion weights were `1.0` for text and `0.0` for images, so that approach matches text-only performance.

For figures, detailed analysis, and conclusions, see [`../results/`](../results/) and [`../report/`](../report/) after those folders are populated.

## Notes

- The notebook is based on the ARI 410/510 Lab 3 starter notebook and includes the completed experiments.
- The dataset contains potentially offensive material. The original images should not be redistributed without checking the dataset's usage conditions.
- Numerical results reflect the recorded experimental run; small differences may occur when rerunning training.

