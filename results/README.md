# Experimental Results

This folder contains figures and summary tables produced by the Google Colab notebook [`../code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb) for ARI 510 Lab 3: Hateful Memes Multimodal Classification.

## Folder structure

```text
results/
├── figures/       # Exported PNG plots and visual error-analysis examples
├── tables/        # Exported CSV summaries
└── README.md
```

The notebook saves its original outputs to `MyDrive/lab3_results/figures/` and `MyDrive/lab3_results/evaluations/`. Copy the selected files from those Google Drive directories into the corresponding GitHub folders. This repository does **not** need to contain model checkpoints, embedding tensors, or the full image dataset.

## Main findings

Five approaches were evaluated on the same 1,000-example held-out test split. The positive class is **hateful (1)**.

| Approach | Accuracy | Precision (hateful) | Recall (hateful) | F1 (hateful) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Text-only | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |
| Image-only | 0.5090 | 0.4737 | 0.0184 | 0.0354 | 0.3530 | 0.5532 |
| **Early fusion** | **0.6200** | 0.6608 | **0.4612** | **0.5433** | **0.6090** | 0.6733 |
| Late fusion (equal weights) | 0.5990 | **0.7070** | 0.3102 | 0.4312 | 0.5608 | **0.6863** |
| Late fusion (development-selected weights) | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |

Early fusion had the highest hateful-class F1 on the test split, although its improvement over text-only was modest. Equal-weight late fusion had the highest ROC-AUC. The development-selected late-fusion weights were **1.0 text / 0.0 image**, making that approach equivalent to text-only.

## Figures

Upload these PNG files from `MyDrive/lab3_results/figures/` into `results/figures/`. Once uploaded, the links below will work in GitHub.

### Dataset exploration and human baseline

| Figure | Description |
|---|---|
| [part0_label_distribution.png](figures/part0_label_distribution.png) | Class counts and percentages across train, development, and test splits. |
| [part0_human_baseline.png](figures/part0_human_baseline.png) | Manual classification baseline on 20 development memes (65% accuracy). |

### Text-only classifier

| Figure | Description |
|---|---|
| [part1_overfit_20_examples.png](figures/part1_overfit_20_examples.png) | Small-sample overfitting sanity check. |
| [part1_text_only_training_curves.png](figures/part1_text_only_training_curves.png) | Training/development loss and accuracy across epochs. |
| [part1_text_only_confusion_matrix.png](figures/part1_text_only_confusion_matrix.png) | Development-set confusion matrix. |

### Image-only classifier

| Figure | Description |
|---|---|
| [part2_image_only_overfit_20.png](figures/part2_image_only_overfit_20.png) | Small-sample overfitting sanity check. |
| [part2_image_only_training_curves.png](figures/part2_image_only_training_curves.png) | Training/development loss and accuracy. |
| [part2_image_only_confusion_matrix.png](figures/part2_image_only_confusion_matrix.png) | Development-set confusion matrix. |

### Early fusion classifier

| Figure | Description |
|---|---|
| [part3_early_fusion_overfit_20.png](figures/part3_early_fusion_overfit_20.png) | Small-sample overfitting sanity check. |
| [part3_early_fusion_training_curves.png](figures/part3_early_fusion_training_curves.png) | Training/development loss and accuracy. |
| [part3_early_fusion_confusion_matrix.png](figures/part3_early_fusion_confusion_matrix.png) | Development-set confusion matrix. |

### Fusion experiments and comparisons

| Figure | Description |
|---|---|
| [part4_late_fusion_confusion_matrix.png](figures/part4_late_fusion_confusion_matrix.png) | Equal-weight late fusion development confusion matrix. |
| [part5_weighted_late_fusion_performance.png](figures/part5_weighted_late_fusion_performance.png) | Graduate-level weight sweep: hateful-class F1 and ROC-AUC versus text weight. |
| [part6_five_model_dev_comparison.png](figures/part6_five_model_dev_comparison.png) | Development F1 and ROC-AUC comparison across five approaches. |
| [part7_all_five_test_confusion_matrices.png](figures/part7_all_five_test_confusion_matrices.png) | Confusion matrices for all five approaches on the held-out test split. |
| [part7_five_model_test_comparison.png](figures/part7_five_model_test_comparison.png) | Final test F1 and ROC-AUC comparison. |

### Qualitative error analysis

**Content warning:** These figures show original memes from the dataset, some of which contain hateful, offensive, or disturbing imagery or text. Consider whether the dataset's redistribution terms permit publishing these images in a public GitHub repository. If not, omit these four PNGs and refer to the analysis in the notebook/report instead.

| Figure | Description |
|---|---|
| [part8_false_negatives.png](figures/part8_false_negatives.png) | Hateful memes incorrectly predicted as non-hateful by early fusion. |
| [part8_false_positives.png](figures/part8_false_positives.png) | Non-hateful memes incorrectly predicted as hateful. |
| [part8_corrected_by_early_fusion.png](figures/part8_corrected_by_early_fusion.png) | Text-only errors corrected by early fusion. |
| [part8_new_errors_from_early_fusion.png](figures/part8_new_errors_from_early_fusion.png) | Correct text-only predictions changed into errors by early fusion. |

In the test error analysis, early fusion corrected **84** text-only errors but introduced **83** new errors.

## Recommended CSV tables

Copy these files from `MyDrive/lab3_results/evaluations/` into `results/tables/`:

| CSV file | Purpose |
|---|---|
| [`all_five_models_dev_comparison.csv`](tables/all_five_models_dev_comparison.csv) | Development metrics for all five approaches. |
| [`all_five_models_test_comparison.csv`](tables/all_five_models_test_comparison.csv) | Final held-out test metrics and confusion-matrix counts. |
| [`weighted_late_fusion_dev_experiment.csv`](tables/weighted_late_fusion_dev_experiment.csv) | Seven development-set fusion weight combinations. |
| [`weighted_late_fusion_best_weights.csv`](tables/weighted_late_fusion_best_weights.csv) | Selected weights for the final test evaluation. |

The detailed per-example prediction and error-analysis CSVs may contain original meme text. Check course and dataset sharing requirements before publishing them. They are not necessary for the summary tables above.

## Reproducing the results

1. Follow the dataset instructions in [`../dataset/README.md`](../dataset/README.md).
2. Open [`../code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb) in Google Colab.
3. Run the notebook in order, with Google Drive mounted and the dataset available at the notebook's expected location.
4. Export the generated figures and summary CSVs to this folder.

The notebook and final report contain the full methodology and interpretation. Results here are from the recorded experiment, not a claim of performance on other datasets.

