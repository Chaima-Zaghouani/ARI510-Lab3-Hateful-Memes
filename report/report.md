# Multimodal Hateful Meme Classification: Text, Image, and Fusion Approaches

**Course:** ARI 510 — Lab 3  
**Project:** Hateful Memes Classification  
**Notebook:** [`../code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb)

## Abstract

This project evaluates whether combining textual and visual representations improves binary hateful meme classification. Using the Hateful Memes dataset (8,500 training, 500 development, and 1,000 test examples), I compared five approaches: text-only, image-only, early fusion, equal-weight late fusion, and development-tuned weighted late fusion. Frozen pretrained BERT and ResNet-18 encoders supplied 768-dimensional text and 512-dimensional image embeddings. On the held-out test set, early fusion achieved the highest hateful-class F1-score (0.5433) and accuracy (62.00%). Text-only was close behind (F1 = 0.5279), while image-only had very low hateful-class recall (0.0184). Equal-weight late fusion achieved the highest ROC-AUC (0.6863), but a lower hateful-class F1-score (0.4312). A graduate-level fusion-weight experiment selected text weight 1.0, producing the same results as text-only. Error analysis found that early fusion corrected 84 text-only mistakes but introduced 83 new errors. The findings illustrate that multimodal information can help, but simply adding image features does not guarantee better classification.

## 1. Introduction and Objective

Hateful memes may communicate meaning through both written text and visual content. Classifying them is challenging because the meaning of one modality may depend on the other. The objective of this lab is to compare unimodal classifiers with simple multimodal fusion strategies and examine their strengths, limitations, and classification errors.

The five evaluated approaches are:

1. **Text-only:** a classifier trained on BERT text embeddings.
2. **Image-only:** a classifier trained on ResNet-18 image embeddings.
3. **Early fusion:** a classifier trained on concatenated text and image embeddings.
4. **Equal-weight late fusion:** the mean of the text-only and image-only predicted probabilities.
5. **Weighted late fusion:** a development-set search over different text/image probability weights.

## 2. Dataset and Exploration

The project uses the [Hateful Memes dataset](https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data), as accessed in the accompanying notebook. Each example includes an image, text, and a binary label: **0 = not hateful** and **1 = hateful**.

| Split | Examples | Not hateful | Hateful |
|---|---:|---:|---:|
| Training | 8,500 | 5,481 (64.48%) | 3,019 (35.52%) |
| Development | 500 | 253 (50.60%) | 247 (49.40%) |
| Test | 1,000 | 510 (51.00%) | 490 (49.00%) |

The training split is more imbalanced than the development and test splits. An always-not-hateful baseline obtains 64.48% accuracy on training data but only 50.60% on development data, illustrating why accuracy alone is insufficient.

![Dataset label distribution](../results/figures/part0_label_distribution.png)

**Human baseline.** I manually classified 20 development examples and correctly labeled 13, for **65% accuracy**. This is a small informal reference, not a statistically reliable human performance estimate.

## 3. Methodology

### 3.1 Feature extraction

The notebook uses pretrained encoders to extract fixed-size representations:

- **Text:** BERT embeddings, 768 features per meme.
- **Image:** ResNet-18 embeddings, 512 features per meme.
- **Early fusion:** concatenated text and image embeddings, 1,280 features per meme.

The encoders provide features; the experiments train downstream classifiers rather than fine-tuning the pretrained encoders end-to-end.

### 3.2 Classifier architecture and training

Each trained classifier is a feedforward neural network with an input layer, a 128-unit hidden layer with ReLU activation, and a single output logit for binary classification. Training uses binary cross-entropy with logits and the Adam optimizer. The notebook configures a learning rate of 0.001, batch size of 64, maximum of 30 epochs, and early stopping with patience of five epochs based on development loss. Predictions use a 0.5 probability threshold.

| Trained classifier | Input features | Trainable parameters | Selected epoch |
|---|---:|---:|---:|
| Text-only | 768 | 98,561 | 5 |
| Image-only | 512 | 65,793 | 1 |
| Early fusion | 1,280 | 164,097 | 3 |

The two late-fusion approaches combine probabilities from the trained unimodal models; they do not train separate neural networks.

### 3.3 Sanity checks

The initial training losses were close to the approximately 0.693 expected for untrained binary classifiers: text-only **0.6966**, image-only **0.6896**, and early fusion **0.7007**. Each classifier also reached **100% training accuracy** when deliberately overfitted to a balanced set of 20 examples. These checks support that the training pipeline can learn a small sample; they do not establish generalization.

### 3.4 Fusion methods

**Early fusion** concatenates the feature vectors before classification:

\[
\mathbf{x}_{\mathrm{fusion}} = [\mathbf{x}_{\mathrm{text}};\mathbf{x}_{\mathrm{image}}] \in \mathbb{R}^{1280}.
\]

**Equal-weight late fusion** averages model probabilities:

\[
p_{\mathrm{equal}} = 0.5p_{\mathrm{text}} + 0.5p_{\mathrm{image}}.
\]

**Weighted late fusion** uses:

\[
p_{\mathrm{weighted}} = wp_{\mathrm{text}} + (1-w)p_{\mathrm{image}}.
\]

The graduate-level experiment tested text weights **0, 0.25, 0.5, 0.6, 0.7, 0.8, and 1.0**, selecting the weight with the best development hateful-class F1-score. The selected weight was **w = 1.0**, so weighted late fusion became identical to text-only for the final evaluation.

## 4. Development-Set Results

The following results were computed on the 500-example development set. Precision, recall, and F1 refer to the **hateful class (label 1)**.

| Approach | Accuracy | Precision | Recall | Hateful F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Text-only | 0.5640 | 0.6014 | 0.3482 | 0.4410 | 0.5418 | 0.6252 |
| Image-only | 0.5020 | 0.4000 | 0.0162 | 0.0311 | 0.3480 | 0.5317 |
| **Early fusion** | **0.5700** | 0.6013 | **0.3846** | **0.4691** | **0.5539** | 0.6216 |
| Equal-weight late fusion | 0.5600 | **0.6311** | 0.2632 | 0.3714 | 0.5165 | **0.6285** |
| Weighted late fusion | 0.5640 | 0.6014 | 0.3482 | 0.4410 | 0.5418 | 0.6252 |

Early fusion had the best development hateful-class F1-score (0.4691), while image-only detected very few hateful examples. Equal-weight late fusion had the highest development ROC-AUC (0.6285) but did not improve F1 over text-only.

![Five-model development comparison](../results/figures/part6_five_model_dev_comparison.png)

![Weighted late fusion experiment](../results/figures/part5_weighted_late_fusion_performance.png)

## 5. Held-Out Test Results

Model checkpoints and fusion weights were chosen using development data, then evaluated on the 1,000-example held-out test split.

| Approach | Accuracy | Precision | Recall | Hateful F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Text-only | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |
| Image-only | 0.5090 | 0.4737 | 0.0184 | 0.0354 | 0.3530 | 0.5532 |
| **Early fusion** | **0.6200** | 0.6608 | **0.4612** | **0.5433** | **0.6090** | 0.6733 |
| Equal-weight late fusion | 0.5990 | **0.7070** | 0.3102 | 0.4312 | 0.5608 | **0.6863** |
| Weighted late fusion | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |

Early fusion gave the best hateful-class F1 (0.5433), a **0.0154 absolute improvement** over text-only (0.5279). The accuracy difference was small: 62.00% versus 61.90%. Equal-weight late fusion achieved the highest precision and ROC-AUC but sacrificed recall. The image-only classifier reached 50.90% accuracy while identifying only 9 of the 490 hateful test memes, demonstrating why accuracy must be interpreted alongside class-specific metrics.

![Five-model test comparison](../results/figures/part7_five_model_test_comparison.png)

![Test confusion matrices](../results/figures/part7_all_five_test_confusion_matrices.png)

### 5.1 Confusion-matrix analysis

Each confusion matrix is arranged as `[[TN, FP], [FN, TP]]`:

| Approach | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Text-only | 406 | 104 | 277 | 213 |
| Image-only | 500 | 10 | 481 | 9 |
| Early fusion | 394 | 116 | 264 | 226 |
| Equal-weight late fusion | 447 | 63 | 338 | 152 |
| Weighted late fusion | 406 | 104 | 277 | 213 |

Early fusion identified 226 hateful memes, 13 more than text-only, but also generated 12 additional false positives. The improved recall is therefore accompanied by a precision trade-off.

## 6. Qualitative Error Analysis

I compared the early-fusion and text-only predictions on the held-out test set. Early fusion correctly classified **620** examples, with **264 false negatives** and **116 false positives**. Relative to text-only, it **corrected 84 errors** but **introduced 83 new errors**. This near balance explains the minimal difference in overall accuracy.

I visually examined 12 representative examples across four categories: false negatives, false positives, errors corrected by early fusion, and new errors introduced by early fusion. The notebook contains the original displays and prediction probabilities. Some examples depended on the relationship between visual context and wording, and others included sensitive historical imagery or criticism of hateful groups. For example, meme **69423** was correctly classified as not hateful by text-only but incorrectly classified as hateful by early fusion. This suggests that combining modalities can also introduce misleading signals. Such examples support possible interpretations of the errors, but do not prove their causes.

> **Image redistribution note:** The original meme images may have licensing or content restrictions. The qualitative figures can be viewed in the local notebook; only publish those figures in a public repository if redistribution is permitted.

## 7. Discussion

The strongest approach by hateful-class F1 was early fusion, but its advantage over text-only was modest. The image-only model's very low hateful recall indicates that these fixed visual embeddings were not effective by themselves for this dataset. Equal-weight late fusion offered better hateful-class precision and ROC-AUC, but lower recall and F1. The graduate-level experiment reinforced the weakness of the image-only contribution: development tuning selected **100% text probability**.

The results demonstrate that combining modalities is not automatically beneficial. Concatenating pretrained embeddings does not explicitly teach a model how specific words relate to visual regions, which may be important for memes that depend on irony, context, or contrast between text and image.

## 8. Limitations and Future Improvements

The early-fusion classifier still missed **264 of 490** hateful test examples. The experiment uses fixed pretrained features, relatively simple feedforward classifiers, and a 0.5 decision threshold. Training accuracy on a tiny subset did not translate to high development or test performance. Some examples are context-dependent or ambiguous.

Potential follow-up experiments include cross-modal attention, end-to-end encoder fine-tuning, feature normalization, class weighting, and development-only threshold selection. These are proposed improvements, **not experiments completed in this lab**.

## 9. Personal Reflection

This lab showed me that adding a second modality does not necessarily make a classifier better. I expected images to complement the text, but image-only performed poorly, and the best weighted late-fusion setting relied entirely on text. I also learned why it is important to evaluate recall, F1, and confusion matrices instead of accuracy alone. The small-set overfitting checks helped distinguish whether the model could learn from whether it generalized. Finally, comparing actual errors showed that early fusion could correct some mistakes while creating others. I would next investigate models that learn more direct interactions between text and image content.

## 10. Work Summary

| Stage | Work completed |
|---|---|
| Dataset exploration | Inspected class distributions and examples from the training split |
| Human baseline | Manually classified 20 development examples |
| Text-only | Extracted BERT features, checked training behavior, trained and evaluated classifier |
| Image-only | Extracted ResNet-18 features, checked training behavior, trained and evaluated classifier |
| Early fusion | Concatenated features, trained classifier, evaluated on development and test splits |
| Late fusion | Combined unimodal prediction probabilities using equal weights |
| Graduate experiment | Compared seven probability-weight settings using development F1 |
| Final evaluation | Compared all five approaches on the held-out test set |
| Error analysis | Compared text-only and early-fusion errors and inspected representative memes |
| Documentation | Organized notebook, figures, CSV summaries, and project report |

## 11. Reproducibility and Repository Files

- [Experiment notebook](../code/Lab3_Hateful_Memes.ipynb)
- [Code instructions](../code/README.md)
- [Dataset access and description](../dataset/README.md)
- [Results index](../results/README.md)
- [Development comparison CSV](../results/tables/all_five_models_dev_comparison.csv)
- [Test comparison CSV](../results/tables/all_five_models_test_comparison.csv)
- [Weighted fusion experiment CSV](../results/tables/weighted_late_fusion_dev_experiment.csv)

The notebook records the preprocessing, training, evaluation, and visual analysis. Dataset images and large model artifacts are not required to be committed to GitHub; follow the dataset access instructions and run the notebook in Google Colab to reproduce the workflow.

## 12. AI Assistance Disclosure

ChatGPT was used to assist with coding and debugging guidance, organization of experiments and repository files, and drafting/editing documentation. 

## Reference

- Hateful Memes dataset access: https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data

