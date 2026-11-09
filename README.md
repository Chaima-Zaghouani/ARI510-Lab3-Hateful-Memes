# ARI 510 – Lab 3: Multimodal Hateful Meme Classification

This repository contains my implementation of Lab 3 for ARI 510: Multimodal Classification with Pretrained Encoders.

The project investigates hateful meme classification using text and image features extracted from pretrained BERT and ResNet-18 models. Four approaches are evaluated: text-only classification, image-only classification, early fusion, and late fusion. An additional weighted late-fusion experiment is conducted as part of the graduate-level requirements.

## 1. Dataset

The project uses the Hateful Memes dataset, where each meme contains an image, associated text, and a binary label:

- **0:** Not hateful
- **1:** Hateful

| Split | Samples |
|---|---:|
| Training | 8,500 |
| Development | 500 |
| Test | 1,000 |

## 2. Methodology

The project compares the following approaches:

1. **Text-only:** BERT extracts 768-dimensional text embeddings, which are passed to a multilayer perceptron (MLP) classifier.
2. **Image-only:** ResNet-18 extracts 512-dimensional image embeddings, which are passed to an MLP classifier.
3. **Early fusion:** Text and image embeddings are concatenated into a 1,280-dimensional feature vector before classification.
4. **Late fusion:** Predictions from the text-only and image-only classifiers are combined by averaging their probabilities.
5. **Weighted late fusion (graduate experiment):** Different text/image weights are evaluated on the development set to investigate whether unequal weighting improves classification.

The pretrained encoders are frozen during training, while the MLP classification layers are trained.

## 3. Experimental Results

The following table summarizes the performance on the test set.

| Model | Accuracy | Hateful F1 | Macro F1 |
|---|---:|---:|---:|
| Always Not Hateful | 0.5100 | 0.0000 | 0.3377 |
| Text-only (BERT) | 0.6190 | 0.5279 | 0.6043 |
| Image-only (ResNet-18) | 0.5090 | 0.0354 | 0.3530 |
| Early Fusion | **0.6200** | **0.5433** | **0.6090** |
| Equal Late Fusion | 0.5990 | 0.4312 | 0.5608 |
| Weighted Late Fusion | 0.6190 | 0.5279 | 0.6043 |

Early fusion achieved the highest test accuracy and hateful-class F1-score among the evaluated approaches.

The weighted late-fusion experiment selected a text weight of 1.0 on the development set, producing the same predictions as the text-only classifier.

### Test Performance Comparison

![Test performance comparison](results/figures/part7_five_model_test_comparison.png)

### Graduate Experiment: Weighted Late Fusion

![Weighted late fusion performance](results/figures/part5_weighted_late_fusion_performance.png)

## 4. Repository Structure

```text
ARI510-Lab3-Hateful-Memes/
├── code/
│   └── Lab3_Hateful_Memes.ipynb
├── dataset/
├── results/
│   ├── figures/
│   └── tables/
├── report/
└── README.md
```

- **code/** – Google Colab notebook containing the implementation and experiments.
- **dataset/** – Dataset information and setup instructions.
- **results/figures/** – Generated plots, learning curves, and confusion matrices.
- **results/tables/** – Model comparison tables and weighted-fusion results.
- **report/** – Final lab report in PDF format.

## 5. How to Run

1. Open `code/Lab3_Hateful_Memes.ipynb` in Google Colab.
2. Prepare the Hateful Memes dataset according to the instructions in the `dataset/` folder.
3. Update the dataset and output paths in the notebook as needed.
4. Run the notebook cells in order to extract features, train the classifiers, and evaluate the models.
5. Review the generated figures and evaluation tables.

## 6. Key Findings

- Text-only classification performed substantially better than image-only classification.
- Early fusion provided a small improvement over the text-only baseline.
- Equal-weight late fusion did not improve performance over text-only classification.
- The graduate weighted-fusion experiment showed that the best development hateful-class F1-score was obtained by using text predictions alone.
- Accuracy alone was insufficient to evaluate model performance, particularly for the image-only classifier.

## 7. Report

The `report/` folder contains the complete ARI 510 Lab 3 report, including the methodology, experimental results, graduate-level experiment, discussion, error analysis, personal reflection, and generative AI usage disclosure.

## 8. Tools and Libraries

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- Torchvision
- Scikit-learn
- NumPy, Pandas, and Matplotlib

---

**Course:** ARI 510 – Fall 2026  
**Project:** Lab 3 – Multimodal Classification with Pretrained Encoders
