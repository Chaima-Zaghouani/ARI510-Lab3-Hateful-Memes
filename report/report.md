# Multimodal Hateful Meme Classification: Text, Image, and Fusion Approaches

**ARI 510 — Lab 3 (Graduate Student)**  
**University of Michigan–Flint · Fall 2026**  
**Student:** Chaima Zaghouani  
**Code:** [`code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb)

## Abstract

This report evaluates five classifiers on the Hateful Memes dataset: text-only, image-only, early fusion, equal-weight late fusion, and a graduate-track weighted late-fusion design change. Fixed pretrained BERT and ResNet-18 representations are used with small neural classifiers. Among the five evaluated approaches, early fusion achieved the highest held-out test hateful-class F1 (0.5433), compared with 0.5279 for text-only and 0.0354 for image-only. Equal-weight late fusion achieved the highest test ROC-AUC (0.6863). Development tuning of late-fusion weights selected 100% text, so that variant matched text-only. The modest gains and error analysis show that combining modalities can help without guaranteeing improvements.

## 1. Task and Part 0: Data Exploration

Each example contains meme text, an image, and a binary label (0 = not hateful, 1 = hateful). The dataset was constructed with confounders, including cases where text or images alone can be misleading. The experimental splits are `train.jsonl`, `dev_seen.jsonl`, and `test_seen.jsonl`.

| Split | Total | Not hateful | Hateful | Hateful fraction |
|---|---:|---:|---:|---:|
| Train | 8,500 | 5,481 | 3,019 | 35.52% |
| Dev | 500 | 253 | 247 | 49.40% |
| Test | 1,000 | 510 | 490 | 49.00% |

![Figure 1. Label distribution across splits.](../results/figures/part0_label_distribution.png)

The training set has a substantially smaller hateful fraction than the development and test sets. A classifier favoring the majority training label may appear accurate without recognizing hateful examples. I therefore compare hateful-class precision, recall and F1 alongside accuracy, macro F1 and ROC-AUC.

**Ten training memes inspected.** The notebook documents five hateful and five non-hateful training examples. Hateful examples included stereotypes about religion or ethnicity and references to historical events. Meme IDs 52479 and 81975 illustrated similar text paired with different images. Non-hateful examples included everyday humor and wordplay, such as IDs 97481 and 26183. Examples 58306 and 37615 were harder to interpret because political or historical context complicates the image/text relationship. These observations motivated testing multimodal fusion rather than relying only on the words or the picture.

**Human baseline (20 dev memes).** Without viewing ground-truth labels beforehand, I classified 20 development memes and obtained 13 correct, 7 incorrect: **65.00% accuracy**. The errors comprised four false positives and three false negatives. The notebook discusses IDs 43910 and 84362, which I predicted hateful but which were labeled not hateful. Both image and text were useful for judging context, although the small sample is not a reliable population-level human benchmark.

## 2. ARI 510 Hypothesis and Experimental Plan

**Initial expectation:** Because meme captions often contain strong semantic cues, I expected the text-only classifier to outperform the image-only classifier. I expected early fusion to improve hateful-class F1 modestly by adding visual context, rather than dramatically, because frozen pretrained features are not explicitly trained to align text and image regions. This is an expectation for the study, not a claim established by the results.

**Graduate design-change hypothesis (recorded in the notebook before the weight experiment):** Giving the stronger text classifier greater weight should improve hateful-class F1 over equal-weight late fusion. I planned to test predefined weights using only development predictions, select by hateful-class F1 (macro F1 as tie-breaker), and compare the selected method against both baseline fusion methods on the held-out test set.

## 3. Models, Training, and Model Selection

**Encoders.** BERT supplies a 768-dimensional last-layer [CLS] text representation. ResNet-18 supplies a 512-dimensional image feature vector after replacing the original ImageNet classification head with an identity layer. Removing the final layer preserves general-purpose visual features rather than 1,000 ImageNet category scores, which are not the target classes of this lab. Neither encoder is fine-tuned on these memes.

**Classifier.** A two-layer MLP uses `Linear(input_dim,128) → ReLU → Linear(128,1)` to produce a logit. Training uses `BCEWithLogitsLoss`, Adam (learning rate 0.001), batch size 64, seed 42, at most 30 epochs, and early stopping with patience 5 using development loss. At inference, logits are passed through sigmoid and thresholded at 0.5. Training and model/weight choices use train and dev only; the test set is held out until the final comparison.

| Model | Input size | Trainable parameters | Best epoch (dev loss) |
|---|---:|---:|---:|
| Text-only | 768 | 98,561 | 5 |
| Image-only | 512 | 65,793 | 1 |
| Early fusion | 1,280 | 164,097 | 3 |

**Sanity checks.** An untrained binary classifier should have BCE near ln(2) = 0.693. Initial losses were 0.6966 (text), 0.6896 (image), and 0.7007 (early fusion). All three classifiers reached 100% training accuracy when deliberately overfitting 20 balanced examples; this checks that the optimization pipeline can memorize a tiny sample, not that it generalizes. The text-only check is required; the image and early-fusion checks are additional.

**Training/dev curves.** Each trained model was monitored using loss curves. The best development-loss checkpoints occurred at epochs 5, 1, and 3 respectively, indicating that further fitting was not necessarily beneficial on unseen data.

![Figure 2. Text-only training and development curves.](../results/figures/part1_text_only_training_curves.png)

![Figure 3. Image-only training and development curves.](../results/figures/part2_image_only_training_curves.png)

![Figure 4. Early-fusion training and development curves.](../results/figures/part3_early_fusion_training_curves.png)

## 4. Fusion Methods and Graduate Design Change

**Early fusion:** concatenate the 768 text features and 512 image features to make a 1,280-dimensional vector, then train a new MLP on that vector.

**Equal-weight late fusion:** average the predicted hateful probabilities of the already-trained text and image models, `p = 0.5*p_text + 0.5*p_image`. This requires no additional model training.

**Graduate design change — weighted late fusion:** compute `p = w*p_text + (1-w)*p_image`. I evaluated seven text weights on the development set: 0, 0.25, 0.50, 0.60, 0.70, 0.80, and 1.00. The choice was based on hateful-class F1, with macro F1 as a tie-breaker; the test labels were not used for weight selection. The best F1 was 0.4410 at `w=1.0` (text 100%, image 0%). By comparison, equal weights gave F1 0.3714 and 80% text gave F1 0.4244. The 70% text setting had higher dev accuracy (0.5680), but F1 was the selected criterion. This design change improved over equal-weight late fusion on dev F1, **but did not outperform text-only**.

![Figure 5. Development weight-search results.](../results/figures/part5_weighted_late_fusion_performance.png)

## 5. Development-Set Comparison

All reported precision, recall, and F1 scores refer to the **hateful class (label 1)**. The always-not-hateful baseline predicts class 0 for every item. Its ROC-AUC is 0.5000 if evaluated with constant probability scores; its hateful-class precision is defined as 0 when no positive predictions are made.

| Approach | Accuracy | Precision | Recall | Hateful F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always not hateful | 0.5060 | 0.0000 | 0.0000 | 0.0000 | 0.3360 | 0.5000 |
| Text-only | 0.5640 | 0.6014 | 0.3482 | 0.4410 | 0.5418 | 0.6252 |
| Image-only | 0.5020 | 0.4000 | 0.0162 | 0.0311 | 0.3480 | 0.5317 |
| Early fusion | 0.5700 | 0.6013 | 0.3846 | 0.4691 | 0.5539 | 0.6216 |
| Equal-weight late fusion | 0.5600 | 0.6311 | 0.2632 | 0.3714 | 0.5165 | 0.6285 |
| Weighted late fusion | 0.5640 | 0.6014 | 0.3482 | 0.4410 | 0.5418 | 0.6252 |

*Baseline metrics are calculated analytically from the split labels and constant predictions; the other rows are the recorded notebook evaluations.* Early fusion achieved the highest dev hateful F1 (0.4691); equal-weight late fusion achieved the highest dev ROC-AUC (0.6285). Image-only barely identified hateful examples.

![Figure 6. Development-set model comparison.](../results/figures/part6_five_model_dev_comparison.png)

## 6. Final Held-Out Test Comparison

After development-only model and fusion selection, all five approaches were evaluated on the 1,000-item held-out test set. The same constant baseline is included for comparison.

| Approach | Accuracy | Precision | Recall | Hateful F1 | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always not hateful | 0.5100 | 0.0000 | 0.0000 | 0.0000 | 0.3377 | 0.5000 |
| Text-only | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |
| Image-only | 0.5090 | 0.4737 | 0.0184 | 0.0354 | 0.3530 | 0.5532 |
| Early fusion | 0.6200 | 0.6608 | 0.4612 | 0.5433 | 0.6090 | 0.6733 |
| Equal-weight late fusion | 0.5990 | 0.7070 | 0.3102 | 0.4312 | 0.5608 | 0.6863 |
| Weighted late fusion | 0.6190 | 0.6719 | 0.4347 | 0.5279 | 0.6043 | 0.6788 |

*The baseline row is derived from the known test label distribution, not from an additional trained model.* Early fusion obtained the best test hateful F1 (0.5433), macro F1 (0.6090), and accuracy (0.6200), but improved hateful F1 by only 0.0154 over text-only. Equal-weight late fusion had the highest precision (0.7070) and ROC-AUC (0.6863), illustrating the distinction between ranking quality and recall at a fixed 0.5 threshold.

![Figure 7. Five-model test comparison.](../results/figures/part7_five_model_test_comparison.png)

![Figure 8. Held-out test confusion matrices.](../results/figures/part7_all_five_test_confusion_matrices.png)

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Text-only | 406 | 104 | 277 | 213 |
| Image-only | 500 | 10 | 481 | 9 |
| Early fusion | 394 | 116 | 264 | 226 |
| Equal-weight late fusion | 447 | 63 | 338 | 152 |
| Weighted late fusion | 406 | 104 | 277 | 213 |

The image-only model found only 9 of 490 hateful memes, despite accuracy near 51%; this is why hateful-class recall and F1 are central to the comparison. Relative to text-only, early fusion found 13 more hateful memes but also made 12 additional false-positive predictions.

## 7. Discussion and Qualitative Error Analysis

The results support the expectation that text would outperform fixed image features. Early fusion slightly improved hateful-class F1 over text-only, but equal-weight late fusion reduced F1, and dev-selected weighted late fusion fell back to text-only. The graduate hypothesis was **partially supported**: text-dominant weights improved F1 relative to 50/50 fusion, yet no tested weighted combination beat text-only. This matters because the dataset intentionally contains cases where an image changes the meaning of the same text; simple frozen representations and averaging do not necessarily model such interactions.

The text-only model outperformed the always-not-hateful baseline in both dev and test accuracy and hateful F1. Image-only test accuracy (50.90%) was slightly **below** the constant baseline (51.00%), while its hateful recall was just 0.0184. Early fusion test accuracy (62.00%) was below the small human baseline of 65%, although that 20-example human sample is too small and differently sampled to support a strong human-versus-model conclusion. Hateful F1 and recall are particularly informative here because missing hateful examples is invisible to a majority-class accuracy score; macro F1 also helps reflect performance across both labels.

The frozen BERT and ResNet encoders were not trained specifically on hateful memes. Their downstream performance shows that general pretrained features contain useful signals, but it also reveals their limitations. ResNet features may encode objects and scenes without recognizing the social meaning of an overlaid caption, and concatenation alone does not learn fine-grained text-to-image correspondence.

**Error inspection (additional analysis).** Early fusion classified 620/1,000 test items correctly: 264 false negatives and 116 false positives. Compared with text-only, it corrected 84 mistakes and introduced 83 new mistakes. The notebook visually examined 12 representative memes across false negatives, false positives, corrected cases, and new errors. For example, meme 69423 (an image involving the KKK accompanied by text criticizing it) was correctly labeled non-hateful by text-only but incorrectly predicted hateful by early fusion. This is a plausible example of visual context misleading the fused classifier; it is not proof of the model's internal reasoning. Original meme images are not reproduced here because public redistribution permissions are not established.

## 8. Limitations and Possible Improvements

The model uses fixed encoders, simple MLPs, a fixed 0.5 threshold, and a limited dev set. The early-fusion model still missed 264 of 490 hateful test memes. Future work could evaluate fine-tuning, cross-modal attention, feature scaling, class-aware losses, and development-only threshold calibration. These are **suggestions, not completed experiments**.

## 9. Personal Reflection:

This lab helped me understand how different ways of combining text and image information can affect classification performance.
One important lesson was that adding more information does not automatically improve a model. I initially expected the image features to provide useful information alongside the text, but the image-only classifier performed much worse than the text-only classifier. Even in the weighted late fusion experiment, the best development result was obtained by giving all the weight to text.
I also learned why it is important to evaluate models using more than accuracy. For example, the image-only classifier achieved 50.90% test accuracy, but its hateful-class recall was only 0.0184. This means it identified very few hateful memes correctly, even though its accuracy was close to 51%.
Another useful lesson was the importance of sanity checks and early stopping. The classifiers were able to memorize 20 training examples, but their development performance remained limited. This helped me understand the difference between fitting the training data and generalizing to unseen examples.
The error analysis was especially interesting because it showed that early fusion could both correct and introduce errors. Looking at the actual memes helped me see how difficult it can be to interpret content that combines images, humor, sensitive language, and historical references.
If I continued this project, I would investigate better ways to model interactions between text and images, such as attention-based multimodal architectures. I would also explore feature normalization, class imbalance handling, and decision-threshold selection using the development set.
Overall, this lab gave me practical experience with multimodal classification, model evaluation, and error analysis. It also showed me that understanding why a model makes mistakes is just as important as improving its performance metrics.

## 10. Work Log Summary

The notebook records the following completed stages; it does not provide verified session dates or durations, so none are invented here.

| Stage | Recorded work |
|---|---|
| Exploration | Counted split labels; examined 10 training memes; classified 20 dev memes manually |
| Text classifier | Extracted BERT vectors; checked initial loss and 20-example overfit; trained and evaluated |
| Image classifier | Extracted ResNet-18 vectors; checked learning behavior; trained and evaluated |
| Early fusion | Concatenated embeddings; trained and evaluated multimodal classifier |
| Late fusion | Averaged trained unimodal probabilities |
| ARI 510 experiment | Evaluated seven development-set weight settings; selected using hateful F1 |
| Final evaluation | Compared five approaches on held-out test data |
| Error analysis | Inspected 12 representative memes; compared early-fusion/text-only disagreements |

## 11. Generative AI Use Statement (Required Structured Table)

| Phase | Used AI? | How (mode + what you asked) | How you checked / corrected / overrode it |
|---|---|---|---|
| Planning and understanding | Yes | Advice/feedback: Asked ChatGPT for guidance on organizing the GitHub repository and structuring the project files. | Reviewed the proposed organization and arranged the notebook, dataset information, results, and report into appropriate folders. |
| Coding and debugging | Yes | Creation and advice/feedback: Asked ChatGPT to help develop portions of code, identify coding errors, and suggest debugging corrections. | Executed code in Google Colab, inspected error messages, and verified the corrected code and experimental outputs. |
| Analysis and interpretation | Yes | Information and advice/feedback: Asked ChatGPT to explain evaluation metrics, compare model results, and review interpretations. | Checked the explanations against the experimental outputs, evaluation tables, and figures. |
| Report writing, formatting, editing | Yes | Creation and advice/feedback: Used ChatGPT for grammar correction, improving clarity, GitHub documentation, and assistance with report drafting and formatting. | Reviewed the report against the lab instructions, checked numerical results, and revised wording as needed. |

## 12. Reproducibility and References

- Notebook: [`../code/Lab3_Hateful_Memes.ipynb`](../code/Lab3_Hateful_Memes.ipynb)
- Dataset notes: [`../dataset/README.md`](../dataset/README.md)
- Results index: [`../results/README.md`](../results/README.md)
- Dev comparison: [`../results/tables/all_five_models_dev_comparison.csv`](../results/tables/all_five_models_dev_comparison.csv)
- Test comparison: [`../results/tables/all_five_models_test_comparison.csv`](../results/tables/all_five_models_test_comparison.csv)
- Weight experiment: [`../results/tables/weighted_late_fusion_dev_experiment.csv`](../results/tables/weighted_late_fusion_dev_experiment.csv)
- Dataset reference in the lab sheet: https://huggingface.co/datasets/neuralcatcher/hateful_memes
- Dataset mirror used in project documentation: https://huggingface.co/datasets/cs5242-hateful-memes/hateful-memes-data
- Course document: *ARI 410/510 Lab 3: Multimodal Classification with Pretrained Encoders*, University of Michigan–Flint, Fall 2026.
