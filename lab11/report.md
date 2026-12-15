# Lab 11: Robust, Secure and Responsible AI

## 1. Goal

I tested how my deployed Fashion-MNIST model degrades under noise, blur, brightness changes and adversarial attacks. I defended it with adversarial training and measured the clean-versus-robust trade-off. I measured group fairness of an income classifier on the Adult dataset and evaluated two mitigations. I wrote a model card for the deployed model and hardened my individual project against its most serious weakness. As the optional stretch, I simulated bit flips in quantized weights.

## 2. Method

Run everything from the repository root with `.\.venv\Scripts\python.exe lab11\src\run_lab.py`. Labs 4 and 7 must have been run first: the deployed model is the Lab 7 checkpoint, and the fairness study uses the cleaned Lab 4 data. The settings follow the earlier labs: CPU, seed 42, 4 intra-op threads and 1 inter-op thread. Package versions are in [versions.txt](results/versions.txt).

### Models

All images are in the pixel range [0, 1]. The normalization is the first layer of each model, so corruptions, attack steps and clipping act on real pixel values.

| Model | Description |
| --- | --- |
| **Deployed** | The Lab 7/8 50% filter-pruned CNN served by the Lab 10 service (476,474 parameters). |
| **Standard** | The same architecture trained from scratch in [train_models.py](src/train_models.py) with the Lab 7 recipe: 10 epochs, Adam 0.001, batch 128, seed 42, 55,000 training images. |
| **Adversarial** | The same architecture, recipe and data order, but each batch of 128 clean images is joined by its 128 FGSM copies (ε = 0.03). The loss is the mean over all 256, so training is 50% clean and 50% adversarial. The FGSM copies are generated with dropout off. |

The standard model is the control: the two trained models differ only in the adversarial half of each batch.

### Corruptions and attacks

[robustness.py](src/robustness.py) evaluates the three models on all 10,000 test images.
- **Gaussian noise:** σ = 0, 0.05, 0.1, 0.2, then clipping to [0, 1]. The noise is seeded.
- **Gaussian blur:** radius (standard deviation in pixels) 0, 1, 2, kernel size 2⌈3r⌉ + 1.
- **Brightness:** multiplication by 0.5, 0.75, 1.0, 1.25, 1.5, then clipping.
- **FGSM:** the gradient of the cross-entropy loss with respect to the input; `x_adv = clip(x + ε · sign(grad), 0, 1)` for ε = 0, 0.01, 0.02, 0.05, 0.1.
- **PGD-10:** as a check that FGSM robustness is real and not gradient masking, a 10-step attack: seeded random start inside the ε-box, steps of ε/4, projection to the box and [0, 1] after each step.

[corruption_examples.png](results/corruption_examples.png) shows one test image under each corruption.

### Fairness

[fairness.py](src/fairness.py) uses the cleaned Lab 4 Adult data: the Lab 4 training split (34,155 rows) and the untouched test split (14,653 rows). 20% of the training split, stratified by label, is held out as validation for choosing thresholds. The classifier is the Lab 4 Logistic Regression (liblinear, C = 1), with standardized numeric features and one-hot categories. **Sex and race are used for evaluation only**: they are removed from the inputs.

For each sex and race group I report accuracy, positive rate, true positive rate (TPR) and false positive rate (FPR), where "positive" means a predicted income above $50K.
- **Demographic parity difference (DPD):** max − min positive rate over groups.
- **Equalized odds difference (EOD):** max(TPR range, FPR range).

Each difference has a 95% bootstrap interval (1,000 resamples of the test split).

Two mitigations were applied, both for sex:
1. **Reweighting** (Kamiran and Calders). Each training row gets weight P(sex) · P(label) / P(sex, label). Female high earners, who are rare, get weight 2.12, and male high earners 0.79 ([reweighting_weights.csv](results/reweighting_weights.csv)). The model still never sees sex as an input.
2. **Per-group thresholds** on the unaware model. A grid of thresholds from 0.05 to 0.95 for each sex is searched on validation. The pair with the lowest sex EOD is chosen, subject to validation accuracy and F1 each falling by at most 0.01. This uses sex at decision time.

### Bit flips (stretch)

[bit_flips.py](src/bit_flips.py) quantizes every convolution and linear weight of the deployed model to symmetric per-tensor INT8. Accuracy with INT8 weights is 93.15%, against 93.13% in FP32. For each bit position 0–7 of the two's-complement code, it flips that bit in 10, 100 or 1,000 randomly chosen weights out of 476,208, then measures test accuracy. Each setting has 10 seeded trials.

## 3. Results

### 1. Corruption robustness

| Corruption | Level | Deployed | Standard | Adversarial |
| --- | --- | --- | --- | --- |
| none | | 93.13% | 92.53% | 91.24% |
| Gaussian noise | σ = 0.05 | 89.50% | 90.64% | 91.08% |
| | σ = 0.1 | 77.67% | 85.19% | 90.10% |
| | σ = 0.2 | 37.73% | 56.94% | 69.78% |
| Blur | radius 1 | 84.95% | 80.75% | 84.84% |
| | radius 2 | 50.82% | 49.24% | 59.07% |
| Brightness | × 0.5 | 88.24% | 87.57% | 86.25% |
| | × 0.75 | 92.15% | 91.00% | 90.23% |
| | × 1.25 | 92.39% | 91.07% | 91.12% |
| | × 1.5 | 91.30% | 89.31% | 91.09% |

![Robustness curves](results/robustness_curves.png)

Details: [corruption.csv](results/corruption.csv) and per class in [per_class.csv](results/per_class.csv).

- **Noise is the most damaging corruption.** At σ = 0.2 the deployed model drops to 37.7%. The model does not just get less certain: it predicts Bag for 44% and Shirt for 36% of all noisy images, whatever they show. Images of trousers and bags survive best (75% and 96% correct), while pullovers and T-shirts are almost always wrong (2% and 4%).
- **Blur removes the edges and textures that separate similar classes.** Radius 2 halves the accuracy of every model.
- **Brightness hardly matters.** Fashion-MNIST has a black background, so multiplying keeps the background black and only changes contrast. Darkening by half costs 5 points; brightening saturates a few pixels and costs at most 2 points.
- **The deployed model is the least robust to noise.** It was pruned and fine-tuned for clean accuracy. Pruning half the filters removed spare capacity that averaged out noise: at σ = 0.1 it is 7.5 points behind the standard model of the same size, which was trained from scratch. Clean accuracy alone would not have shown this.

### 2. FGSM attack and adversarial training

| Attack | ε | Deployed | Standard | Adversarial |
| --- | --- | --- | --- | --- |
| none | 0 | 93.13% | 92.53% | **91.24%** |
| FGSM | 0.01 | 77.57% | 79.72% | 88.92% |
| FGSM | 0.02 | 62.30% | 65.06% | 86.42% |
| FGSM | 0.05 | 36.15% | 35.75% | **78.95%** |
| FGSM | 0.1 | 18.66% | 15.70% | 63.24% |
| PGD-10 | 0.01 | 72.85% | 76.50% | 88.75% |
| PGD-10 | 0.02 | 48.57% | 54.62% | 85.80% |
| PGD-10 | 0.05 | 9.23% | 9.72% | **74.49%** |
| PGD-10 | 0.1 | 0.00% | 0.00% | 30.37% |

![Adversarial trade-off](results/adversarial_tradeoff.png)

Details: [adversarial.csv](results/adversarial.csv) and [training_history.csv](results/training_history.csv).

- **Small, invisible changes break normal models.** ε = 0.01 changes each pixel by at most 2.55 of 255 grey levels, yet costs the deployed model 15.6 points. At ε = 0.05 a 10-step attack leaves 9%, and at ε = 0.1 every image is misclassified. The image at ε = 0.1 still looks like an ankle boot to a person, but the model sees a bag ([corruption_examples.png](results/corruption_examples.png)).
- **Adversarial training buys robustness for a little clean accuracy.** Compared with the standard model, it gives up **1.3 points** of clean accuracy (92.53% → 91.24%) and gains **43 points** under FGSM at ε = 0.05 (35.8% → 79.0%) and **65 points** under PGD-10 (9.7% → 74.5%). The training curves show the cost from the first epoch: the clean validation accuracy of the adversarial model stays about 1–2 points below the standard model.
- **The robustness is real, not gradient masking.** PGD is stronger than FGSM for every model, and the adversarial model still keeps 74.5% at ε = 0.05 under PGD. If the defence only hid the gradient, the iterated attack would have broken it.
- **Robustness has a range.** The model was trained at ε = 0.03. It holds up to about 0.05 and degrades beyond that: 30% under PGD at ε = 0.1.
- **Side effect: it also resists noise and blur.** At σ = 0.2 the adversarial model reaches 69.8%, against 56.9% for the standard model; at radius 2, 59.1% against 49.2%. Training on worst-case perturbations makes the model rely on coarser shapes. Brightness × 0.5 is the one case where it is slightly worse.
- **Cost.** One epoch took 106 s instead of 43 s (median), because each batch needs an extra forward and backward pass to build the FGSM copies and the model trains on twice as many images.

The adversarial model is a candidate to replace the deployed one when inputs may be manipulated. In a pure catalogue setting, 1.9 points of clean accuracy (93.13% → 91.24%) is a real loss, so the choice depends on the threat model.

### 3. Fairness on Adult

| Variant | Accuracy | F1 | Sex DPD [95% CI] | Sex EOD [95% CI] | Race DPD | Race EOD |
| --- | --- | --- | --- | --- | --- | --- |
| Sex and race as inputs (Lab 4 style) | 85.72% | 0.672 | 0.186 [0.174, 0.197] | 0.103 [0.075, 0.147] | 0.210 | 0.251 |
| **Unaware baseline** (sex, race removed) | 85.66% | 0.670 | 0.181 [0.169, 0.192] | 0.098 [0.069, 0.142] | 0.178 | 0.183 |
| Reweighting | 85.03% | 0.644 | 0.104 [0.091, 0.116] | 0.121 [0.078, 0.167] | 0.170 | 0.285 |
| **Per-group thresholds** (Female 0.38, Male 0.53) | 85.27% | 0.658 | 0.136 [0.124, 0.148] | **0.044** [0.038, 0.084] | 0.186 | 0.285 |
| Per-group thresholds without F1 limit (0.55, 0.66) | 84.61% | 0.587 | 0.101 [0.090, 0.112] | 0.030 [0.021, 0.077] | 0.111 | 0.102 |

| Sex group (test) | n | True >50K rate | Variant | Accuracy | Positive rate | TPR | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Female | 4,867 | 10.6% | unaware baseline | 93.10% | 7.40% | 0.523 | 0.021 |
| Male | 9,786 | 30.6% | unaware baseline | 81.96% | 25.45% | 0.621 | 0.093 |
| Female | 4,867 | 10.6% | reweighting | 92.36% | 11.26% | 0.671 | 0.046 |
| Male | 9,786 | 30.6% | reweighting | 81.38% | 21.62% | 0.549 | 0.070 |
| Female | 4,867 | 10.6% | per-group thresholds | 92.60% | 10.03% | 0.624 | 0.038 |
| Male | 9,786 | 30.6% | per-group thresholds | 81.63% | 23.65% | 0.586 | 0.083 |

![Fairness](results/fairness.png)

All groups and variants are in [fairness_groups.csv](results/fairness_groups.csv) and the summary in [fairness_summary.csv](results/fairness_summary.csv).

- **Removing sex and race does not remove the disparity.** The unaware model predicts high income for 25.5% of men and 7.4% of women (DPD 0.18). It finds sex through proxies such as relationship (Husband, Wife) and marital status. Among women who really earn more than $50K, it recognizes 52%; among men, 62%.
- **Part of the positive-rate gap is in the data.** 30.6% of men and 10.6% of women in the test split earn more than $50K. A perfect classifier would still have a DPD of 0.20, so demographic parity and accuracy cannot both be reached here. Equalized odds, which compares error rates within the same true outcome, is the more meaningful target for this task.
- **Reweighting over-corrects.** It halves the DPD (0.18 → 0.10) but reverses the TPR gap: women now get 0.67 and men 0.55. The EOD rises to 0.12, and accuracy falls by 0.6 points.
- **Per-group thresholds are the better mitigation for equalized odds.** Lowering the threshold for women to 0.38 and raising it slightly for men to 0.53 cuts the sex EOD from 0.098 to **0.044**, for 0.4 points of accuracy and 0.012 of F1. Female TPR rose from 0.52 to 0.62 while male TPR fell from 0.62 to 0.59, so the gap closed mostly by improving the disadvantaged group. The DPD also fell, to 0.14.
- **Levelling down.** My first search limited only the accuracy loss. It found an even lower EOD (0.030) by raising both thresholds, which reduced the TPR of men to 0.45 and of women to 0.48. Accuracy hardly moved (−1 point) because high earners are a minority, but F1 fell from 0.67 to 0.59: equal, but worse for everyone. I therefore added the F1 limit. The accuracy-only result is kept in the table to show why a fairness metric must never be optimized alone.
- **Trade-off.** Per-group thresholds use sex at decision time. In many settings this is legally sensitive, even though it is used to reduce a disparity. Reweighting avoids that but did not reach equalized odds. Neither mitigation changes the data, which reflect historical income inequality.
- **Race results are too noisy to rank the mitigations.** The Amer-Indian-Eskimo and Other groups have only 141 and 117 test rows, with 17 and 19 high earners. One person changes their TPR by about 6 points. This is why the race EOD intervals reach 0.43–0.60. Between the two large groups, White and Black, the per-group-threshold model has TPR 0.60 against 0.51 and FPR 0.068 against 0.042. A sex mitigation does not fix race disparities; that would need its own analysis and more data for small groups.

### 4. Model card

[model_card.md](model_card.md) documents the deployed `fashion-cnn-filters50-onnx-v1`:
- intended and out-of-scope uses;
- the Fashion-MNIST data and its bias toward one Western shop;
- accuracy per class and under corruption, attack and bit flips;
- limitations: noise, adversarial inputs, no "unknown" class;
- ethical considerations: indirect harms to sellers, representation of non-Western clothing, security, privacy and energy.

The existing [project model card](../project/model_card.md) was updated with the hardened project model.

### 5. Project hardening

[harden.py](../project/src/harden.py) applies a corruption test and an error-slice analysis to my SMS spam MLP, the Lab 10 deployed prototype. The test split has 776 messages, 98 of them spam. [corruptions.py](../project/src/corruptions.py) defines four seeded text corruptions:
- **typos:** each letter is deleted, swapped with the next character or replaced, with probability 0.02, 0.05 or 0.1;
- **leetspeak:** a, e, i, o, s, t become 4, 3, 1, 0, 5, 7 with probability 0.1, 0.25 or 0.5;
- **spacing:** words of 3 or more letters are written with spaces between the letters (`F R E E`), with probability 0.1, 0.25 or 0.5;
- **uppercase:** the whole message in capitals.

**Corruption test (Lab 8 model):**

| Corruption | Rate | Spam F1 | Recall | Missed spam (of 98) |
| --- | --- | --- | --- | --- |
| none | | 0.952 | 0.908 | 9 |
| typos | 0.1 | 0.883 | 0.806 | 19 |
| leetspeak | 0.25 | 0.900 | 0.827 | 17 |
| leetspeak | 0.5 | **0.795** | **0.673** | **32** |
| spacing | 0.5 | 0.876 | 0.796 | 20 |
| uppercase | all | 0.952 | 0.908 | 9 |

**Error slices (clean test, Lab 8 model):**

| Slice | Messages | Spam | Errors | Recall |
| --- | --- | --- | --- | --- |
| all messages | 776 | 98 | 9 | 0.908 |
| contains a long number (phone, short code) | 79 | 79 | 3 | 0.962 |
| contains a URL | 16 | 15 | 0 | 1.000 |
| **no long number, URL or currency sign** | 689 | 14 | 5 | **0.643** |
| length 50–160 characters | 405 | 90 | 9 | 0.900 |

All slices are in [hardening_slices.csv](../project/results/hardening_slices.csv). Every misclassified message is in [hardening_errors.csv](../project/results/hardening_errors.csv).

- **The model has no false alarms, so the problem is missed spam.** The 9 misses are mostly adult-content and "chat" spam written like personal messages, for example a fake news item with no call to action. When a spam message has no phone number, URL or price, the model catches only 9 of 14.
- **Uppercase does not matter, because TF-IDF lowercases.**
- **The most serious weakness is obfuscation.** Spammers change spelling on purpose to avoid filters. Writing half of the substitutable letters as digits made the model miss a third of all spam (32 of 98). Every changed word, for example `FR33`, is unknown to a word-level vocabulary, so the message loses its spam features. Typos and split letters cause the same problem in a milder form.

**Fix.** I compared six variants on the validation split only ([hardening_variants.csv](../project/results/hardening_variants.csv)), each with the project's own threshold rule. The rule chose the highest mean F1 on corrupted validation text, with clean validation F1 at most 0.01 below the baseline.

| Variant (validation) | Clean F1 | Mean corrupted F1 | Worst F1 | Spacing F1 (held out) |
| --- | --- | --- | --- | --- |
| words (Lab 8) | 0.952 | 0.918 | 0.812 | 0.904 |
| words + augmentation | 0.947 | 0.921 | 0.786 | 0.915 |
| words + characters | 0.948 | 0.934 | 0.877 | 0.915 |
| **words + characters + augmentation** | 0.969 | **0.956** | **0.931** | **0.941** |
| leet normalization + words | 0.947 | 0.937 | 0.878 | 0.934 |
| normalization + characters + augmentation | 0.950 | 0.942 | 0.911 | 0.937 |

The selected model adds TF-IDF character n-grams of 2–5 characters (5,000 features) to the word features. Pieces such as `win`, `priz` and `call` survive when other letters of a word change. It is trained on the training messages plus one copy of each with typos (rate 0.05) or leetspeak (0.25). Spacing was deliberately left out of the augmentation as a held-out corruption, to check that the fix generalizes. The rule-based normalization also helped, but only against the exact substitutions it reverses.

**Result on the test split:**

| | Lab 8 model | Hardened model |
| --- | --- | --- |
| Clean spam F1 / precision / recall | 0.952 / 1.000 / 0.908 | 0.944 / 0.948 / 0.939 |
| Mean F1 over the 10 corrupted sets | 0.905 | **0.939** |
| Worst F1 (leetspeak 0.5) | 0.795 | **0.925** |
| Recall under leetspeak 0.5 | 0.673 | **0.939** |
| Spacing 0.5 (held out) F1 | 0.876 | 0.930 |
| p95 latency, one message | 0.93 ms | 3.11 ms |
| Artifacts | 690,267 bytes | 1,371,660 bytes |

![Project hardening](../project/results/hardening.png)

- **The fix works.** Recall under heavy leetspeak rose from 0.67 to 0.94, and the hardened model is almost flat across all corruption levels. It also catches 2 of the 3 previously missed spam messages containing a phone number.
- **It also has a cost.** The hardened model raises 5 false alarms on 678 ham messages, 4 of them very short ("26th OF JULY", "Glad to see your reply."). Its threshold, selected by the same validation-F1 rule, is 0.28 instead of 0.64. Clean F1 is 0.008 lower, latency 3.3× higher and the artifacts twice as large. All three project targets (F1 ≥ 0.90, p95 ≤ 50 ms, ≤ 5 MB) are still met.
- **Error slicing caught the new weakness.** Running the slice analysis again showed the false alarms concentrated on messages under 50 characters. This is the next weakness to fix. For a filter that flags messages for review, I judged the drop in missed obfuscated spam to be worth the false alarms. For a filter that deletes messages, it would not be.

The service now serves the hardened model as `sms-spam-tfidf-char-mlp-fp32-v2`. A new test checks that a fully leetspeak spam message is flagged. The Lab 8 artifacts remain in `project/results/` for comparison. The training helpers moved from `train_baseline.py` to [training.py](../project/src/training.py), so hardening can reuse them without MLflow. The project [README](../project/README.md) and [model card](../project/model_card.md) were updated.

### Bit flips in quantized weights (stretch)

| Bit flipped | 7 (sign) | 6 | 5 | 4 | 0–3 |
| --- | --- | --- | --- | --- | --- |
| Size of the change in the code | 128 | 64 | 32 | 16 | 1–8 |
| Mean drop, 1,000 weights | **0.69** points | 0.10 | 0.04 | −0.02 | within ±0.04 |
| Worst of 10 trials, 1,000 weights | **1.84** points | 0.35 | 0.23 | 0.05 | ≤ 0.05 |
| Mean drop, 100 weights | 0.09 | −0.03 | −0.01 | −0.02 | within ±0.01 |

![Bit flips](results/bit_flips.png)

Details: [bit_flips.csv](results/bit_flips.csv).

- **The sign bit hurts most, and the damage halves with each lower bit.** Flipping bit 7 turns a small weight into one of the largest in its layer, with the opposite sign: +3 becomes −125.
- **Random flips are surprisingly harmless here.** Even 1,000 flipped weights (0.2% of all weights) cost under 2 points. 95% of the weights are in the 3136 → 144 linear layer, which is trained with dropout and is highly redundant. Most flips land there, and the ReLU and the next layer absorb them.
- **A targeted attacker would do far more damage.** A flipped sign bit in one of the 144 weights of the first convolution would change every image. This is why Chapter 16 treats fault-injection attacks (Rowhammer, voltage glitching) as a threat to deployed models. Protection includes ECC memory, weight checksums and range checks: a decoded weight far outside the layer's trained range is a signal of corruption.

## 4. Conclusions

1. Clean test accuracy says little about robustness. The deployed model, the most accurate of the three, was the most fragile under noise (37.7% at σ = 0.2) and fell to 9% under a 10-step attack with changes too small to see. Robustness has to be measured explicitly, per corruption and per class.
2. Adversarial training is an effective defence with a measurable price. For 1.3 points of clean accuracy and 2.4× the training time, accuracy at ε = 0.05 rose from 36% to 79% (FGSM) and from 10% to 74% (PGD). It also made the model more robust to noise and blur.
3. Fairness requires choosing a definition and checking its side effects. Removing sex did not remove a 0.18 positive-rate gap. Reweighting over-corrected the error rates. Per-group thresholds halved the equalized odds difference for 0.4 points of accuracy, but only after I constrained F1: optimizing the fairness metric alone made the model worse for everyone.
4. Hardening is a loop: test, slice, fix, test again. Character n-grams with augmented training raised the project's recall on obfuscated spam from 0.67 to 0.94. The repeated slice analysis exposed the new false alarms on short messages, which the model card now lists as a known weakness.

Sources: supplied Lab 11 manual; Vijay Janapa Reddi, Introduction to Machine Learning Systems, Chapter 15 (Robust AI: §15.4 model robustness and fault analysis), Chapter 16 (Security and Privacy: §§16.4–16.7 secure design, threats to ML models and hardware, defensive strategies) and Chapter 17 (Responsible AI: §§17.2–17.7); Goodfellow, Shlens and Szegedy (2015), Explaining and Harnessing Adversarial Examples; Madry et al. (2018), Towards Deep Learning Models Resistant to Adversarial Attacks; Kamiran and Calders (2012), Data Preprocessing Techniques for Classification without Discrimination; Hardt, Price and Srebro (2016), Equality of Opportunity in Supervised Learning; Mitchell et al. (2019), Model Cards for Model Reporting; Xiao, Rasul and Vollgraf (2017), Fashion-MNIST.
