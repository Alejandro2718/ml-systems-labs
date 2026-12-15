# Fashion-MNIST Classifier Model Card

## Model

| | |
| --- | --- |
| Version | `fashion-cnn-filters50-onnx-v1`, served by the [Lab 10](../lab10/report.md) FastAPI service |
| Architecture | CNN: Conv 1→16, Conv 16→32, max pool, Conv 32→64, max pool, dropout 0.3, Linear 3136→144, Linear 144→10 |
| Size | 476,474 FP32 parameters, 7.8 M MACs per image, 1.9 MB ONNX file |
| Origin | Lab 7 baseline CNN (32/64/128 filters, 10 epochs, Adam 0.001, batch 128, seed 42), 50% of the filters of each convolution removed by L2 norm, then fine-tuned for 3 epochs. Lab 8 selected it for deployment and exported it to ONNX. |
| Input | One 28 × 28 grayscale image, float32, normalized as `(pixel / 255 − 0.286) / 0.353` |
| Output | Probabilities of 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot |

## Intended use

The model sorts small, centred, grayscale product photos of clothing into 10 categories, for example to pre-fill a category field in a catalogue tool where a person checks the result. It is a course project and a teaching model for deployment, robustness and monitoring.

It is not intended for:
- photos taken by people (on a body, with a background, in colour or at an angle);
- any decision about a person, such as recognizing who wears something;
- uses where a wrong category has a cost and no person reviews it.

## Data

Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017; MIT license): 70,000 grayscale images of Zalando product photos, 28 × 28 pixels, 7,000 per class. Training used 55,000 training images; 5,000 were held out for validation. The 10,000 test images were used only for evaluation. The images were down-scaled and centred by the dataset authors. All products come from one European online shop, so they reflect its catalogue, photo style and fashion of around 2017. The images contain no people and no personal data.

## Metrics

All numbers are on the 10,000 Fashion-MNIST test images. Details are in [results/](results).

| Metric | Value |
| --- | --- |
| Test accuracy | 93.13% (93.20% on the fixed 1,000-image regression set of Lab 10) |
| Weakest class | Shirt, 78.4% (confused with T-shirt/top, Pullover and Coat) |
| Strongest classes | Sandal 98.8%, Trouser 98.7%, Bag 98.7% |
| Gaussian noise σ = 0.1 / 0.2 | 77.7% / 37.7% |
| Gaussian blur radius 1 / 2 | 85.0% / 50.8% |
| Brightness × 0.5 / × 1.5 | 88.2% / 91.3% |
| FGSM ε = 0.01 / 0.05 | 77.6% / 36.2% |
| PGD-10 ε = 0.05 | 9.2% |
| Random bit flips in INT8 weights | see [bit_flips.csv](results/bit_flips.csv) and the [report](report.md#bit-flips-in-quantized-weights-stretch) |
| Latency (Lab 10, one uvicorn worker) | 0.23 ms model, 3.3 ms per request with 1 user, about 370 requests/s at saturation |

## Limitations

- **Noise and blur.** Accuracy falls quickly: σ = 0.2 noise gives 37.7%, and the model then predicts Bag for 44% and Shirt for 36% of all images, whatever they show. It fails without any error, so the input monitoring of Lab 10 is needed to notice such inputs.
- **Adversarial inputs.** Changes of 1% of the pixel range, invisible to a person, reduce accuracy to 77.6% (FGSM). With ε = 0.05 a 10-step attack (PGD) leaves 9.2%. An adversarially trained version of the same architecture keeps 74.5% under that attack, with 1.3 points lower clean accuracy (see the [report](report.md#2-fgsm-attack-and-adversarial-training)). It is not deployed yet.
- **Out of distribution.** The model has no "none of these" output. Any input, for example a photo of a cat, gets one of the 10 classes, often with high confidence.
- **Upper-body classes.** Shirt, T-shirt/top, Pullover and Coat are the most confused classes and degrade first under corruption.
- **Evaluation.** One training seed and one test set. Corruptions and attacks were synthetic; real camera changes may behave differently.

## Ethical considerations

- **Who could be affected.** The model makes no decisions about people. The main harms are indirect. In a shop, products could be listed in the wrong category and become harder to find. A seller's products could be misclassified systematically if their photo style differs from Zalando's.
- **Representation.** The categories and the training photos reflect one Western shop. Clothing from other cultures (for example a sari or a kimono) has no category and will be forced into the closest one. This should be stated to any user, and new categories need new labelled data.
- **Security.** Because small perturbations change the output, the model must not be used where someone gains from fooling it, for example automated customs or fraud checks, without adversarial training and human review.
- **Privacy.** The Lab 10 service logs only a hash and summary statistics of each image, not the image itself.
- **Energy.** Training the larger Lab 7 baseline on a CPU took about 15 minutes; Lab 9 measured about 12 mJ per single-image inference for a smaller CNN. The cost is small, but adversarial training more than doubles training time (Lab 11: a median of 106 s against 43 s per epoch).

Sources: Xiao, Rasul and Vollgraf (2017), Fashion-MNIST; Mitchell et al. (2019), Model Cards for Model Reporting; Labs 7–11 of this repository.
