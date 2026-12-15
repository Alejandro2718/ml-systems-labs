# Local SMS Spam Classification

Individual course project by Alejandro Jimenez, student ID 70480.

The project classifies public SMS messages as ham or spam and compares a small FP32 neural model with dynamic INT8 quantization. The targets are spam F1 >= 0.90, p95 CPU latency <= 50 ms and total deployed artifacts <= 5 MB.

[One-page project proposal](proposal.pdf). The instructor approved the dataset and scope.

## Lab 8 milestone

The milestone contains the data pipeline, the trained FP32 baseline and [metrics.json](results/metrics.json).

- [data_pipeline.py](src/data_pipeline.py) downloads the UCI archive if it is missing, checks the SHA-256 of the archive and of `SMSSpamCollection`, validates every line, removes exact duplicate messages, audits conflicting labels and creates a seeded, stratified 70/15/15 split. It follows the Lab 4 approach: validate first, split before fitting, and fit preprocessing on the training split only.
- [train_baseline.py](src/train_baseline.py) fits TF-IDF on training text, trains the Logistic Regression baseline and the 5,000-32-1 MLP, selects the decision thresholds on validation F1, evaluates the test split once, measures batch-1 latency of the complete pipeline and logs one MLflow run.

| Model | Test spam F1 | Precision | Recall | Accuracy | p95 latency (ms) | Artifacts (bytes) |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.9239 | 0.9884 | 0.8673 | 98.20% | 0.93 | 85,001 |
| TF-IDF + MLP (FP32) | 0.9519 | 1.0000 | 0.9082 | 98.84% | 0.98 | 690,267 |

The FP32 MLP meets all three proposed targets on this split. The next step is dynamic INT8 quantization of its linear layers and the comparison against the 0.01 F1-loss limit.

## Lab 10 milestone: deployed prototype

[service.py](src/service.py) serves the model with FastAPI (since Lab 11, the hardened MLP). It loads the vectorizer, model and threshold once at start-up, `POST /predict` takes `{"text": "..."}` and returns the label and spam probability, and `GET /health` reports the model state. Empty text, text longer than 1,000 characters and malformed requests return HTTP 400. Every request is logged to `data/project/requests.jsonl` with a SHA-256 hash of the text instead of the message itself. [model.py](src/model.py) holds the network definition and artifact loading used by both training and serving.

[test_service.py](tests/test_service.py) checks known spam and ham messages, the 400 errors, the single model load and the log content. The tests run on every push in the repository's GitHub Actions workflow. To start the service from the repository root:

```
.\.venv\Scripts\python.exe -m pip install -r project\requirements-service.txt
.\.venv\Scripts\python.exe -m uvicorn service:app --app-dir project\src --port 8001
```

## Lab 11 milestone: hardening

[harden.py](src/harden.py) applies a corruption test and an error-slice analysis to the deployed MLP, fixes the most serious weakness and saves the fixed model in [results/hardened](results/hardened). [corruptions.py](src/corruptions.py) defines four seeded text corruptions: random typos, leetspeak (letters replaced by look-alike digits, for example `FREE` to `FR33`), letters split by spaces (`F R E E`) and uppercase. Details and the full analysis are in the [Lab 11 report](../lab11/report.md#5-project-hardening).

| Test split (776 messages) | Clean F1 | Clean precision | Clean recall | Mean F1 over 10 corrupted sets | Worst F1 | p95 latency | Artifacts (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lab 8 MLP (word TF-IDF) | 0.9519 | 1.0000 | 0.9082 | 0.9051 | 0.7952 | 0.93 ms | 690,267 |
| Hardened MLP (word + character TF-IDF, augmented training) | 0.9436 | 0.9485 | 0.9388 | 0.9392 | 0.9246 | 3.11 ms | 1,371,660 |

- **Weakness.** Obfuscated spam. With half of the substitutable letters written as digits, spam recall fell from 0.908 to 0.673, because every changed word is unknown to a word-level vocabulary. Spam without a phone number, URL or currency sign was the weakest slice (recall 0.643).
- **Fix.** Character n-grams (2–5) added to the word features, and one corrupted copy (typos or leetspeak) of each training message. Six variants were compared on validation only, and the one with the best mean F1 on corrupted validation text was selected ([hardening_variants.csv](results/hardening_variants.csv)). Spacing was left out of the augmentation as a held-out corruption, and it also improved.
- **Cost.** Five false alarms on short ham messages, clean F1 down by 0.008, latency 3.3× and artifacts 2×. All three project targets are still met.

The service now serves the hardened model (`sms-spam-tfidf-char-mlp-fp32-v2`); the Lab 8 artifacts stay in `results/` for comparison. To reproduce from the repository root: `.\.venv\Scripts\python.exe project\src\harden.py`.

## Running

The project uses the Lab 6 environment because it needs MLflow. From the repository root:

```
.\.venv-lab06\Scripts\python.exe project\src\train_baseline.py
```

The raw data and processed splits are written to `data/project/`, which is not committed. [split_assignment.csv](results/split_assignment.csv) records the split of every source row, so the split can be checked without redistributing the text. The MLflow store is written to `data/project/mlruns`; the run ID is in metrics.json.

Dataset: Almeida, T. and Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository. [Dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84).
