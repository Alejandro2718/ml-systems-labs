# Lab 10: Deployment and MLOps

## 1. Goal

I deployed my Fashion-MNIST classifier as a FastAPI service and built the operational pieces around it. These are a pytest suite with a regression gate, a GitHub Actions workflow, a Locust load test compared with the Lab 9 offline numbers, request logging, drift detection with a retraining policy, and an analysis of hidden technical debt. The same pattern was applied to my individual project as a deployed prototype.

## 2. Method

Run everything from the repository root with `.\.venv\Scripts\python.exe lab10\src\run_lab.py`. Labs 7 and 8 must have been run first, because the served model is their checkpoint. The service alone starts with `.\.venv\Scripts\python.exe -m uvicorn service:app --app-dir lab10\src --port 8000`. The service only needs the packages in [requirements.txt](requirements.txt); PyTorch is used once, to export the model.

### Model artifact and schemas

I serve the 50% filter-pruned CNN from Lab 7, which Lab 8 recommended as the deployment variant. It is the most accurate small model I have (Lab 8 test accuracy **93.13%**). [prepare_artifacts.py](src/prepare_artifacts.py) exports it to ONNX (opset 17, dynamic batch dimension) and writes everything the service needs into [model/](model):

| File | Content |
| --- | --- |
| [model.onnx](model/model.onnx) | the network, 1.9 MB, SHA-256 recorded in the metadata |
| [metadata.json](model/metadata.json) | model version `fashion-cnn-filters50-onnx-v1`, source checkpoint, input and output schemas, Lab 8 accuracy and the regression threshold |
| [regression_set.npz](model/regression_set.npz) | 1,000 fixed test images (seeded permutation, stored as uint8) with labels |
| [drift_reference.npz](model/drift_reference.npz) | per-image mean and standard deviation of the 55,000 training images |

- **Input schema:** JSON `{"image": [[...28 floats...] × 28]}`, one grayscale image, float32, already normalized as `(pixel / 255 − 0.286) / 0.353`. Valid values lie between −0.8102 (black) and 2.0227 (white).
- **Output schema:** the predicted class index and name, its confidence, the 10 class probabilities (softmax, sum 1), the model version and the server-side latency.

The export was checked against PyTorch on the regression set: the maximum logit difference is 5.7e-6 and the shared preprocessing gives bit-identical inputs. On the 1,000 regression images the ONNX model reaches **93.20%** ([artifact_check.csv](results/artifact_check.csv)).

### Service

[service.py](src/service.py) builds the app with a factory, so tests can give it a temporary log file.

- **Loading.** The ONNX Runtime session (4 intra-op threads, 1 inter-op thread) and the metadata are loaded once, in FastAPI's lifespan handler, not per request. `/health` reports `model_loads`, and a test checks it stays 1 after many requests.
- **`GET /health`** returns status, model version and uptime, or 503 when no model is loaded.
- **`POST /predict`** validates the request, runs the model, applies softmax and returns the output schema.
- **Validation.** The pydantic model is strict and forbids extra fields, so strings, booleans and unknown keys are rejected. [preprocessing.py](src/preprocessing.py) then checks for exactly 28 rows of 28 numbers, finite values and the normalized range, with a tolerance of 1e-4. Every failure returns **HTTP 400** with a readable reason, for example `{"error": "invalid input", "detail": "image must have 28 rows; got 27"}`. FastAPI's default 422 was replaced by a custom handler, and invalid JSON gets its own message. Rejected requests are logged too.

### Tests and CI

The tests are in [tests/](tests): 35 tests, all passing in 2.5 s ([pytest_output.txt](results/pytest_output.txt)).

| File | Tests | What it checks |
| --- | --- | --- |
| [test_preprocessing.py](tests/test_preprocessing.py) | 12 | normalization formula, valid range, shape, NaN and infinity, range limits, tolerance, softmax, hashing |
| [test_api.py](tests/test_api.py) | 11 | `/health`, a correct prediction with probabilities that sum to 1, 400 errors for wrong shape, wrong type, out-of-range values, extra fields and invalid JSON, single model load, log content |
| [test_regression.py](tests/test_regression.py) | 4 | accuracy on the 1,000 fixed images ≥ Lab 8 accuracy − 0.02 = **0.9113**; the threshold is derived from the Lab 8 value; API and batched predictions agree; the ONNX file matches its recorded hash |
| [test_monitoring.py](tests/test_monitoring.py) | 8 | PSI and KS on identical and shifted samples, minimum window, retraining policy streaks and accuracy drop |

[.github/workflows/tests.yml](../.github/workflows/tests.yml) runs on every push. It has two jobs on Ubuntu with Python 3.11: one installs [requirements.txt](requirements.txt) and runs the Lab 10 tests, and one does the same for the project service.

### Load test

[locustfile.py](src/locustfile.py) sends real test images, pre-serialized to JSON, with no wait between requests. [load_test.py](src/load_test.py) starts the service with uvicorn (1 worker) on localhost and runs Locust headless for 60 s at each of 1, 10, 50 and 100 users. Locust rounds response times above 100 ms to tens of milliseconds, so the locustfile also records every request with `perf_counter_ns`; the percentiles below use these exact times, and Locust's own values are kept in [load_test.csv](results/load_test.csv) for comparison. The server-side latency comes from the request log.

[offline_latency.py](src/offline_latency.py) measures each part of a request in-process (10 warm-ups, 100 calls), so the online numbers can be compared with the Lab 9 offline numbers.

### Monitoring

Every request is appended to `logs/requests.jsonl` with time, HTTP status, SHA-256 hash of the input, prediction, confidence, latency, the input's mean and standard deviation, and the model version. The image itself is not stored.

[monitoring.py](src/monitoring.py) compares a window of logged input means (at least 50 requests) with the training reference using two tests:
- **Kolmogorov–Smirnov** two-sample test: alert if p < 0.01.
- **Population Stability Index** over 10 bins at the reference deciles: alert if PSI > 0.2.

**Retraining policy:** retrain when the drift alert fires on 3 consecutive days, or when accuracy on labelled traffic drops more than 5 points below the reference (93.13%).

[simulate_drift.py](src/simulate_drift.py) runs the real service and sends six simulated days of 200 test images each: two normal days, three days with brightness raised by 0.10 in pixel units (a camera change), and a final day raised by 0.30. Day 1 also sends three invalid requests. After each day, it runs the drift check and the retraining decision and writes them to [logs/](logs).

## 3. Results

### Continuous integration

| Run | Branch | Change | Lab 10 job | Project job | Result |
| --- | --- | --- | --- | --- | --- |
| [48110734872](https://github.com/Alejandro2718/ml-systems-labs/actions/runs/48110734872) | `main` | this lab as submitted | passed | passed | **success** |
| [48110780802](https://github.com/Alejandro2718/ml-systems-labs/actions/runs/48110780802) | `lab10-failing-ci` | Lab 8 baseline in the metadata raised to 96.13%, so the threshold becomes 94.13% | failed | passed | **failure** |

The failing run is deliberate. It pretends that the reference model was 3 points better than the served one, which is the situation of a regressed model being pushed. Only `test_accuracy_on_fixed_1000_images` failed (93.20% < 94.13%); the other 34 tests passed, and the failed job blocks the commit from looking green. The branch was kept so the run stays visible. Details: [ci_runs.csv](results/ci_runs.csv).

### Load test

| Users | Requests | Failures | Requests/s | p50 | p95 | p99 | Server-side p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16,728 | 0 | 289 | 3.33 ms | 4.12 ms | 4.60 ms | 0.49 ms |
| 10 | 21,540 | 0 | 370 | 26.6 ms | 30.2 ms | 34.3 ms | 0.92 ms |
| 50 | 20,982 | 0 | 360 | 137.9 ms | 145.8 ms | 151.6 ms | 1.25 ms |
| 100 | 22,153 | 0 | 380 | 268.1 ms | 284.3 ms | 297.1 ms | 1.13 ms |

![Load test](results/load_test.png)

No request failed. Throughput stops growing at about **370 requests per second** from 10 users on: one uvicorn worker is saturated. After that point, more users only make the queue longer. Latency grows in proportion to the number of users, as Little's law predicts: 100 users ÷ 380 requests/s = 263 ms, almost exactly the measured mean of 263 ms. The server-side time stays around 1 ms at every level, so almost all of the latency under load is waiting, not computing. The tail is tight (p99 only 11% above p50 at 100 users) because every request does the same work.

### Online against offline

| Stage (p50) | Latency |
| --- | --- |
| Lab 9, Lab 3 CNN, ONNX Runtime, batch 1 | 0.052 ms |
| Lab 9, Lab 3 CNN, PyTorch, batch 1 | 0.359 ms |
| Served model forward pass (ONNX Runtime) | 0.234 ms |
| JSON parsing, pydantic and range validation | 0.195 ms |
| One log line written to disk | 0.491 ms |
| Empty `GET /health` request through FastAPI | 1.77 ms |
| Complete `/predict` request in-process (no network) | 4.11 ms |
| Complete request over HTTP, 1 user (Locust) | 3.33 ms |
| Complete request over HTTP, 100 users (Locust) | 268 ms |

Details: [offline_latency.csv](results/offline_latency.csv).

The served model is 4.5× slower than the Lab 9 ONNX number because it is a different, larger network (the Lab 8 CNN with 93% accuracy, against Lab 3's 89% model), not because of the service. Even so, the model is only **7% of the end-to-end time** with one user: 0.23 ms out of 3.33 ms. The rest is JSON parsing of 784 numbers, validation, writing the log line, the framework and the HTTP round trip. Under load, queueing adds a factor of 80 on top of that. The Lab 9 offline benchmark is therefore a lower bound and a good way to choose a runtime, but it says almost nothing about the latency a user sees. Serving cost is dominated by overhead and concurrency. (The in-process request through TestClient is slower than the real HTTP request because TestClient adds its own overhead.)

### Drift alert demonstration

| Day | Traffic | Mean input | KS p-value | PSI | Accuracy | Alert | Retraining decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01 | normal (+3 invalid requests) | 0.004 | 0.78 | 0.029 | 91.0% | no | no |
| 2026-12-02 | normal | 0.045 | 0.25 | 0.036 | 93.5% | no | no |
| 2026-12-03 | brightness +0.10 | 0.251 | 5.4e-17 | 1.67 | 94.0% | **yes** | no (streak 1) |
| 2026-12-04 | brightness +0.10 | 0.262 | 1.2e-16 | 3.67 | 92.5% | **yes** | no (streak 2) |
| 2026-12-05 | brightness +0.10 | 0.255 | 1.9e-16 | 1.70 | 95.5% | **yes** | **retrain**: 3 consecutive days |
| 2026-12-06 | brightness +0.30 | 0.759 | 4.5e-119 | 8.62 | 79.0% | **yes** | **retrain**: 4 days and a 14.2-point accuracy drop |

![Drift monitoring](results/drift_monitoring.png)

The alerts are in [logs/alerts.jsonl](logs/alerts.jsonl), for example:

```
{"date": "2026-12-03", "type": "drift", "severity": "warning", "message": "input drift detected: KS p=5.41e-17 < 0.01; PSI=1.669 > 0.2"}
{"date": "2026-12-05", "type": "retraining_trigger", "severity": "critical", "message": "retraining triggered: drift alert on 3 consecutive days"}
```

The request log has 1,203 lines (1,200 predictions and 3 rejected requests with status 400). Every check is in [drift_checks.jsonl](logs/drift_checks.jsonl) and every decision in [retraining_decisions.jsonl](logs/retraining_decisions.jsonl); [drift_simulation.csv](results/drift_simulation.csv) joins them.

- **Normal days do not alert.** Both tests stay far from their limits, so there are no false alarms on in-distribution traffic.
- **Drift is detected before accuracy falls.** The +0.10 shift moved the mean input clearly (KS p around 1e-16), but accuracy stayed at 92.5–95.5%. Input monitoring warns early, without labels. On its own, an alert is not a reason to retrain, which is why the policy waits for 3 consecutive days.
- **The larger shift hurts.** At +0.30 the accuracy fell to 79%, and the accuracy rule fired as well.
- **The daily accuracy is noisy.** With 200 labelled requests per day, its standard error is about 1.8 points. Day 1 (91.0%) was 2.1 points below reference by chance. A 5-point rule keeps this noise from triggering retraining.
- **PSI is unstable.** It jumped from 1.67 to 3.67 for the same shift, because some reference bins are almost empty in a 200-request window. KS is more stable, which is a reason to use both tests.

### Hidden technical debt

1. **Training–serving skew in preprocessing.** The normalization constants (0.286 and 0.353) and the 28 × 28 layout exist in the Lab 3 and Lab 7 training code and again in the service metadata. The client also normalizes, outside my code. If training changes the constants, the service keeps accepting inputs that are valid but wrong, and nothing fails: accuracy just drops quietly. Today the only protections are the export check and the regression test. *Mitigation:* export preprocessing with the model (inside the ONNX graph, or the service accepts raw 0–255 pixels), and keep one versioned definition of the constants that both training and serving read.
2. **Lineage and retraining glue.** The deployed artifact is produced from `data/lab07/filters_50.pth`, which is not committed and was created by hand-run Lab 7 and Lab 8 scripts. The retraining policy can decide to retrain, but no pipeline exists to do it: retraining means rerunning three labs and copying files. This is the "pipeline jungle" and glue code that Sculley et al. describe. *Mitigation:* record the training data hash, code commit and metrics of every model in a registry (MLflow from Lab 6), and make retraining one automated job with the regression test as its gate.

A third, smaller debt is monitoring that watches only one feature (the mean pixel value). A change that keeps the mean but changes shapes, for example new clothing styles, would pass unnoticed. The accuracy rule needs labels, which arrive late in practice.

### Project milestone: deployed prototype

[project/src/service.py](../project/src/service.py) serves the SMS spam MLP from the Lab 8 milestone with the same design:
- **Loading.** The model is loaded once at start-up from the committed artifacts.
- **Endpoints.** `POST /predict` takes `{"text": "..."}` and returns label, spam probability and threshold (0.64). `GET /health` reports the model state.
- **Validation and logging.** Empty text, text longer than 1,000 characters and malformed JSON return 400. The log stores a hash of the text, not the message itself, because SMS text is personal data.

Its tests are in [project/tests](../project/tests) and run in the same CI workflow. Shared model-loading code moved from `train_baseline.py` to [project/src/model.py](../project/src/model.py), so training and serving build the network the same way.

### Limitations

- Locust ran on the same 16-core laptop as the server, so the client takes CPU from it. The numbers describe localhost serving under the Silent power plan from Lab 9, not a production network.
- One uvicorn worker is a deliberate baseline. More workers or batching requests would raise the 370 requests/s ceiling.
- Writing one line per request costs 0.49 ms, about twice the model time. A production service would log asynchronously or in batches.
- Drift was simulated with a brightness shift on real test images. Real drift is rarely this clean.
- I did not build a Docker image (optional in the manual). [requirements.txt](requirements.txt) pins every package version instead.

## 4. Conclusions

1. A model becomes a service through the code around it. Loading the model once, a strict schema and clear 400 errors made the API safe to call. A regression test tied to the Lab 8 accuracy (93.20% ≥ 91.13%) runs in CI on every push, so a worse model cannot be merged silently.
2. Offline benchmarks are only a lower bound. The forward pass takes 0.23 ms, but one user waits 3.3 ms and 100 users wait 268 ms. One worker saturates at about 370 requests/s, and everything above that is queueing, as Little's law predicts.
3. Monitoring needs both inputs and outcomes. KS and PSI caught the brightness shift on the first day, before accuracy changed. Accuracy confirmed the larger shift. The 3-day rule and the 5-point rule kept single noisy days from triggering retraining.

Sources: supplied Lab 10 manual; Vijay Janapa Reddi, Introduction to Machine Learning Systems, Chapter 13 (ML Operations: deployment, serving, monitoring, drift and technical debt); Sculley et al. (2015), Hidden Technical Debt in Machine Learning Systems; FastAPI, pydantic, ONNX Runtime, Locust, SciPy and GitHub Actions documentation.
