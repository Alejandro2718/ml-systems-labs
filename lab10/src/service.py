import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from common import METADATA_PATH, MODEL_PATH, REQUEST_LOG, THREADS
from preprocessing import InputError, input_hash, softmax, summary, validate_image


class PredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    image: list[list[float]]


class RequestLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, record):
        line = json.dumps(record) + '\n'
        with self.lock, self.path.open('a', encoding='utf-8') as file:
            file.write(line)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def load_session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def create_app(model_path=MODEL_PATH, metadata_path=METADATA_PATH, log_path=REQUEST_LOG, threads=THREADS):
    @asynccontextmanager
    async def lifespan(app):
        app.state.metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
        app.state.session = load_session(model_path, threads)
        app.state.loads += 1
        app.state.started = perf_counter()
        yield
        app.state.session = None

    app = FastAPI(title='Fashion-MNIST classifier', version='1.0', lifespan=lifespan)
    app.state.loads = 0
    app.state.session = None
    app.state.log = RequestLog(log_path)

    def reject(detail, started):
        app.state.log.write(dict(time=now(), status=400, input_hash=None, prediction=None, confidence=None,
                                 latency_ms=(perf_counter_ns() - started) / 1e6, error=detail))
        return JSONResponse(status_code=400, content=dict(error='invalid input', detail=detail))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        messages = ['request body is not valid JSON' if e['type'] == 'json_invalid' else
                    f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in error.errors()[:5]]
        return reject('; '.join(messages), perf_counter_ns())

    @app.get('/health')
    def health():
        ready = app.state.session is not None
        content = dict(status='ok' if ready else 'unavailable', model_loaded=ready, model_loads=app.state.loads,
                       model_version=app.state.metadata['model_version'] if ready else None,
                       uptime_s=perf_counter() - app.state.started if ready else 0.0)
        return JSONResponse(status_code=200 if ready else 503, content=content)

    @app.post('/predict')
    def predict(request: PredictRequest):
        started = perf_counter_ns()
        schema = app.state.metadata['input_schema']
        try:
            image = validate_image(request.image, schema['min'], schema['max'])
        except InputError as error:
            return reject(str(error), started)
        logits = app.state.session.run(['logits'], {'images': image})[0][0]
        probabilities = softmax(logits)
        prediction = int(np.argmax(probabilities))
        latency_ms = (perf_counter_ns() - started) / 1e6
        mean, std = summary(image)
        app.state.log.write(dict(time=now(), status=200, input_hash=input_hash(image), prediction=prediction,
                                 confidence=float(probabilities[prediction]), latency_ms=latency_ms,
                                 input_mean=mean, input_std=std, model_version=app.state.metadata['model_version']))
        return dict(model_version=app.state.metadata['model_version'], prediction=prediction,
                    label=app.state.metadata['output_schema']['classes'][prediction],
                    confidence=float(probabilities[prediction]),
                    probabilities=[float(p) for p in probabilities], latency_ms=latency_ms)

    return app


app = create_app()
