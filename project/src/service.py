import hashlib
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from model import RESULTS, load_artifacts

MAX_CHARACTERS = 1000
MODEL_VERSION = 'sms-spam-tfidf-char-mlp-fp32-v2'
REQUEST_LOG = Path(os.environ.get('PROJECT_REQUEST_LOG',
                                  Path(__file__).resolve().parents[2] / 'data' / 'project' / 'requests.jsonl'))


class PredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    text: str


def create_app(results=RESULTS / 'hardened', log_path=REQUEST_LOG):
    lock = threading.Lock()
    log_path = Path(log_path)

    def log(record):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(time=datetime.now(timezone.utc).isoformat(timespec='milliseconds'), **record)
        with lock, log_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record) + '\n')

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(1)
        app.state.vectorizer, app.state.model, app.state.metadata = load_artifacts(results)
        app.state.loads += 1
        yield

    app = FastAPI(title='SMS spam classifier', version='1.0', lifespan=lifespan)
    app.state.loads = 0

    def reject(detail):
        log(dict(status=400, text_hash=None, label=None, spam_probability=None, latency_ms=None, error=detail))
        return JSONResponse(status_code=400, content=dict(error='invalid input', detail=detail))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        messages = ['request body is not valid JSON' if e['type'] == 'json_invalid' else
                    f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in error.errors()[:5]]
        return reject('; '.join(messages))

    @app.get('/health')
    def health():
        return dict(status='ok', model_loaded=app.state.loads == 1, model_loads=app.state.loads,
                    model_version=MODEL_VERSION, threshold=app.state.metadata['threshold'])

    @app.post('/predict')
    @torch.inference_mode()
    def predict(request: PredictRequest):
        started = perf_counter_ns()
        text = request.text.strip()
        if not text:
            return reject('text must not be empty')
        if len(text) > MAX_CHARACTERS:
            return reject(f'text must have at most {MAX_CHARACTERS} characters; got {len(text)}')
        features = torch.from_numpy(app.state.vectorizer.transform([text]).toarray())
        probability = float(torch.sigmoid(app.state.model(features))[0, 0])
        label = 'spam' if probability >= app.state.metadata['threshold'] else 'ham'
        latency_ms = (perf_counter_ns() - started) / 1e6
        log(dict(status=200, text_hash=hashlib.sha256(text.encode('utf-8')).hexdigest(), label=label,
                 spam_probability=probability, latency_ms=latency_ms, characters=len(text)))
        return dict(model_version=MODEL_VERSION, label=label, spam_probability=probability,
                    threshold=app.state.metadata['threshold'], latency_ms=latency_ms)

    return app


app = create_app()
