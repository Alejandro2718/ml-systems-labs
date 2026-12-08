import itertools
import json
import os
import random
from time import perf_counter_ns

import numpy as np
from locust import FastHttpUser, constant, events, task

from common import REGRESSION_PATH, SEED, load_metadata
from preprocessing import normalize_pixels

SAMPLES = os.environ.get('LAB10_LOCUST_SAMPLES')
schema = load_metadata()['input_schema']
images = normalize_pixels(np.load(REGRESSION_PATH)['pixels'], schema['mean'], schema['std'])
BODIES = [json.dumps({'image': image.tolist()}) for image in images]
HEADERS = {'Content-Type': 'application/json'}
recorded = dict(active=False, times=[], failures=0)
user_ids = itertools.count()


@events.spawning_complete.add_listener
def start_recording(user_count, **kwargs):
    recorded['active'] = True


@events.quitting.add_listener
def save(environment, **kwargs):
    if SAMPLES:
        with open(SAMPLES, 'w', encoding='utf-8') as file:
            json.dump(dict(times_ms=recorded['times'], failures=recorded['failures']), file)


class Client(FastHttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.order = random.Random(SEED + next(user_ids))

    @task
    def predict(self):
        start = perf_counter_ns()
        with self.client.post('/predict', data=self.order.choice(BODIES), headers=HEADERS,
                              catch_response=True) as response:
            elapsed = (perf_counter_ns() - start) / 1e6
            failed = response.status_code != 200
            if failed:
                response.failure(f'status {response.status_code}')
        if recorded['active']:
            recorded['times'].append(elapsed)
            recorded['failures'] += failed
