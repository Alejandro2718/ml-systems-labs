import csv
import json
import os
import subprocess
import sys

import numpy as np

from common import DATA, RESULTS, save_csv
from local_server import SRC, running_server
from monitoring import read_jsonl

CONCURRENCY = [1, 10, 50, 100]
DURATION = '60s'
PORT = 8010


def locust_stats(prefix):
    with open(f'{prefix}_stats.csv', newline='', encoding='utf-8') as file:
        return next(r for r in csv.DictReader(file) if r['Name'] == '/predict')


def run(users):
    log_path = DATA / f'load_requests_{users}.jsonl'
    samples_path = DATA / f'locust_samples_{users}.json'
    prefix = DATA / f'locust_{users}'
    with running_server(PORT, log_path) as url:
        environment = dict(os.environ, LAB10_LOCUST_SAMPLES=str(samples_path), PYTHONWARNINGS='ignore')
        command = [sys.executable, '-m', 'locust', '-f', str(SRC / 'locustfile.py'), '--headless', '-u', str(users),
                   '-r', str(users), '-t', DURATION, '--host', url, '--csv', str(prefix), '--only-summary',
                   '--reset-stats', '--loglevel', 'WARNING']
        subprocess.run(command, env=environment, cwd=SRC, check=False, capture_output=True)
    samples = json.loads(samples_path.read_text(encoding='utf-8'))
    times = np.asarray(samples['times_ms'])
    stats = locust_stats(prefix)
    server = np.asarray([r['latency_ms'] for r in read_jsonl(log_path) if r['status'] == 200])
    return dict(concurrent_users=users, requests=len(times), failures=samples['failures'],
                requests_per_s=float(stats['Requests/s']),
                p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)),
                p99_ms=float(np.percentile(times, 99)), mean_ms=float(times.mean()), max_ms=float(times.max()),
                locust_p50_ms=float(stats['50%']), locust_p95_ms=float(stats['95%']),
                locust_p99_ms=float(stats['99%']),
                server_p50_ms=float(np.percentile(server, 50)), server_p95_ms=float(np.percentile(server, 95)),
                server_p99_ms=float(np.percentile(server, 99)), server_logged_requests=len(server))


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for users in CONCURRENCY:
        rows.append(run(users))
        row = rows[-1]
        print(f"{users} users: {row['requests_per_s']:.0f} req/s, p50 {row['p50_ms']:.2f} ms, "
              f"p95 {row['p95_ms']:.2f} ms, p99 {row['p99_ms']:.2f} ms, failures {row['failures']}", flush=True)
    save_csv(RESULTS / 'load_test.csv', rows)


if __name__ == '__main__':
    main()
