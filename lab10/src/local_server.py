import os
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

SRC = Path(__file__).resolve().parent


@contextmanager
def running_server(port, log_path, timeout=60):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).unlink(missing_ok=True)
    environment = dict(os.environ, LAB10_REQUEST_LOG=str(log_path), PYTHONWARNINGS='ignore')
    command = [sys.executable, '-m', 'uvicorn', 'service:app', '--app-dir', str(SRC), '--host', '127.0.0.1',
               '--port', str(port), '--workers', '1', '--log-level', 'warning', '--no-access-log']
    process = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    url = f'http://127.0.0.1:{port}'
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                with urllib.request.urlopen(f'{url}/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'server did not start: {process.stderr.read().decode()[-2000:]}')
                time.sleep(0.25)
        yield url
    finally:
        process.terminate()
        process.wait(timeout=30)
