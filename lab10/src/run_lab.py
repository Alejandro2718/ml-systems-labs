import subprocess
import sys
import warnings

warnings.filterwarnings('ignore', message='The pynvml package is deprecated')

from common import LAB, RESULTS
from print_versions import main as print_versions
from prepare_artifacts import main as prepare_artifacts
from offline_latency import main as offline_latency
from load_test import main as load_test
from simulate_drift import main as simulate_drift
from plots import main as plots


def run_tests():
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'], cwd=LAB,
                            capture_output=True, text=True)
    (RESULTS / 'pytest_output.txt').write_text(result.stdout.splitlines()[-1] + '\n', encoding='utf-8')
    print(result.stdout.splitlines()[-1], flush=True)
    if result.returncode != 0:
        raise RuntimeError(result.stdout)


if __name__ == '__main__':
    print_versions()
    prepare_artifacts()
    run_tests()
    offline_latency()
    load_test()
    simulate_drift()
    plots()
