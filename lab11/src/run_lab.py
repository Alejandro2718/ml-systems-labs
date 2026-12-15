import warnings

warnings.filterwarnings('ignore', message='The pynvml package is deprecated')

from print_versions import main as print_versions
from train_models import main as train_models
from robustness import main as robustness
from bit_flips import main as bit_flips
from fairness import main as fairness
from plots import main as plots

if __name__ == '__main__':
    print_versions()
    train_models()
    robustness()
    bit_flips()
    fairness()
    plots()
