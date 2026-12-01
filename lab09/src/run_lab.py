import warnings

warnings.filterwarnings('ignore', message='The pynvml package is deprecated')

from print_versions import main as print_versions
from environment import main as environment
from latency import main as latency
from scaling import main as scaling
from roofline import main as roofline
from energy import main as energy
from plots import main as plots


if __name__ == '__main__':
    print_versions()
    environment()
    latency()
    scaling()
    roofline()
    energy()
    plots()
