"""Save the first test image of each class, for the demo and the tests.

    python samples.py
"""

import sys
from pathlib import Path

from torchvision.datasets import CIFAR10

HERE = Path(__file__).parent

if __name__ == "__main__":
    data = CIFAR10(sys.argv[1] if len(sys.argv) > 1 else HERE / "data", train=False, download=True)
    (HERE / "samples").mkdir(exist_ok=True)
    for number, name in enumerate(data.classes):
        data[data.targets.index(number)][0].save(HERE / "samples" / f"{name}.png")
