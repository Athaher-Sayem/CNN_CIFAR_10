import json
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch
from PIL import Image

from model import CLASSES, SmallResNet
from train import augment

ROOT = Path(__file__).parent.parent


def test_one_score_per_class():
    assert SmallResNet().eval()(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_the_network_can_learn():
    torch.manual_seed(0)
    images, labels = torch.rand(20, 3, 32, 32), torch.arange(20) % 10
    model = SmallResNet(width=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    first = None
    for _ in range(30):
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        first = first or loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 3


def test_augmenting_moves_flips_and_covers():
    torch.manual_seed(0)
    # Every column has its own value, so a flip can be seen.
    images = (torch.arange(32) / 31).expand(200, 3, 32, 32)
    result = augment(images)
    assert result.shape == images.shape
    assert result.min() >= 0 and result.max() <= 1
    rising = (result[:, 0, :, 20] > result[:, 0, :, 10]).float().mean(1) > 0.5
    assert 60 < rising.sum() < 140
    # The three colors of one picture must stay together.
    assert torch.equal(result[:, 0], result[:, 2])


@pytest.fixture(scope="module")
def session():
    return onnxruntime.InferenceSession(str(ROOT / "model.onnx"))


def test_the_published_model_knows_the_samples(session):
    right = 0
    for number, name in enumerate(CLASSES):
        pixels = np.asarray(Image.open(ROOT / "samples" / f"{name}.png").convert("RGB"), dtype=np.float32) / 255
        scores = session.run(None, {"image": pixels.transpose(2, 0, 1)[None]})[0]
        right += int(scores.argmax() == number)
    assert right >= 8


def test_the_published_numbers_agree():
    result = json.loads((ROOT / "results.json").read_text())
    confusion = np.array(result["confusion"])
    assert result["classes"] == CLASSES
    assert (confusion.sum(axis=1) == 1000).all()
    assert confusion.trace() / 10_000 == pytest.approx(result["accuracy"])
