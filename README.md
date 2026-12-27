# What is in this picture?

A small neural network that tells ten kinds of animals and vehicles apart. It names **92.2%** of 10,000 new pictures correctly. My first version, in `CNN__CIFAR10.ipynb`, reached 74.7%.

`index.html` runs the network in the browser, so you can try it with your own photos. They are not uploaded.

## What changed

| | First version | Now |
|---|---|---|
| Correct on the test pictures | 74.7% | 92.2% |
| Network | 3 convolution layers | small ResNet: layers add to what the earlier ones found |
| Training pictures | always the same | moved, flipped and partly covered, differently each time |

The new network has 1.65 million parameters. Training took 33 minutes on a laptop graphics card (RTX 2050).

I held back 5,000 training pictures to follow the progress. The 10,000 test pictures were used once, at the end.

## Where it goes wrong

- Cats and dogs are the hardest: 75 of 1,000 cats were called a dog, and 76 of 1,000 dogs a cat.
- Cars are the easiest, with 97.2% correct.
- It only knows ten things and sees 32 × 32 pixels. A photo of anything else also gets one of the ten names.

All numbers are in `results.json`, and the page shows the full table.

## How it fits together

```mermaid
flowchart TD
    D[50,000 training pictures] --> H[5,000 held back to follow progress]
    D --> A[Move, flip, cover]
    A --> R[Small ResNet]
    H -->|checked after each round| R
    R --> T[10,000 test pictures, used once]
    T --> S[92.2% correct]
    R --> O[model.onnx]
    O --> B[index.html runs it in the browser]
    P[Your photo, stays on your device] --> B
```

## Run it

```bash
python -m http.server        # then open http://localhost:8000
```

Train it again:

```bash
pip install -r requirements.txt
python train.py              # downloads CIFAR-10 (170 MB) the first time
python samples.py
```

For a graphics card, first install PyTorch as described on [pytorch.org](https://pytorch.org/get-started/locally/).

## Files

| File | What it does |
|---|---|
| `model.py` | the network |
| `train.py` | training, the test and the export |
| `model.onnx` | the trained network for the browser |
| `index.html`, `demo.js` | the page |
| `tests/` | run with `pytest` |

The pictures are from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.

## Licence

[MIT](LICENSE).
