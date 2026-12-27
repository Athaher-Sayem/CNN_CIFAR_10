"""Train the network, test it once, and write everything the README and the demo need.

    python train.py                 # about 33 minutes on a small laptop GPU
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

from model import CLASSES, SmallResNet

HERE = Path(__file__).parent


def load(train, device, folder):
    """All images on the device, as numbers from 0 to 255."""
    data = CIFAR10(folder, train=train, download=True)
    return torch.tensor(data.data).permute(0, 3, 1, 2).to(device), torch.tensor(data.targets).to(device)


def augment(images):
    """Move, flip and cover a part, differently for each image, so the network cannot learn them by heart."""
    count, _, size, _ = images.shape
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    device = images.device
    rows = torch.arange(size, device=device) + torch.randint(0, 9, (count, 1), device=device)
    columns = torch.arange(size, device=device) + torch.randint(0, 9, (count, 1), device=device)
    flip = torch.rand(count, device=device) < 0.5
    columns = torch.where(flip[:, None], columns.flip(1), columns)
    batch = torch.arange(count, device=device)[:, None, None]
    images = padded.permute(0, 2, 3, 1)[batch, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)
    y, x = (torch.randint(0, size, (count, 1), device=device) for _ in range(2))
    line = torch.arange(size, device=device)
    covered = ((line - y).abs() < 4)[:, :, None] & ((line - x).abs() < 4)[:, None, :]
    return images.masked_fill(covered[:, None], 0.45)


@torch.no_grad()
def predict(model, images):
    model.eval()
    return torch.cat([model(part.float() / 255).argmax(1) for part in images.split(500)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--rate", type=float, default=0.01)
    parser.add_argument("--data", default=HERE / "data")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, labels = load(True, device, args.data)
    # 5,000 training images are held back to follow progress. The test images are used once, at the end.
    order = torch.randperm(len(images), device=device)
    held, used = order[:5000], order[5000:]

    model = SmallResNet().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=0.05)
    steps = args.epochs * (len(used) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, total_steps=steps, pct_start=0.25)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    history, start = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        shuffled = used[torch.randperm(len(used), device=device)]
        batches = shuffled[: len(used) // args.batch * args.batch].view(-1, args.batch)
        for batch in batches:
            inputs = augment(images[batch].float() / 255).to(memory_format=torch.channels_last)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = F.cross_entropy(model(inputs), labels[batch], label_smoothing=0.1)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.detach()
        accuracy = (predict(model, images[held]) == labels[held]).float().mean().item()
        history.append({"epoch": epoch, "loss": round(total.item() / len(batches), 4), "held_back": round(accuracy, 4)})
        print(history[-1], f"{time.time() - start:.0f}s", flush=True)

    test_images, test_labels = load(False, device, args.data)
    guesses = predict(model, test_images)
    confusion = torch.zeros(10, 10, dtype=torch.long)
    for truth, guess in zip(test_labels.tolist(), guesses.tolist()):
        confusion[truth][guess] += 1
    result = {
        "accuracy": round((guesses == test_labels).float().mean().item(), 4),
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": round(time.time() - start), "classes": CLASSES,
        "confusion": confusion.tolist(), "history": history,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    print("Accuracy on the test images:", result["accuracy"])
    model = model.to("cpu", memory_format=torch.contiguous_format).eval()
    torch.save(model.state_dict(), HERE / "model.pt")
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), HERE / "model.onnx", input_names=["image"],
                      output_names=["scores"], dynamo=False)


if __name__ == "__main__":
    main()
