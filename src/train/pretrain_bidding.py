from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from model.networks import TarneebPolicyNet
from model.encoding import ENCODING_VERSION
from train.pretraining_data_generation import BLENDING, DATA_DIR

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"     # project root: src/train/ -> src/ -> root
MODEL_CONFIG = dict(hidden_size=512, calling_hidden_size=512, lstm_size=256, playing_hidden_size=256)
BATCH_SIZE = 1024
VAL_CHUNKS = 2      # the last chunks are held out for validation


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_chunk(path, device):
    with np.load(path) as data:
        features = torch.from_numpy(data["feature"]).to(device)
        targets = torch.from_numpy(data["target"]).to(device)
        legal = torch.from_numpy(data["legal"]).to(device)
        version = int(data["encoding_version"])
        blending = float(data["blending"])
        if version != ENCODING_VERSION or blending != BLENDING:
            raise ValueError("Invalid version")
        return features, targets, legal


def batches(path, batch_size, device):
    features, targets, legal = load_chunk(path, device)
    permutation = torch.randperm(features.size(0))
    for start in range(0, features.size(0), batch_size):
        idx = permutation[start:start + batch_size]
        yield features[idx], targets[idx], legal[idx]


def train_epoch(model, optimizer, criterion, data_paths, batch_size, device):
    total_loss = 0
    total_batches = 0
    for path in data_paths:
        for batch in batches(path, batch_size, device):
            features, targets, legal = batch
            predictions = model.call_logits(features)
            predictions = predictions.masked_fill(~legal, -1e9)
            loss = criterion(predictions, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_batches += 1
    return total_loss / total_batches


def evaluate(model, criterion, data_paths, batch_size, device):
    total_loss = 0
    total_batches = 0
    with torch.no_grad():
        for path in data_paths:
            for batch in batches(path, batch_size, device):
                features, targets, legal = batch
                predictions = model.call_logits(features)
                predictions = predictions.masked_fill(~legal, -1e9)
                loss = criterion(predictions, targets)
                total_loss += loss.item()
                total_batches += 1
    return total_loss / total_batches


def save_checkpoint(path, model, epoch, train_losses, val_losses):
    # written straight to disk, so later training steps can't change it (model.state_dict() follows the live weights)
    torch.save({
        "state_dict": model.state_dict(),
        "config": MODEL_CONFIG,
        "epoch": epoch,                 # the epoch these weights are from
        "train_losses": train_losses,   # one entry per epoch, up to this one
        "val_losses": val_losses,
    }, path)


def plot_losses(train_losses, val_losses):
    # redraws both curves in one window after every epoch
    epochs = range(1, len(train_losses) + 1)
    plt.clf()
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses, label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.pause(0.1)      # draws the window without stopping the training


def main(model_name, epochs, early_stopping_patience: int | None = None):
    MODELS_DIR.mkdir(exist_ok=True)
    save_path = MODELS_DIR / f"{model_name}.pt"
    device = pick_device()
    dataset_paths = sorted(DATA_DIR.glob("chunk_*.npz"))
    train_paths, val_paths = dataset_paths[:-VAL_CHUNKS], dataset_paths[-VAL_CHUNKS:]
    model = TarneebPolicyNet(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()
    best = float("inf")
    best_epoch = None
    waiting = 0
    train_losses = []
    val_losses = []
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, optimizer, criterion, train_paths, BATCH_SIZE, device)
        val_loss = evaluate(model, criterion, val_paths, BATCH_SIZE, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        plot_losses(train_losses, val_losses)
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            waiting = 0
            save_checkpoint(save_path, model, epoch, train_losses, val_losses)
        else:
            waiting += 1
        if early_stopping_patience is not None and waiting >= early_stopping_patience:
            print(f"no improvement for {waiting} epochs, stopping; best was epoch {best_epoch}")
            break
    plt.show()      # keeps the plot open after training until you close it


if __name__ == "__main__":
    main("pretrained", 100, early_stopping_patience=3)
