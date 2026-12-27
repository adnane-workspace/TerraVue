"""Train ScratchCNN on EuroSAT and select weights by validation macro F1."""
import argparse
import csv
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.vision.config import get_eurosat_config
from src.vision.dataset import create_eurosat_dataloaders
from src.vision.scratch_cnn import ScratchCNN


def train(epochs=2, output=Path("models/scratch_baseline")):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    cfg = replace(get_eurosat_config(), num_workers=0, batch_size=64)
    random.seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    torch.manual_seed(cfg.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_eurosat_dataloaders(cfg)
    model = ScratchCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    output.mkdir(parents=True, exist_ok=False)
    best = -1.0
    print(f"Training on {device}, seed={cfg.random_seed}, batch={cfg.batch_size}", flush=True)
    with (output / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_loss", "val_loss", "val_macro_f1", "seconds"))
        for epoch in range(1, epochs + 1):
            start = perf_counter()
            losses = {}
            truth, predictions = [], []
            for split in ("train", "val"):
                training = split == "train"
                model.train(training)
                total_loss = torch.zeros((), device=device)
                with torch.set_grad_enabled(training):
                    for images, labels in loaders[split]:
                        images, labels = images.to(device), labels.to(device)
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                        logits = model(images)
                        loss = criterion(logits, labels)
                        if training:
                            loss.backward()
                            optimizer.step()
                        else:
                            truth.extend(labels.cpu().tolist())
                            predictions.extend(logits.argmax(1).cpu().tolist())
                        total_loss += loss.detach() * len(labels)
                losses[split] = total_loss.item() / len(loaders[split].dataset)
            score = f1_score(truth, predictions, average="macro")
            writer.writerow((epoch, losses["train"], losses["val"], score, perf_counter()-start))
            stream.flush()
            if score > best:
                best = score
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch,
                                classes=list(loaders["val"].dataset.dataset.classes),
                                validation_macro_f1=float(score)), output / "best.pt")
            print(f"Epoch {epoch}: train loss {losses['train']:.4f}, validation loss {losses['val']:.4f}, validation macro F1 {score:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("models/scratch_baseline"))
    train(**vars(parser.parse_args()))
