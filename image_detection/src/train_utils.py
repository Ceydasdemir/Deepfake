"""
train_utils.py

Training / evaluation helpers for the DeepfakeBench Xception baseline on the
FF++ face-crop dataset produced by ffpp_dataset_prep.py.

Settings follow DeepfakeBench training/config/detector/xception.yaml:
  resolution 256, mean/std 0.5, Adam lr 2e-4 (betas 0.9/0.999, wd 5e-4),
  batch 32, 10 epochs, cross-entropy, model selection by AUC.
Augmentation (DeepfakeBench data_aug): flip p=0.5, blur p=0.5 (kernel 3-7),
  brightness/contrast +-0.1 p=0.5, JPEG quality 40-100 p=0.5, no rotation.
"""

import io
import random
import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES = {0: "Real", 1: "Fake"}
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed=1024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------
class RandomJPEG:
    """Re-encodes the image as JPEG with a random quality (simulates compression)."""

    def __init__(self, quality=(40, 100), p=0.5):
        self.quality = quality
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_transforms(train):
    normalize = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if not train:
        return transforms.Compose(normalize)
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomChoice([
            transforms.GaussianBlur(k, sigma=(0.1, 2.0)) for k in (3, 5, 7)
        ])], p=0.5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.5),
        RandomJPEG(quality=(40, 100), p=0.5),
        *normalize,
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FaceCropDataset(Dataset):
    """Reads face crops listed in metadata.csv (one row per crop)."""

    def __init__(self, meta, root, transform):
        self.meta = meta.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        img = Image.open(self.root / row["path"]).convert("RGB")
        return self.transform(img), int(row["label"])


def build_loaders(meta, root, batch_size=32, num_workers=2):
    loaders = {}
    for split in ("train", "val", "test"):
        sub = meta[meta["split"] == split]
        if sub.empty:
            continue
        ds = FaceCropDataset(sub, root, build_transforms(train=(split == "train")))
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            drop_last=(split == "train"), persistent_workers=num_workers > 0)
    return loaders


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def load_xception(repo_path, init_checkpoint, device):
    """Builds the official DeepfakeBench Xception and loads the ImageNet-initialised
    weights saved in notebook 02 (xception_initialized.pth)."""
    repo_path = Path(repo_path)
    sys.path.insert(0, str(repo_path / "training"))
    arch = repo_path / "training/networks/xception.py"
    spec = importlib.util.spec_from_file_location("deepfakebench_xception", arch)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
    model = module.Xception(ckpt["backbone_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device), ckpt["backbone_config"]


def logits_of(model, x):
    return model.classifier(model.features(x))


# ---------------------------------------------------------------------------
# Train / predict
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    max_batches=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = device.type == "cuda"
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = logits_of(model, x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    if total == 0:
        raise ValueError("Training loader is empty.")
    return total_loss / total, correct / total


@torch.no_grad()
def predict(model, loader, device, criterion=None, max_batches=None):
    """Returns (fake probabilities, labels, mean loss) in loader order."""
    model.eval()
    probs, labels, total_loss, n = [], [], 0.0, 0
    use_amp = device.type == "cuda"
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = logits_of(model, x)
        logits = logits.float()
        if criterion is not None:
            total_loss += criterion(logits, y).item() * x.size(0)
        probs.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
        labels.append(y.cpu().numpy())
        n += x.size(0)
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    return probs, labels, (total_loss / n if n else float("nan"))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(labels, probs, threshold=0.5):
    """Accuracy, Precision, Recall, F1 (Fake = positive class) and AUC."""
    preds = (probs >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "auc": roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else float("nan"),
    }
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out


def video_level(meta_split, probs):
    """Averages frame probabilities per video -> one score per video."""
    df = meta_split.reset_index(drop=True).copy()
    df["prob"] = probs[:len(df)]
    return (df.groupby(["method", "video_name"], as_index=False)
              .agg(label=("label", "first"), prob=("prob", "mean"),
                   frames=("prob", "size")))


# ---------------------------------------------------------------------------
# Checkpoints (same keys as notebook 02 + training state for resuming)
# ---------------------------------------------------------------------------
def save_checkpoint(path, model, optimizer, scaler, epoch, backbone_config,
                    history, best_auc, image_size=256):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "backbone_config": backbone_config,
        "image_size": image_size,
        "class_names": CLASS_NAMES,
        "history": history,
        "best_val_auc": best_auc,
    }, path)


def load_checkpoint(path, model, device, optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt
