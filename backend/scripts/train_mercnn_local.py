"""
Train MerCNN on the local FER dataset (3-class: negative, positive, neutral).

Usage:
    python backend/scripts/train_mercnn_local.py

Produces: models/mercnn_fer3.pth
"""

import os, sys, time, random
from pathlib import Path

import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent          # emotion-detection/
DATASET_DIR = Path(r"d:\Code\FYP\Datasets\archive (3)\Train")
OUTPUT_PATH = PROJECT_ROOT / "models" / "mercnn_fer3.pth"

# ── 3-class mapping ───────────────────────────────────────────────────────
# Map FER-8 into sentiment buckets
LABEL_MAP = {
    "anger":    0,   # negative
    "contempt": 0,
    "disgust":  0,
    "fear":     0,
    "sad":      0,
    "happy":    1,   # positive
    "surprise": 1,
    "neutral":  2,   # neutral
}
CLASS_NAMES = ["negative", "positive", "neutral"]
NUM_CLASSES = 3

# ── Hyper-parameters ──────────────────────────────────────────────────────
INPUT_SIZE   = 48
BATCH_SIZE   = 64
EPOCHS       = 10
LR           = 3e-3
WEIGHT_DECAY = 1e-4
VAL_SPLIT    = 0.15
SEED         = 42

random.seed(SEED)
np.random.seed(SEED)


def collect_samples():
    """Return list of (image_path, label_idx) tuples."""
    samples = []
    for folder in DATASET_DIR.iterdir():
        if not folder.is_dir():
            continue
        name = folder.name.lower()
        if name not in LABEL_MAP:
            continue
        label = LABEL_MAP[name]
        for img_path in folder.glob("*.*"):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                samples.append((str(img_path), label))
    random.shuffle(samples)
    return samples


def load_and_preprocess(path: str, size: int):
    """Load image, resize, normalise → CHW float32 numpy array."""
    import cv2
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5                       # normalise to [-1, 1]
    img = np.transpose(img, (2, 0, 1))             # HWC → CHW
    return img


def main():
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    torch.manual_seed(SEED)

    # ── Build model — lightweight CNN for fast CPU training ─────────────
    class MerCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(32, NUM_CLASSES),
            )
        def forward(self, x):
            return self.classifier(self.features(x))

    # ── Dataset ───────────────────────────────────────────────────────────
    print("Collecting samples …")
    all_samples = collect_samples()
    print(f"  Total samples: {len(all_samples)}")

    split = int(len(all_samples) * (1 - VAL_SPLIT))
    train_samples, val_samples = all_samples[:split], all_samples[split:]
    print(f"  Train: {len(train_samples)}  Val: {len(val_samples)}")

    # Show class balance
    for name, idx in zip(CLASS_NAMES, range(NUM_CLASSES)):
        tc = sum(1 for _, l in train_samples if l == idx)
        vc = sum(1 for _, l in val_samples if l == idx)
        print(f"    {name}: train={tc}  val={vc}")

    class FERDataset(Dataset):
        def __init__(self, samples, augment=False):
            self.samples = samples
            self.augment = augment
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, idx):
            path, label = self.samples[idx]
            img = load_and_preprocess(path, INPUT_SIZE)
            if img is None:
                img = np.zeros((3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            # Simple augmentation: random horizontal flip
            if self.augment and random.random() > 0.5:
                img = img[:, :, ::-1].copy()
            return torch.tensor(img, dtype=torch.float32), label

    train_loader = DataLoader(FERDataset(train_samples, augment=True),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader   = DataLoader(FERDataset(val_samples),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Class weights for imbalanced data ─────────────────────────────────
    train_labels = [l for _, l in train_samples]
    counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float32)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * NUM_CLASSES
    class_weights = torch.tensor(weights, dtype=torch.float32)
    print(f"  Class weights: {dict(zip(CLASS_NAMES, weights.tolist()))}")

    # ── Training ──────────────────────────────────────────────────────────
    model = MerCNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel params: {total_params:,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # — Train —
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        t0 = time.time()
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += imgs.size(0)
        scheduler.step()

        # — Validate —
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                logits = model(imgs)
                loss = criterion(logits, labels)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)

        train_acc = train_correct / max(train_total, 1) * 100
        val_acc   = val_correct / max(val_total, 1) * 100
        elapsed   = time.time() - t0

        print(f"Epoch {epoch:2d}/{EPOCHS}  "
              f"train_loss={train_loss/train_total:.4f}  train_acc={train_acc:.1f}%  "
              f"val_loss={val_loss/val_total:.4f}  val_acc={val_acc:.1f}%  "
              f"({elapsed:.1f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ── Save best model ──────────────────────────────────────────────────
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "class_names": CLASS_NAMES}, str(OUTPUT_PATH))
    print(f"\nBest val accuracy: {best_val_acc:.1f}%")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    # Force unbuffered stdout for real-time progress
    import functools
    print = functools.partial(print, flush=True)
    main()
