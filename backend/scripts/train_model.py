"""
Fine-tune HSTA or ViT for emotion classification on a frame-based dataset.

Usage:
    cd backend
    python scripts/train_model.py --provider hsta --data-dir "d:/Code/FYP/Datasets/archive (3)/Train" --epochs 20
    python scripts/train_model.py --provider vit  --data-dir "d:/Code/FYP/Datasets/archive (3)/Train" --epochs 20

The dataset should be structured as:
    Train/
        anger/
        disgust/
        fear/
        happy/       <- will be mapped to "happiness"
        neutral/
        sad/         <- will be mapped to "sadness"
        surprise/

Output: saves checkpoint to emotion-detection/models/<provider>_emotion.pth
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

LABEL_MAP_ALIASES = {
    "happy": "happiness",
    "sad": "sadness",
}

DEFAULT_LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
HSTA_REPO_DIR = MODELS_DIR / "hsta_repo"


class EmotionImageDataset(Dataset):
    """Loads images from a folder-per-class directory structure."""

    def __init__(self, root_dir: str, labels: list[str], input_size: int = 224,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.input_size = input_size
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.labels = labels
        self.label2idx = {l: i for i, l in enumerate(labels)}

        self.samples: list[tuple[Path, int]] = []
        root = Path(root_dir)
        for subdir in sorted(root.iterdir()):
            if not subdir.is_dir():
                continue
            class_name = subdir.name.lower()
            class_name = LABEL_MAP_ALIASES.get(class_name, class_name)
            if class_name not in self.label2idx:
                continue
            label_idx = self.label2idx[class_name]
            for img_file in subdir.iterdir():
                if img_file.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    self.samples.append((img_file, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size))
        normed = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.transpose(normed, (2, 0, 1))
        return torch.tensor(tensor, dtype=torch.float32), label


class EmotionVideoDataset(Dataset):
    """Wraps frame dataset to produce pseudo-video clips for HSTA.

    Groups consecutive images into clips of `num_frames` frames.
    """

    def __init__(self, frame_dataset: EmotionImageDataset, num_frames: int = 6):
        self.ds = frame_dataset
        self.num_frames = num_frames

        # Group by label to form clips
        from collections import defaultdict
        by_label: dict[int, list[int]] = defaultdict(list)
        for i, (_, label) in enumerate(self.ds.samples):
            by_label[label].append(i)

        self.clips: list[tuple[list[int], int]] = []
        for label, indices in by_label.items():
            for start in range(0, len(indices), num_frames):
                clip_indices = indices[start : start + num_frames]
                while len(clip_indices) < num_frames:
                    clip_indices.append(clip_indices[-1])
                self.clips.append((clip_indices, label))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        indices, label = self.clips[idx]
        frames = []
        for i in indices:
            frame, _ = self.ds[i]
            frames.append(frame)
        # Stack: (num_frames, C, H, W) -> (C, num_frames, H, W)
        video = torch.stack(frames, dim=1)
        return video, label


def build_hsta_model(num_classes: int, num_frames: int = 6) -> nn.Module:
    """Build HSTA model using the bundled model definition."""
    from types import SimpleNamespace

    if str(HSTA_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(HSTA_REPO_DIR))

    import importlib
    importlib.import_module("_model_hsta")
    from timm.models import create_model

    args = SimpleNamespace(model_header_mode=2, debug_or_run="run", num_frames=num_frames)
    model = create_model(
        "cross_uni_hsta_base_224",
        pretrained=False,
        num_classes=num_classes,
        depth=[[1, 4, 0], [1, 4, 0], [1, 4, 0]],
        all_frames=(2, num_frames),
        args=args,
    )
    return model


def build_vit_model(num_classes: int) -> nn.Module:
    """Build ViT model using timm."""
    import timm
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=num_classes)
    return model


def train_loop(model, loader, criterion, optimizer, device, epoch, total_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device)
        targets = torch.tensor(targets, dtype=torch.long).to(device) if not isinstance(targets, torch.Tensor) else targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if (batch_idx + 1) % 20 == 0:
            print(f"  Epoch [{epoch}/{total_epochs}] Batch [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {100.*correct/total:.1f}%")

    avg_loss = running_loss / total if total > 0 else 0
    acc = 100.0 * correct / total if total > 0 else 0
    return avg_loss, acc


def main() -> int:
    parser = argparse.ArgumentParser(description="Train HSTA or ViT for emotion classification")
    parser.add_argument("--provider", required=True, choices=["hsta", "vit"])
    parser.add_argument("--data-dir", required=True, help="Path to training data (folder-per-class)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-frames", type=int, default=6, help="Frames per clip (HSTA only)")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--output", type=str, default="", help="Output checkpoint path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    labels = DEFAULT_LABELS
    num_classes = len(labels)

    # Build dataset
    frame_ds = EmotionImageDataset(args.data_dir, labels, input_size=args.input_size)
    print(f"Dataset: {len(frame_ds)} images across {num_classes} classes")

    if len(frame_ds) == 0:
        print("ERROR: No images found. Check --data-dir path and folder structure.")
        return 1

    if args.provider == "hsta":
        dataset = EmotionVideoDataset(frame_ds, num_frames=args.num_frames)
        print(f"HSTA clips: {len(dataset)} (num_frames={args.num_frames})")
        model = build_hsta_model(num_classes, num_frames=args.num_frames)
    else:
        dataset = frame_ds
        model = build_vit_model(num_classes)

    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.provider}  Params: {params:,}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    output_path = Path(args.output) if args.output else MODELS_DIR / f"{args.provider}_emotion.pth"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining for {args.epochs} epochs...")
    print(f"Output: {output_path}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss, acc = train_loop(model, loader, criterion, optimizer, device, epoch, args.epochs)
        scheduler.step()
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} — Loss: {loss:.4f}  Acc: {acc:.1f}%  ({elapsed:.1f}s)")

        if acc > best_acc:
            best_acc = acc
            torch.save({"state_dict": model.state_dict(), "labels": labels, "provider": args.provider}, output_path)
            print(f"  -> Saved best checkpoint (acc={best_acc:.1f}%)")

    print(f"\nTraining complete. Best accuracy: {best_acc:.1f}%")
    print(f"Checkpoint: {output_path}")

    # Print SHA256 for .env
    import hashlib
    digest = hashlib.sha256()
    with open(output_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    print(f"SHA256: {digest.hexdigest()}")
    print("\nAdd to .env: MICRO_CHECKPOINT_SHA256=" + digest.hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
