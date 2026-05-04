"""
Micron-BERT Fine-tuning Script for Google Colab
================================================
3-class Micro-Expression Recognition: positive, negative, surprise

HOW TO USE IN COLAB:
1. Upload this script to Colab
2. Download the Micron-BERT pretrained checkpoint from:
   https://uark-my.sharepoint.com/:u:/g/personal/xnguyen_uark_edu/EQHhC8oKiUhElDZ3dfXueeABSefj3MetYv8YOoDljX_Hbg?e=6nwCxv
3. Upload your CASME II / SMIC dataset
4. Prepare a CSV (see STEP 2 below)
5. Run all cells

The script will:
- Clone the Micron-BERT repo for model architecture
- Load the pretrained checkpoint (self-supervised on faces)
- Freeze the backbone, add a 3-class classifier head
- Train on your CASME II / SMIC data
- Export a single .pth file you can drop into your FYP project
"""

# ===========================================================================
# STEP 0: Install dependencies (run this cell first in Colab)
# ===========================================================================
# !pip install timm==0.4.12 torch torchvision opencv-python-headless pandas scikit-learn matplotlib

# ===========================================================================
# STEP 1: Clone Micron-BERT repo & download checkpoint
# ===========================================================================
"""
Run these in a Colab cell:

!git clone https://github.com/uark-cviu/Micron-BERT.git
# Then upload the pretrained checkpoint (CASME2-is224-p8-b16-ep200.pth) to Colab
# Or use gdown if you have a direct link
"""

# ===========================================================================
# STEP 2: Prepare your dataset CSV
# ===========================================================================
"""
Create a CSV file called `dataset.csv` with these columns:
    onset_path, apex_path, label

Example:
    onset_path,apex_path,label
    /content/CASME2/sub01/EP01_01/img001.jpg,/content/CASME2/sub01/EP01_01/img015.jpg,positive
    /content/CASME2/sub01/EP01_02/img001.jpg,/content/CASME2/sub01/EP01_02/img012.jpg,negative
    /content/SMIC/HS/s1/clip01/frame_001.jpg,/content/SMIC/HS/s1/clip01/frame_010.jpg,surprise

If your CASME II data has an Excel annotation file, use the helper below to generate
the CSV automatically.
"""

import os
import sys
import math
import copy
import json
from pathlib import Path
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# ── Configuration ────────────────────────────────────────────────────────────

CFG = SimpleNamespace(
    # Paths — UPDATE THESE for your Colab environment
    micron_bert_repo="/content/Micron-BERT",
    pretrained_ckpt="/content/CASME2-is224-p8-b16-ep200.pth",
    dataset_csv="/content/dataset.csv",     # your prepared CSV
    output_dir="/content/output",

    # Model
    img_size=224,
    patch_size=8,
    embed_dim=512,
    depth=4,
    num_heads=4,
    num_classes=3,
    labels=["negative", "positive", "surprise"],

    # Training
    epochs=80,
    batch_size=16,
    lr=1e-3,
    weight_decay=1e-4,
    warmup_epochs=5,
    freeze_backbone=True,          # True = train head only (fast)
    unfreeze_after_epoch=None,     # Set to e.g. 40 to unfreeze backbone midway

    # Data
    num_workers=2,
    val_split=0.2,
    seed=42,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Add Micron-BERT to path ─────────────────────────────────────────────────

if os.path.isdir(CFG.micron_bert_repo):
    sys.path.insert(0, CFG.micron_bert_repo)
    print(f"Added {CFG.micron_bert_repo} to sys.path")
else:
    print(f"WARNING: Micron-BERT repo not found at {CFG.micron_bert_repo}")
    print("Run: !git clone https://github.com/uark-cviu/Micron-BERT.git")


# ===========================================================================
# STEP 2a (OPTIONAL): Helper to generate dataset.csv from CASME II Excel
# ===========================================================================

def generate_casme2_csv(
    excel_path: str,
    image_root: str,
    output_csv: str = "/content/dataset.csv",
    emotion_col: str = "Estimated Emotion",
    subject_col: str = "Subject",
    filename_col: str = "Filename",
    onset_col: str = "OnsetFrame",
    apex_col: str = "ApexFrame",
):
    """
    Generate dataset.csv from CASME II annotation Excel file.

    Adjust column names to match your specific Excel file.
    Common CASME II 3-class mapping:
        happiness -> positive
        disgust, repression, sadness, fear, anger -> negative
        surprise -> surprise
    """
    df = pd.read_excel(excel_path)
    print(f"Loaded {len(df)} annotations from {excel_path}")
    print(f"Columns: {list(df.columns)}")
    print(f"Emotions: {df[emotion_col].value_counts().to_dict()}")

    # 3-class mapping
    emotion_to_label = {
        "happiness": "positive",
        "happy": "positive",
        "disgust": "negative",
        "repression": "negative",
        "sadness": "negative",
        "fear": "negative",
        "anger": "negative",
        "contempt": "negative",
        "surprise": "surprise",
        "others": None,  # skip ambiguous
        "other": None,
    }

    rows = []
    for _, r in df.iterrows():
        emotion = str(r[emotion_col]).strip().lower()
        label = emotion_to_label.get(emotion)
        if label is None:
            continue

        subject = str(r[subject_col]).strip()
        filename = str(r[filename_col]).strip()

        # Build frame paths — adjust pattern to match your directory structure
        # Common patterns: sub{XX}/{filename}/img{NNN}.jpg
        # or: sub{XX}/{filename}/reg_img{NNN}.jpg
        clip_dir = Path(image_root) / subject / filename

        if not clip_dir.exists():
            # Try zero-padded subject
            clip_dir = Path(image_root) / f"sub{int(subject):02d}" / filename
        if not clip_dir.exists():
            print(f"  Skipping: {clip_dir} not found")
            continue

        # Find onset and apex frames
        onset_idx = int(r[onset_col])
        apex_idx = int(r[apex_col])

        # Try common naming patterns
        onset_path = None
        apex_path = None
        for pattern in ["img{:03d}.jpg", "img{:04d}.jpg", "img{:05d}.jpg",
                        "reg_img{:03d}.jpg", "reg_img{:04d}.jpg",
                        "frame_{:03d}.jpg", "frame_{:04d}.jpg",
                        "{:03d}.jpg", "{:04d}.jpg", "{:05d}.jpg"]:
            o = clip_dir / pattern.format(onset_idx)
            a = clip_dir / pattern.format(apex_idx)
            if o.exists() and a.exists():
                onset_path = str(o)
                apex_path = str(a)
                break

        if onset_path is None or apex_path is None:
            # Fallback: use first and middle frame from directory
            frames = sorted(clip_dir.glob("*.jpg"))
            if not frames:
                frames = sorted(clip_dir.glob("*.png"))
            if len(frames) >= 2:
                onset_path = str(frames[0])
                apex_path = str(frames[len(frames) // 2])
            else:
                print(f"  Skipping: no frames in {clip_dir}")
                continue

        rows.append({"onset_path": onset_path, "apex_path": apex_path, "label": label})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False)
    print(f"\nSaved {len(out_df)} samples to {output_csv}")
    print(f"Label distribution:\n{out_df['label'].value_counts()}")
    return out_df


def generate_smic_csv(
    smic_root: str,
    output_csv: str = "/content/smic_dataset.csv",
):
    """
    Generate dataset.csv from SMIC dataset.

    Expected structure:
        smic_root/
          HS/ (or HS_long/)
            positive/
              s1/
                clip_001/
                  frame_001.jpg ...
            negative/ ...
            surprise/ ...
    """
    rows = []
    root = Path(smic_root)

    for subset in ["HS", "HS_long", "VIS", "NIR"]:
        subset_dir = root / subset
        if not subset_dir.exists():
            continue
        for label_dir in subset_dir.iterdir():
            if not label_dir.is_dir():
                continue
            label = label_dir.name.lower()
            if label not in ["positive", "negative", "surprise"]:
                continue
            for subject_dir in sorted(label_dir.iterdir()):
                if not subject_dir.is_dir():
                    continue
                for clip_dir in sorted(subject_dir.iterdir()):
                    if not clip_dir.is_dir():
                        continue
                    frames = sorted(clip_dir.glob("*.jpg"))
                    if not frames:
                        frames = sorted(clip_dir.glob("*.bmp"))
                    if not frames:
                        frames = sorted(clip_dir.glob("*.png"))
                    if len(frames) < 2:
                        continue
                    rows.append({
                        "onset_path": str(frames[0]),
                        "apex_path": str(frames[len(frames) // 2]),
                        "label": label,
                    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} SMIC samples to {output_csv}")
    print(f"Label distribution:\n{out_df['label'].value_counts()}")
    return out_df


# ===========================================================================
# STEP 3: Dataset class
# ===========================================================================

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def load_and_preprocess(path: str, img_size: int = 224) -> np.ndarray:
    """Load image, resize, normalize with ImageNet stats."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size))
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return image


class MERPairDataset(Dataset):
    """
    Dataset yielding (onset_frame, apex_frame, label) pairs.

    Micron-BERT compares two frames to detect micro-expression changes.
    """

    def __init__(self, df: pd.DataFrame, label_map: dict, img_size: int = 224,
                 augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.label_map = label_map
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        onset = load_and_preprocess(row["onset_path"], self.img_size)
        apex = load_and_preprocess(row["apex_path"], self.img_size)

        # Simple augmentation: random horizontal flip (both frames together)
        if self.augment and np.random.rand() > 0.5:
            onset = onset[:, ::-1, :].copy()
            apex = apex[:, ::-1, :].copy()

        # Convert to CHW tensors
        onset_t = torch.from_numpy(onset.transpose(2, 0, 1)).float()
        apex_t = torch.from_numpy(apex.transpose(2, 0, 1)).float()

        label = self.label_map[row["label"]]
        return onset_t, apex_t, label


# ===========================================================================
# STEP 4: Build model (Micron-BERT backbone + classifier head)
# ===========================================================================

class MicronBERTClassifier(nn.Module):
    """
    Micron-BERT backbone (frozen) + trainable classifier head.

    The backbone takes two frames (onset, apex), extracts features via
    cross-attention to highlight micro-expression differences, then the
    classifier head predicts the emotion class.
    """

    def __init__(self, backbone, embed_dim: int = 512, num_classes: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = backbone

        # Classification head on top of the backbone features
        # backbone output: (B, num_patches, embed_dim) after cross-attention
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, onset: torch.Tensor, apex: torch.Tensor) -> torch.Tensor:
        """
        Args:
            onset: (B, 3, H, W) — onset/reference frame
            apex:  (B, 3, H, W) — apex/representative frame
        Returns:
            logits: (B, num_classes)
        """
        # Use backbone's forward_encoder: extracts features and applies
        # cross-attention between the two frames
        latent, att, _ = self.backbone.forward_encoder(apex, onset)
        # latent shape: (B, num_patches, embed_dim)

        # Global average pooling over patches
        features = latent.mean(dim=1)  # (B, embed_dim)

        # Classify
        logits = self.head(features)
        return logits

    def extract_features(self, onset: torch.Tensor, apex: torch.Tensor) -> torch.Tensor:
        """Extract features without classification (for analysis)."""
        with torch.no_grad():
            latent, att, _ = self.backbone.forward_encoder(apex, onset)
            features = latent.mean(dim=1)
        return features


def load_micron_bert_backbone(ckpt_path: str, device: torch.device):
    """Load pretrained Micron-BERT backbone from checkpoint."""
    print(f"Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device)

    # Extract model construction args from checkpoint
    args = checkpoint.get("args", None)
    if args is not None:
        print(f"Checkpoint args: {args}")
        print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")

    # Import MAE model from the cloned repo
    import models.mae as mae_module

    # Build model using checkpoint args or defaults
    model_name = getattr(args, "model_name", "mae_vit_small_patch8") if args else "mae_vit_small_patch8"

    if "mae" in model_name and hasattr(mae_module, model_name):
        build_fn = getattr(mae_module, model_name)
    else:
        build_fn = mae_module.mae_vit_small_patch8

    # Gather model kwargs from checkpoint args
    model_kwargs = {}
    if args is not None:
        for attr in ["has_decoder", "aux_cls", "img_size", "att_loss", "diag_att",
                      "enable_dino", "out_dim", "local_crops_number",
                      "warmup_teacher_temp", "teacher_temp",
                      "warmup_teacher_temp_epochs", "epochs"]:
            if hasattr(args, attr):
                model_kwargs[attr] = getattr(args, attr)

    # Override DINO to avoid distributed training requirements
    model_kwargs["enable_dino"] = False

    print(f"Building model '{model_name}' with kwargs: {model_kwargs}")
    model = build_fn(**model_kwargs)

    # Load state dict (strip 'module.' prefix if present)
    state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.replace("module.", "")] = v

    # Load with strict=False since we disabled DINO (teacher/student params won't match)
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded state dict. Missing: {len(missing)} keys, Unexpected: {len(unexpected)} keys")
    if missing:
        # Only warn about non-DINO/non-decoder missing keys
        important_missing = [k for k in missing
                            if not any(x in k for x in ["teacher", "student", "dino", "decoder"])]
        if important_missing:
            print(f"WARNING — important missing keys: {important_missing[:10]}")

    return model


def build_model(cfg: SimpleNamespace, device: torch.device) -> MicronBERTClassifier:
    """Build the full classifier model."""
    backbone = load_micron_bert_backbone(cfg.pretrained_ckpt, device)

    classifier = MicronBERTClassifier(
        backbone=backbone,
        embed_dim=cfg.embed_dim,
        num_classes=cfg.num_classes,
        dropout=0.3,
    )

    # Freeze backbone if requested
    if cfg.freeze_backbone:
        for param in classifier.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen — only classifier head will be trained")
        trainable = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
        total = sum(p.numel() for p in classifier.parameters())
        print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    return classifier.to(device)


# ===========================================================================
# STEP 5: Training loop
# ===========================================================================

def cosine_lr(optimizer, epoch, total_epochs, warmup_epochs, base_lr):
    """Cosine annealing with linear warmup."""
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, cfg):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (onset, apex, labels) in enumerate(loader):
        onset = onset.to(device)
        apex = apex.to(device)
        labels = labels.to(device)

        logits = model(onset, apex)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device, cfg):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for onset, apex, labels in loader:
        onset = onset.to(device)
        apex = apex.to(device)
        labels = labels.to(device)

        logits = model(onset, apex)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train(model, train_loader, val_loader, cfg):
    """Full training loop with early stopping."""
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_acc = 0.0
    best_model_state = None
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    os.makedirs(cfg.output_dir, exist_ok=True)

    for epoch in range(cfg.epochs):
        # Learning rate schedule
        lr = cosine_lr(optimizer, epoch, cfg.epochs, cfg.warmup_epochs, cfg.lr)

        # Optional: unfreeze backbone after N epochs
        if cfg.unfreeze_after_epoch and epoch == cfg.unfreeze_after_epoch:
            print(f"\n>>> Unfreezing backbone at epoch {epoch}")
            for param in model.backbone.parameters():
                param.requires_grad = True
            # Re-create optimizer with all params and lower LR
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr * 0.01,
                                          weight_decay=cfg.weight_decay)

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch, cfg)

        # Validate
        val_loss, val_acc, val_preds, val_labels = evaluate(
            model, val_loader, criterion, DEVICE, cfg)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch+1:3d}/{cfg.epochs} | "
              f"LR {lr:.6f} | "
              f"Train Loss {train_loss:.4f} Acc {train_acc:.1f}% | "
              f"Val Loss {val_loss:.4f} Acc {val_acc:.1f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save({
                "epoch": epoch,
                "model_state_dict": best_model_state,
                "val_acc": best_val_acc,
                "labels": cfg.labels,
                "embed_dim": cfg.embed_dim,
                "num_classes": cfg.num_classes,
                "img_size": cfg.img_size,
                "patch_size": cfg.patch_size,
            }, os.path.join(cfg.output_dir, "best_micron_bert_mer.pth"))
            print(f"  *** New best: {best_val_acc:.1f}% ***")

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\nBest validation accuracy: {best_val_acc:.1f}%")
    return model, history


# ===========================================================================
# STEP 6: Export for FYP pipeline
# ===========================================================================

def export_for_pipeline(model: MicronBERTClassifier, cfg: SimpleNamespace):
    """
    Export the trained model as a single .pth file for use in the FYP pipeline.

    The exported checkpoint contains everything needed for inference:
    - Full model state dict (backbone + head)
    - Labels, architecture config
    """
    export_path = os.path.join(cfg.output_dir, "micron_bert_mer_final.pth")

    model.eval()
    model_cpu = model.cpu()

    torch.save({
        "model_state_dict": model_cpu.state_dict(),
        "labels": cfg.labels,
        "num_classes": cfg.num_classes,
        "embed_dim": cfg.embed_dim,
        "img_size": cfg.img_size,
        "patch_size": cfg.patch_size,
        "depth": cfg.depth,
        "num_heads": cfg.num_heads,
        "architecture": "micron_bert_classifier",
    }, export_path)

    file_size_mb = os.path.getsize(export_path) / (1024 * 1024)
    print(f"\nExported model to: {export_path}")
    print(f"File size: {file_size_mb:.1f} MB")
    print(f"Labels: {cfg.labels}")
    print(f"\nTo use in your FYP project:")
    print(f"  1. Copy {export_path} to emotion-detection/models/")
    print(f"  2. Update .env: MICRO_PROVIDER=micron_bert")
    print(f"  3. Update .env: MICRO_MODEL_PATH=<path to micron_bert_mer_final.pth>")
    return export_path


# ===========================================================================
# STEP 7: Visualization
# ===========================================================================

def plot_training_history(history: dict, save_path: str = None):
    """Plot training curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="Train Loss")
    ax1.plot(history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history["train_acc"], label="Train Acc")
    ax2.plot(history["val_acc"], label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curves")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, labels, save_path: str = None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.colorbar(im)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# ===========================================================================
# STEP 8: Main — run everything
# ===========================================================================

def main():
    print("=" * 70)
    print("Micron-BERT 3-Class MER Fine-tuning")
    print("=" * 70)

    # ── Load dataset ────────────────────────────────────────────────────
    if not os.path.exists(CFG.dataset_csv):
        print(f"\nERROR: Dataset CSV not found at {CFG.dataset_csv}")
        print("Please create it first. Options:")
        print("  A) Manually create a CSV with columns: onset_path, apex_path, label")
        print("  B) Use generate_casme2_csv() for CASME II data")
        print("  C) Use generate_smic_csv() for SMIC data")
        print("\nExample for CASME II:")
        print('  generate_casme2_csv(')
        print('      excel_path="/content/CASME2/CASME2-coding-20140508.xlsx",')
        print('      image_root="/content/CASME2/Cropped",')
        print('  )')
        return

    df = pd.read_csv(CFG.dataset_csv)
    print(f"\nLoaded {len(df)} samples from {CFG.dataset_csv}")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    # Validate paths exist
    missing = df[~df["onset_path"].apply(os.path.exists) |
                 ~df["apex_path"].apply(os.path.exists)]
    if len(missing) > 0:
        print(f"\nWARNING: {len(missing)} samples have missing files, dropping them")
        df = df[df["onset_path"].apply(os.path.exists) &
                df["apex_path"].apply(os.path.exists)]
        print(f"Remaining: {len(df)} samples")

    if len(df) < 10:
        print("ERROR: Too few samples. Need at least 10.")
        return

    # ── Label mapping ───────────────────────────────────────────────────
    label_map = {label: idx for idx, label in enumerate(CFG.labels)}
    print(f"Label map: {label_map}")

    # Filter to only known labels
    df = df[df["label"].isin(label_map.keys())]
    print(f"After filtering to known labels: {len(df)} samples")

    # ── Train/val split ─────────────────────────────────────────────────
    train_df, val_df = train_test_split(
        df, test_size=CFG.val_split, stratify=df["label"], random_state=CFG.seed
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    train_dataset = MERPairDataset(train_df, label_map, CFG.img_size, augment=True)
    val_dataset = MERPairDataset(val_df, label_map, CFG.img_size, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size,
                              shuffle=True, num_workers=CFG.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size,
                            shuffle=False, num_workers=CFG.num_workers,
                            pin_memory=True)

    # ── Build model ─────────────────────────────────────────────────────
    model = build_model(CFG, DEVICE)

    # ── Train ───────────────────────────────────────────────────────────
    model, history = train(model, train_loader, val_loader, CFG)

    # ── Final evaluation ────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    _, final_acc, preds, labels = evaluate(model, val_loader, criterion, DEVICE, CFG)

    print(f"\nFinal Validation Accuracy: {final_acc:.1f}%")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=CFG.labels))

    # ── Plots ───────────────────────────────────────────────────────────
    os.makedirs(CFG.output_dir, exist_ok=True)
    plot_training_history(history, os.path.join(CFG.output_dir, "training_curves.png"))
    plot_confusion_matrix(labels, preds, CFG.labels,
                          os.path.join(CFG.output_dir, "confusion_matrix.png"))

    # ── Export ──────────────────────────────────────────────────────────
    export_for_pipeline(model, CFG)

    print("\n" + "=" * 70)
    print("DONE! Download micron_bert_mer_final.pth and copy to your project.")
    print("=" * 70)


if __name__ == "__main__":
    main()
