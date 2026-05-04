"""
Setup script for HSTA and ViT model integration.

Run from the project root:
    python -m backend.scripts.setup_models --provider hsta
    python -m backend.scripts.setup_models --provider vit
    python -m backend.scripts.setup_models --check

Or directly:
    cd backend
    python scripts/setup_models.py --check
"""

import argparse
import hashlib
import sys
from pathlib import Path


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
HSTA_REPO_DIR = MODELS_DIR / "hsta_repo"
BACKEND_DIR = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_hsta_repo() -> bool:
    model_file = HSTA_REPO_DIR / "_model_hsta.py"
    if model_file.exists():
        print(f"  [OK] HSTA model definition found: {model_file}")
        return True
    print(f"  [MISSING] HSTA model definition not found at: {model_file}")
    return False


def check_checkpoint(path: str, provider: str) -> bool:
    p = Path(path)
    if p.exists():
        h = sha256_of(p)
        print(f"  [OK] {provider} checkpoint found: {p}")
        print(f"       SHA256: {h}")
        return True
    print(f"  [MISSING] {provider} checkpoint not found: {p}")
    return False


def check_timm() -> bool:
    try:
        import timm
        print(f"  [OK] timm version: {timm.__version__}")
        return True
    except ImportError:
        print("  [MISSING] timm is not installed. Run: pip install timm==0.4.12")
        return False


def check_torch() -> bool:
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  [OK] torch version: {torch.__version__}  CUDA: {cuda}")
        return True
    except ImportError:
        print("  [MISSING] torch is not installed")
        return False


def verify_hsta_model_registers() -> bool:
    """Try importing the model and check that timm can see it."""
    import sys as _sys
    repo = str(HSTA_REPO_DIR)
    added = False
    if repo not in _sys.path:
        _sys.path.insert(0, repo)
        added = True
    try:
        import importlib
        importlib.import_module("_model_hsta")
        from timm.models import create_model
        model = create_model(
            "cross_uni_hsta_base_224",
            pretrained=False,
            num_classes=7,
            depth=[[1, 4, 0], [1, 4, 0], [1, 4, 0]],
            all_frames=(2, 6),
        )
        params = sum(p.numel() for p in model.parameters())
        print(f"  [OK] cross_uni_hsta_base_224 registered. Params: {params:,}")
        return True
    except Exception as exc:
        print(f"  [FAIL] Could not instantiate HSTA model: {exc}")
        return False
    finally:
        if added and repo in _sys.path:
            _sys.path.remove(repo)


def verify_vit_model() -> bool:
    """Try creating a ViT model via timm."""
    try:
        import timm
        model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=7)
        params = sum(p.numel() for p in model.parameters())
        print(f"  [OK] vit_base_patch16_224 available. Params: {params:,}")
        return True
    except Exception as exc:
        print(f"  [FAIL] Could not create ViT model: {exc}")
        return False


def generate_env_snippet(provider: str, model_path: str) -> str:
    if provider == "hsta":
        return f"""
# ── HSTA micro-expression model ──────────────────
MICRO_ENABLED=true
MICRO_PROVIDER=hsta
MICRO_MODEL_PATH={model_path}
MICRO_HSTA_REPO_PATH={HSTA_REPO_DIR}
MICRO_HSTA_MODEL_NAME=cross_uni_hsta_base_224
MICRO_HSTA_NUM_FRAMES=6
MICRO_HSTA_HEADER_MODE=2
MICRO_INPUT_SIZE=224
MICRO_LABELS=["anger","disgust","fear","happiness","neutral","sadness","surprise"]
MICRO_CHECKPOINT_SHA256=
MICRO_ALLOW_UNSAFE_PICKLE=false
CONFLICT_STRATEGY=weighted
MACRO_WEIGHT=0.4
MICRO_WEIGHT=0.6
"""
    elif provider == "vit":
        return f"""
# ── ViT micro-expression model ───────────────────
MICRO_ENABLED=true
MICRO_PROVIDER=vit
MICRO_MODEL_PATH={model_path}
MICRO_VIT_MODEL_NAME=vit_base_patch16_224
MICRO_INPUT_SIZE=224
MICRO_LABELS=["anger","disgust","fear","happiness","neutral","sadness","surprise"]
MICRO_NORM_MEAN=(0.485, 0.456, 0.406)
MICRO_NORM_STD=(0.229, 0.224, 0.225)
MICRO_CHECKPOINT_SHA256=
MICRO_ALLOW_UNSAFE_PICKLE=false
CONFLICT_STRATEGY=weighted
MACRO_WEIGHT=0.4
MICRO_WEIGHT=0.6
"""
    return ""


def print_checkpoint_guide(provider: str) -> None:
    dest = MODELS_DIR / f"{provider}_emotion.pth"
    print(f"""
=== How to obtain a {provider.upper()} checkpoint ===

Option A: Train your own model
  1. Use the training script or notebook in your FYP to train
     a {provider.upper()} model on your emotion dataset.
  2. Save the state_dict:
       torch.save({{"state_dict": model.state_dict()}}, "{dest}")

Option B: Fine-tune a pretrained model
  1. Load a pretrained backbone:
       {"model = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=7)" if provider == 'vit' else "# Use the HSTA architecture from models/hsta_repo/_model_hsta.py"}
  2. Fine-tune on your emotion dataset (e.g. the archive dataset in Datasets/)
  3. Save: torch.save({{"state_dict": model.state_dict()}}, "{dest}")

Option C: Use a community checkpoint
  - Search HuggingFace or Papers With Code for
    "{provider} emotion recognition checkpoint"
  - Download and place at: {dest}

After obtaining the checkpoint:
  1. Verify it:
       python scripts/verify_checkpoint.py --path {dest}
  2. Copy the SHA256 hash printed
  3. Update .env with the hash in MICRO_CHECKPOINT_SHA256
""")


def run_check() -> None:
    print("\n=== Environment Check ===\n")
    check_torch()
    check_timm()

    print("\n=== HSTA Model ===\n")
    if check_hsta_repo():
        verify_hsta_model_registers()

    print("\n=== ViT Model ===\n")
    verify_vit_model()

    print("\n=== Checkpoints ===\n")
    for name in ["hsta_emotion.pth", "vit_emotion.pth", "mercnn.pth"]:
        check_checkpoint(str(MODELS_DIR / name), name.split(".")[0])

    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup HSTA / ViT models for the emotion detection project")
    parser.add_argument("--provider", choices=["hsta", "vit"], help="Show setup guide for this provider")
    parser.add_argument("--check", action="store_true", help="Run environment / model readiness check")
    parser.add_argument("--env-snippet", choices=["hsta", "vit"], help="Print .env snippet for provider")
    args = parser.parse_args()

    if args.check:
        run_check()
        return 0

    if args.env_snippet:
        default_path = MODELS_DIR / f"{args.env_snippet}_emotion.pth"
        print(generate_env_snippet(args.env_snippet, str(default_path)))
        return 0

    if args.provider:
        default_path = MODELS_DIR / f"{args.provider}_emotion.pth"
        print_checkpoint_guide(args.provider)
        print("=== .env snippet ===")
        print(generate_env_snippet(args.provider, str(default_path)))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
