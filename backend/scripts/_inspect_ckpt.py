import zipfile
import torch
from pathlib import Path

SRC_DIR = Path("D:/Code/FYP/emotion-detection/models/checkpoint_epoch_85")
OUT_FILE = Path("D:/Code/FYP/emotion-detection/models/checkpoint_epoch_85.pth")

# Repackage into a zip (which is what torch.load expects)
print("Repackaging directory into .pth file...")
with zipfile.ZipFile(str(OUT_FILE), "w", zipfile.ZIP_STORED) as zf:
    for fpath in sorted(SRC_DIR.rglob("*")):
        if fpath.is_file():
            arcname = "archive/" + str(fpath.relative_to(SRC_DIR)).replace("\\", "/")
            zf.write(str(fpath), arcname)
print(f"Wrote: {OUT_FILE}  ({OUT_FILE.stat().st_size / 1024 / 1024:.1f} MB)")

# Now load and inspect
print("\nLoading checkpoint...")
ckpt = torch.load(str(OUT_FILE), map_location="cpu", weights_only=False)
print(f"Type: {type(ckpt).__name__}")

if isinstance(ckpt, dict):
    print(f"Top keys: {list(ckpt.keys())[:20]}")
    
    sd = None
    for k in ["state_dict", "model", "module"]:
        if k in ckpt:
            sd = ckpt[k]
            print(f"\n--- {k} keys (first 40) ---")
            break
    
    if sd is None:
        sd = ckpt
        print("\nTreating as raw state_dict (first 40):")
    
    for i, key in enumerate(list(sd.keys())[:40]):
        v = sd[key]
        shape = v.shape if hasattr(v, "shape") else type(v).__name__
        print(f"  {key}: {shape}")
    print(f"  ... total: {len(sd)} keys")
    
    # Find head/fc/classifier layers
    print("\n--- Head/FC layers ---")
    for k in sd:
        if any(h in k for h in ["head", "fc", "classifier", "linear"]):
            v = sd[k]
            if hasattr(v, "shape"):
                print(f"  {k}: {v.shape}")
    
    # Metadata
    for k in ["epoch", "labels", "num_classes", "arch", "config", "args", "optimizer"]:
        if k in ckpt:
            val = ckpt[k]
            if k == "optimizer":
                print(f"\n  META {k}: <present>")
            else:
                print(f"\n  META {k}: {val}")
else:
    print(f"Not a dict. Type: {type(ckpt).__name__}")
    if hasattr(ckpt, "state_dict"):
        sd = ckpt.state_dict()
        for i, key in enumerate(list(sd.keys())[:40]):
            print(f"  {key}: {sd[key].shape}")
        print(f"  ... total: {len(sd)} keys")
