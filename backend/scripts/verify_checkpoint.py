import argparse
import hashlib
import sys
from pathlib import Path

import torch


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def try_safe_load(path: Path, allow_unsafe_pickle: bool) -> tuple[bool, str]:
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        return True, f"safe_load=ok type={type(checkpoint).__name__}"
    except TypeError:
        if not allow_unsafe_pickle:
            return False, "safe_load=failed (torch lacks weights_only support; unsafe fallback disabled)"
        checkpoint = torch.load(str(path), map_location="cpu")
        return True, f"unsafe_load=ok type={type(checkpoint).__name__}"
    except Exception as exc:
        if not allow_unsafe_pickle:
            return False, f"safe_load=failed {exc}"
        checkpoint = torch.load(str(path), map_location="cpu")
        return True, f"unsafe_load=ok type={type(checkpoint).__name__}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ML checkpoint integrity and safe loadability")
    parser.add_argument("--path", required=True, help="Path to checkpoint file")
    parser.add_argument("--sha256", default="", help="Expected SHA256 hash (optional)")
    parser.add_argument("--allow-unsafe-pickle", action="store_true", help="Allow fallback to unsafe pickle load")
    args = parser.parse_args()

    ckpt_path = Path(args.path)
    if not ckpt_path.exists():
        print(f"ERROR: file not found: {ckpt_path}")
        return 2

    actual = sha256_of(ckpt_path)
    print(f"sha256={actual}")

    if args.sha256:
        expected = args.sha256.strip().lower()
        if actual != expected:
            print(f"ERROR: sha256 mismatch expected={expected} actual={actual}")
            return 3
        print("sha256_check=ok")

    ok, message = try_safe_load(ckpt_path, args.allow_unsafe_pickle)
    print(message)
    if not ok:
        return 4

    print("checkpoint_verification=ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
