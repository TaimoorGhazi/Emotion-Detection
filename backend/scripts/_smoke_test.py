import sys
sys.path.insert(0, "d:/Code/FYP/emotion-detection/backend")
from pathlib import Path
from app.services.factory import build_micro_analyzer

m = build_micro_analyzer()

test_dir = Path("d:/Code/FYP/Datasets/archive (3)/Test")
frames = []
for cls in sorted(test_dir.iterdir()):
    if cls.is_dir():
        imgs = list(cls.iterdir())[:2]
        frames.extend(imgs)

print(f"Testing with {len(frames)} frames...")
result = m.analyze_frames(frames)
print(f"Label: {result.label}")
print(f"Confidence: {result.confidence}%")
print(f"Scores: {result.scores}")
print(f"Status: {result.status}")
print(f"Message: {result.message}")
