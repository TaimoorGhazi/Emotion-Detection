import sys
import os
from pathlib import Path

# Add the backend to path
sys.path.append("d:/Code/FYP - Copy/emotion-detection/backend")

from app.core.settings import settings
from app.services.factory import build_micro_analyzer

micro = build_micro_analyzer()
print(f"Ready: {getattr(micro, '_ready', None)}")

paths = [Path("d:/Code/FYP - Copy/dummy.jpg")] * 3
pred = micro.analyze_frames(paths)

print(f"Prediction: {pred}")
print(f"Per-frame data: {getattr(micro, '_per_frame_data', None)}")
