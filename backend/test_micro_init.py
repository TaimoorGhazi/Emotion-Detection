import sys
import os

# Add the backend to path
sys.path.append("d:/Code/FYP - Copy/emotion-detection/backend")

from app.core.settings import settings
from app.services.factory import build_micro_analyzer

micro = build_micro_analyzer()
print(f"Micro Analyzer: {micro.__class__.__name__}")
print(f"Ready: {getattr(micro, '_ready', None)}")
print(f"Error: {getattr(micro, '_error', None)}")
