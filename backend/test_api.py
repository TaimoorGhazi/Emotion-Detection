import requests
import json
from pathlib import Path

dummy_vid = Path("d:/Code/FYP - Copy/emotion-detection/backend/dummy_test.mp4")

with open(dummy_vid, "rb") as f:
    files = {"file": (dummy_vid.name, f, "video/mp4")}
    resp = requests.post("http://localhost:8000/api/v1/analyze-video", files=files)
    
if resp.status_code == 200:
    data = resp.json()
    print("Micro Overall:", data["micro"])
    for r in data["results"]:
        print(f"Frame {r['frame_index']}: macro={r['macro_emotion']}, micro={r['micro_emotion']}")
else:
    print(f"Error {resp.status_code}: {resp.text}")
