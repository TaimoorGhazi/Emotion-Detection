import glob
import requests

files = glob.glob("d:/Code/FYP/emotion-detection/runtime/uploads/*/WIN_*.mp4")
if not files:
    print("No video found in uploads")
    exit(1)

video_path = files[0]
print(f"Testing with: {video_path}")

with open(video_path, "rb") as f:
    r = requests.post(
        "http://localhost:8000/api/v1/analyze-video",
        files={"file": ("test.mp4", f, "video/mp4")},
        timeout=300,
    )

print(f"Status: {r.status_code}")
print(r.text[:3000])
