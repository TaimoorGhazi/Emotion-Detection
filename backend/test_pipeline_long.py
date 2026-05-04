import sys
import asyncio
from pathlib import Path

sys.path.append("d:/Code/FYP - Copy/emotion-detection/backend")

from app.api.v1.routes import analyze_video
from app.core.settings import settings
from fastapi import UploadFile

dummy_vid = Path("d:/Code/FYP - Copy/emotion-detection/backend/dummy_extra_long.mp4")
if not dummy_vid.exists():
    import cv2
    import numpy as np
    out = cv2.VideoWriter(str(dummy_vid), cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (224, 224))
    for i in range(900): # 30 seconds at 30 fps
        frame = np.ones((224, 224, 3), dtype=np.uint8) * 255
        cv2.rectangle(frame, (50, 50), (150, 150), (0, 0, 0), 2)
        cv2.circle(frame, (80, 80), 5, (0, 0, 0), -1)
        cv2.circle(frame, (120, 80), 5, (0, 0, 0), -1)
        cv2.line(frame, (80, 120), (120, 120), (0, 0, 0), 2)
        out.write(frame)
    out.release()

async def test():
    from starlette.datastructures import Headers
    headers = Headers({"content-type": "video/mp4"})
    f = UploadFile(file=open(dummy_vid, "rb"), filename=dummy_vid.name, headers=headers)
    
    try:
        res = await analyze_video(f)
        for r in res.results:
            print(f"Frame {r.frame_index}: macro={r.macro_emotion}, micro={r.micro_emotion}")
    except Exception as e:
        print(f"Error: {e}")

asyncio.run(test())
