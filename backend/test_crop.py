import sys
import asyncio
from pathlib import Path

sys.path.append("d:/Code/FYP - Copy/emotion-detection/backend")

from app.api.v1.routes import analyze_video
from app.core.settings import settings
from fastapi import UploadFile

dummy_vid = Path("d:/Code/FYP - Copy/emotion-detection/backend/dummy_test.mp4")

# Make sure we use crop
settings.micro_face_only_video = True

async def test():
    from starlette.datastructures import Headers
    headers = Headers({"content-type": "video/mp4"})
    f = UploadFile(file=open(dummy_vid, "rb"), filename=dummy_vid.name, headers=headers)
    
    try:
        res = await analyze_video(f)
        print("Micro status:", res.micro.status)
        print("Micro message:", res.micro.message)
        for r in res.results:
            print(f"Frame {r.frame_index}: macro={r.macro_emotion}, micro={r.micro_emotion}")
    except Exception as e:
        print(f"Error: {e}")

asyncio.run(test())
