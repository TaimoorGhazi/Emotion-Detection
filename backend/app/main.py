from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.v1.routes import router as v1_router
from app.api.v1.webcam_ws import router as ws_router
from app.core.settings import settings
from app.utils.file_utils import ensure_dir


app = FastAPI(title=settings.app_name)

ensure_dir(settings.frames_dir)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(v1_router, prefix=settings.api_prefix)
app.include_router(ws_router, prefix=settings.api_prefix)
app.mount("/frames", StaticFiles(directory=str(settings.frames_dir)), name="frames")


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Emotion Detection API is running"}
