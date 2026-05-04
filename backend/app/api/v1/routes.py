from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.settings import settings
from app.models.schemas import VideoAnalysisResponse, ImageAnalysisResponse, MicroPredictResponse
from app.services.video_processor import VideoProcessor
from app.services.preprocessor import FramePreprocessor
from app.services.factory import build_macro_analyzer, build_micro_analyzer, build_conflict_resolver
from app.services.pipeline import VideoEmotionPipeline, rescore_prediction
from app.utils.file_utils import ensure_dir, make_run_dir


router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/analyze-video", response_model=VideoAnalysisResponse)
async def analyze_video(file: UploadFile = File(...)) -> VideoAnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    if not file.content_type or "video" not in file.content_type:
        raise HTTPException(status_code=400, detail="Only video files are supported")

    ensure_dir(settings.upload_dir)
    ensure_dir(settings.frames_dir)

    run_upload_dir = make_run_dir(settings.upload_dir, "upload")
    run_frames_dir = make_run_dir(settings.frames_dir, "frames")

    video_path = run_upload_dir / Path(file.filename).name

    with video_path.open("wb") as out:
        out.write(await file.read())

    pipeline = VideoEmotionPipeline(
        video_processor=VideoProcessor(),
        preprocessor=FramePreprocessor(),
        macro_analyzer=build_macro_analyzer(),
        micro_analyzer=build_micro_analyzer(),
        conflict_resolver=build_conflict_resolver(),
    )

    try:
        return pipeline.run(
            video_name=file.filename,
            video_path=video_path,
            frame_output_dir=run_frames_dir,
            sampling_fps=settings.frame_sampling_fps,
            max_frames=settings.max_frames,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}") from exc


_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"}


@router.post("/analyze-image", response_model=ImageAnalysisResponse)
async def analyze_image(file: UploadFile = File(...)) -> ImageAnalysisResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    ct = (file.content_type or "").lower()
    if ct not in _IMAGE_CONTENT_TYPES and not ct.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported")

    ensure_dir(settings.upload_dir)
    ensure_dir(settings.frames_dir)

    run_upload_dir = make_run_dir(settings.upload_dir, "upload")
    run_frames_dir = make_run_dir(settings.frames_dir, "frames")

    image_path = run_upload_dir / Path(file.filename).name
    with image_path.open("wb") as out:
        out.write(await file.read())

    pipeline = VideoEmotionPipeline(
        video_processor=VideoProcessor(),
        preprocessor=FramePreprocessor(),
        macro_analyzer=build_macro_analyzer(),
        micro_analyzer=build_micro_analyzer(),
        conflict_resolver=build_conflict_resolver(),
    )

    try:
        return pipeline.run_image(
            image_name=file.filename,
            image_path=image_path,
            frame_output_dir=run_frames_dir,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}") from exc


@router.post("/micro-predict", response_model=MicroPredictResponse)
async def micro_predict(file: UploadFile = File(...)) -> MicroPredictResponse:
    """Quick single-image prediction using only the micro model.

    Bypasses the full pipeline — no macro analyzer, no conflict resolution.
    Upload an image and get back the micro model's prediction directly,
    just like the standalone inference.py script.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    ct = (file.content_type or "").lower()
    if ct not in _IMAGE_CONTENT_TYPES and not ct.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported")

    ensure_dir(settings.upload_dir)
    run_upload_dir = make_run_dir(settings.upload_dir, "upload")

    image_path = run_upload_dir / Path(file.filename).name
    with image_path.open("wb") as out:
        out.write(await file.read())

    micro = build_micro_analyzer()
    result = micro.analyze_frames([image_path])

    if result.status != "ok":
        raise HTTPException(status_code=500, detail=result.message or "Micro model prediction failed")

    # ── Calibration: apply global scaling to dampen negative bias, boost positive ──
    calibrated_result = rescore_prediction(
        result,
        {
            "negative": settings.micro_negative_scale,
            "positive": settings.micro_positive_scale,
        },
    )

    return MicroPredictResponse(
        image_name=file.filename,
        prediction=calibrated_result.label,
        confidence=calibrated_result.confidence,
        scores=calibrated_result.scores,
        provider=result.provider,
    )
